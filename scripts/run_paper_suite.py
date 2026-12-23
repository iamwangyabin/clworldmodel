#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one declared paper suite cell from a pushed, synchronized commit."""
from __future__ import annotations

import argparse
import ctypes
from collections.abc import Mapping
from importlib.metadata import distributions
import hashlib
import json
import time
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party/arrow/Code/ARROW_and_DV3/Atari"


def hip_driver_version() -> int:
    """Read the HIP driver API version from the active DTK/ROCm runtime."""
    driver = ctypes.CDLL("libamdhip64.so")
    query = driver.hipDriverGetVersion
    query.argtypes = [ctypes.POINTER(ctypes.c_int)]
    query.restype = ctypes.c_int
    version = ctypes.c_int()
    status = query(ctypes.byref(version))
    if status or version.value <= 0:
        raise RuntimeError(f"hipDriverGetVersion failed (status {status})")
    return version.value


def cuda_inventory(torch: ModuleType, environ: Mapping[str, str]
                   ) -> tuple[list[str], str | None, dict]:
    """Separate physical HIP and NVIDIA metadata for PyTorch's shared cuda API."""
    if not getattr(torch.version, "hip", None):
        cards = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                         "--format=csv,noheader"], text=True).splitlines()
        return cards, environ.get("CUDA_VISIBLE_DEVICES"), {}
    if torch.cuda.device_count() != 1:
        raise RuntimeError("HIP PaperSuite runs require one visible accelerator")
    props = torch.cuda.get_device_properties(0)
    masks = {name: environ[name] for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                                               "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
             if name in environ}
    backend = dict(accelerator_backend="hip", hip=torch.version.hip,
                   hip_driver=hip_driver_version(), hip_arch=getattr(props, "gcnArchName", None),
                   dtk=Path(environ.get("ROCM_PATH", "")).name or None,
                   gpu_memory_bytes=props.total_memory, hip_visibility=masks,
                   slurm_job_id=environ.get("SLURM_JOB_ID"),
                   slurm_partition=environ.get("SLURM_JOB_PARTITION"))
    return [props.name], next(iter(masks.values()), None), backend


def main():
    # The upstream modules have top-level imports. Confine them to this launcher.
    from git_provenance import require_synced_training_git_state
    from clworldmodel.suites.spec import COURSES, DEVICES, METHODS, PROFILES, Experiment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=COURSES, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--device", choices=DEVICES, default="cuda")
    parser.add_argument("--compute-dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--seed", type=int, default=123456789)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--upstream-bundle", type=Path,
                        help="Fresh git bundle relayed from a connected checkout after GitHub fetch")
    parser.add_argument("--evaluate-from", type=Path,
                        help="Matching final inference.pt. Evaluate all tasks without updates.")
    parser.add_argument("--trace-task", type=int, help="Debug one verify snapshot on four runs of this task index")
    parser.add_argument("--check-actions", action="store_true",
                        help="Record final verify inputs during training or check every output on reload")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    spec = Experiment(args.suite, args.method, args.profile, args.seed, args.device,
                      compute_dtype=args.compute_dtype)
    settings = spec.resolved()
    if args.check_actions:
        if args.profile != "verify" or args.trace_task is not None or spec.budget.eval_episodes != 1:
            parser.error("--check-actions requires one verify episode per task without --trace-task")
        settings = dict(settings, verify_actions_and_routes=True)
    if args.trace_task is not None:
        if not (args.evaluate_from and spec.profile == "verify"
                and 0 <= args.trace_task < len(spec.course.tasks)):
            parser.error("--trace-task requires a valid task, --profile verify and --evaluate-from")
        settings = dict(settings, diagnostic_task=args.trace_task, diagnostic_pairs=2)
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        return
    if not args.output:
        parser.error("Provide a new --output directory")
    out = (ROOT / args.output).resolve()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    if not branch:
        parser.error("A tracking branch is required")
    source = "origin"
    relay = None
    if args.upstream_bundle:
        bundle = args.upstream_bundle.resolve(strict=True)
        age = time.time() - bundle.stat().st_mtime
        if not -30 <= age <= 600:
            parser.error("Fetch and relay the upstream again before launch")
        subprocess.run(["git", "bundle", "verify", str(bundle)], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        ref = f"refs/heads/{branch}"
        advertised = subprocess.check_output(["git", "bundle", "list-heads", str(bundle), ref],
                                             cwd=ROOT, text=True).split()
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if advertised != [head, ref]:
            parser.error("Relayed upstream and launch commit must match")
        source = str(bundle)
        relay = {"transport": "GitHub fetch via connected checkout", "age_seconds": age,
                 "sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(), "commit": head}
    subprocess.run(["git", "fetch", "--no-tags", source,
                    f"refs/heads/{branch}:refs/remotes/origin/{branch}"], cwd=ROOT, check=True)
    git = require_synced_training_git_state(ROOT)
    if git["upstream"] != "origin/" + branch:
        parser.error("Configure the matching upstream branch on origin")
    from clworldmodel.suites.envs import inspect
    from clworldmodel.suites.hip import is_hip_bf16, needs_unfused_gru
    from clworldmodel.suites.runtime import diagnose_snapshot, evaluate_snapshot, run, write
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    backend = {}
    if spec.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable")
    gpu = None
    if spec.device == "cuda":
        gpu, visible, backend = cuda_inventory(torch, os.environ)
        if is_hip_bf16(spec):
            backend["hip_conv_layout"] = "contiguous-nchw"
        if needs_unfused_gru(spec):
            backend["hip_gru"] = "unfused-gru-v1"
    if spec.device == "musa":
        import torch_musa
        visible = os.environ.get("MUSA_VISIBLE_DEVICES", "")
        if not visible.isdecimal() or not torch.musa.is_available() or torch.musa.device_count() != 1:
            raise RuntimeError("Expose one physical card with MUSA_VISIBLE_DEVICES=<index>")
        gpu = subprocess.check_output(
            ["mthreads-gmi", "--query-gpu=index,name,uuid,driver_version",
             "--format=csv,noheader", "-i", visible], text=True).splitlines()
        if len(gpu) != 1 or gpu[0].split(",")[0].strip() != visible:
            raise RuntimeError("Cannot verify physical MUSA card identity")
        backend = dict(musa=torch.version.musa, torch_musa=torch_musa.__version__,
                       mudnn_allow_tf32=torch.backends.mudnn.allow_tf32,
                       musa_matmul_allow_tf32=torch.backends.musa.matmul.allow_tf32,
                       gpu_memory_bytes=torch.musa.get_device_properties(0).total_memory)
    if spec.compute_dtype == "bfloat16":
        if spec.device == "cuda":
            from clworldmodel.precision import require_cuda_compute_support
            require_cuda_compute_support(spec.compute_dtype)
        elif not torch.musa.is_bf16_supported():
            raise RuntimeError("The selected MUSA accelerator does not support BF16")
    manifest = {"config": settings, "git": git, "github_relay": relay, "adapter": inspect(spec),
                "arrow_base": "cb05e7d97ed83c3cf6e528960db0da6868e29232",
                "python": sys.version, "os": platform.platform(), "cpu": platform.processor(),
                "gpu": gpu, "visible_devices": visible, **backend,
                "cuda": torch.version.cuda,
                "gpu_count": torch.musa.device_count() if spec.device == "musa" else torch.cuda.device_count(),
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "metric_schema": "boundary-retention-v1",
                "packages": sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions()})}
    snapshot = None
    if args.evaluate_from:
        snapshot = (ROOT / args.evaluate_from).resolve(strict=True)
        digest = hashlib.sha256()
        with snapshot.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1048576), b""):
                digest.update(chunk)
        manifest["evaluation_only"] = True
        manifest["inference_sha256"] = digest.hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    write(out / "manifest.json", manifest)
    # ViZDoom may create local config files. Keep those under this run only.
    os.chdir(out)
    try:
        if args.trace_task is not None:
            result = diagnose_snapshot(spec, out, snapshot, args.trace_task)
        else:
            if snapshot:
                result = evaluate_snapshot(spec, out, snapshot, check_actions=args.check_actions)
            else:
                result = run(spec, out, check_actions=args.check_actions)
        print(json.dumps(result, allow_nan=False), flush=True)
    except BaseException:
        write(out / "failure.json", {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    os.environ["PYTHONPATH"] = os.pathsep.join(map(str, (ROOT / "src", VENDOR, ROOT / "scripts")))
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    os.execv(sys.executable, [sys.executable, "-B", "-c",
            "from run_paper_suite import main; main()", *sys.argv[1:]])
