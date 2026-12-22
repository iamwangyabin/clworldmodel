#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one declared paper suite cell from a pushed, synchronized commit."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party/arrow/Code/ARROW_and_DV3/Atari"


def main():
    # The upstream modules have top-level imports. Confine them to this launcher.
    from git_provenance import require_synced_training_git_state
    from clworldmodel.suites.spec import COURSES, METHODS, PROFILES, Experiment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=COURSES, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=123456789)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    spec = Experiment(args.suite, args.method, args.profile, args.seed, args.device)
    settings = spec.resolved()
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        return
    if not args.output:
        parser.error("Provide a new --output directory")
    out = (ROOT / args.output).resolve()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    if not branch:
        parser.error("A tracking branch is required")
    subprocess.run(["git", "fetch", "--no-tags", "origin",
                    f"refs/heads/{branch}:refs/remotes/origin/{branch}"], cwd=ROOT, check=True)
    git = require_synced_training_git_state(ROOT)
    if git["upstream"] != "origin/" + branch:
        parser.error("Configure the matching upstream branch on origin")
    from clworldmodel.suites.envs import inspect
    from clworldmodel.suites.runtime import run, write
    import torch

    if spec.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable")
    gpu = None
    if spec.device == "cuda":
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                       "--format=csv,noheader"], text=True).splitlines()
    manifest = {"config": settings, "git": git, "adapter": inspect(spec),
                "arrow_base": "cb05e7d97ed83c3cf6e528960db0da6868e29232",
                "python": sys.version, "os": platform.platform(), "cpu": platform.processor(),
                "gpu": gpu, "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "cuda": torch.version.cuda, "gpu_count": torch.cuda.device_count(),
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "metric_schema": "boundary-retention-v1",
                "packages": subprocess.check_output(
                    [sys.executable, "-m", "pip", "list", "--disable-pip-version-check",
                     "--format=freeze"], text=True).splitlines()}
    out.mkdir(parents=True, exist_ok=False)
    write(out / "manifest.json", manifest)
    # ViZDoom may create local config files. Keep those under this run only.
    os.chdir(out)
    try:
        print(json.dumps(run(spec, out), allow_nan=False), flush=True)
    except BaseException:
        write(out / "failure.json", {"traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    os.environ["PYTHONPATH"] = os.pathsep.join(map(str, (ROOT / "src", VENDOR, ROOT / "scripts")))
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    os.execv(sys.executable, [sys.executable, "-B", "-c",
            "from run_paper_suite import main; main()", *sys.argv[1:]])
