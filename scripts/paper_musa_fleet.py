# SPDX-License-Identifier: Apache-2.0
"""Run a transferred PaperSuite pilot in an exclusive per-card slot."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from clworldmodel.suites.spec import Experiment
from scripts.paper_fleet import BRANCH, LANES, ORIGIN, PIN, initial_plan, plan, precision_valid


def allocate(receipt: dict) -> list[dict]:
    jobs = initial_plan("3080")
    expected = {job.name: "pending" for job in jobs}
    expected["s0-atari-dv3"] = "running"
    if (receipt.get("host") != "3080" or receipt.get("paused") is not True
            or receipt.get("states") != expected):
        raise ValueError("Expected the paused source with exactly 19 pending jobs")
    # Interleave methods by seed so the two processes on one GPU have the
    # same workload with different seeds. Wave 2 fills three vacated slots.
    return [dict(job.record(), host="s4000", source_host=job.host, commit=PIN,
                 gpu=index % 8, lane=(index // 8) % 2, wave=index // 8)
            for index, job in enumerate(jobs[1:])]


def revised_jobs(receipts: dict) -> list[dict]:
    """Keep the five original S0–2 placements and verify all new transfers."""
    retained = [j for j in allocate(receipts["3080"])
                if j["slot"] < 3 and j["method"] in ("er", "dream_rehearsal")
                and j["unit"] != "s0-atari-dream_rehearsal"]
    # (GPU, wave). Waves 0 and 1 run concurrently. Wave 2 follows lane 0.
    slots = {
        "s0-coinrun-er": (0, 0), "s1-atari-packnet": (0, 1),
        "s0-coinrun-ewc": (2, 0),
        "s1-coinrun-er": (3, 0), "s1-coinrun-dream_rehearsal": (3, 1),
        "s2-coinrun-er": (4, 0), "s2-coinrun-dream_rehearsal": (4, 1),
        "s1-coinrun-ewc": (5, 1), "s2-coinrun-ewc": (6, 1),
        "s2-atari-packnet": (7, 0), "s0-coinrun-packnet": (7, 1),
        "s1-coinrun-packnet": (0, 2), "s2-coinrun-packnet": (1, 2),
    }
    owned = {job.name for host in LANES for job in plan(host)}
    source = {job.name: job for h in ("4090-1", "4090-2") for job in initial_plan(h)}
    for unit, (gpu, wave) in slots.items():
        job = source[unit]
        receipt = receipts[job.host]
        if (receipt.get("host") != job.host or receipt.get("paused") is not True
                or receipt.get("states", {}).get(unit) != "pending" or unit in owned):
            raise ValueError(f"Transfer requires paused, pending and unassigned source for {unit}")
        retained.append(dict(job.record(), host="s4000", source_host=job.host, commit=PIN,
                             gpu=gpu, lane=wave % 2, wave=wave))
    return retained


def check_result(job: dict, folder: Path, profile: str) -> None:
    spec = Experiment(job["suite"], job["method"], profile, job["seed"], "musa", compute_dtype="bfloat16")
    cfg = json.loads(json.dumps(spec.resolved()))
    manifest = json.loads((folder / "manifest.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    n = len(spec.course.tasks)
    counts = dict(agent_decisions=cfg["decision_budget"], collected_transitions=cfg["decision_budget"],
                  wm_online_updates=cfg["wm_online_budget"], actor_updates=cfg["actor_budget"],
                  critic_updates=cfg["critic_budget"], eval_episodes=n * (n + 1) // 2 * spec.budget.eval_episodes)
    if (manifest["git"] != dict(commit=PIN, dirty=False, upstream="origin/" + BRANCH, ahead=0, behind=0)
            or not precision_valid(folder, "musa") or manifest["config"] != cfg or manifest["visible_devices"] != str(job["gpu"])
            or manifest["gpu_count"] != 1 or summary["peak_musa_bytes"] <= 0
            or summary["complete"] is not True or summary["classification"] != cfg["classification"]
            or any(summary["counts"].get(k) != v for k, v in counts.items())):
        raise RuntimeError(f"Invalid {profile} result for {job['unit']}")


def relay_source(bundle: Path) -> str:
    path = bundle.resolve(strict=True)
    if not -30 <= time.time() - path.stat().st_mtime <= 600:
        raise ValueError("Need a fresh GitHub relay")
    head = subprocess.check_output(["git", "bundle", "list-heads", str(path)],
                                   text=True, timeout=35).strip()
    if head != f"{PIN} refs/heads/{BRANCH}":
        raise ValueError("Relayed commit or branch mismatch")
    return str(path)


def check_source(source: Path, bundle: Path | None = None) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=source, text=True, timeout=90).strip()
    if git("remote", "get-url", "origin") != ORIGIN or git("branch", "--show-current") != BRANCH:
        raise RuntimeError("Unexpected training repository")
    upstream = "origin"
    if bundle:
        upstream = relay_source(bundle)
        git("bundle", "verify", upstream)
    git("fetch", "--no-tags", upstream, f"refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
    if (git("status", "--porcelain") or git("rev-parse", "HEAD") != PIN
            or git("rev-parse", "@{upstream}") != PIN):
        raise RuntimeError("Refusing to run outside the clean, synchronized MUSA revision")


def worker(root: Path, job: dict, bundle: Path | None = None) -> None:
    gpu, lane = job["gpu"], job["lane"]
    source = root / "workspace"
    py = root / "env" / "bin" / "python"
    env = dict(os.environ, MUSA_VISIBLE_DEVICES=str(gpu), PYTHONNOUSERSITE="1",
               PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="2", GIT_TERMINAL_PROMPT="0")
    run = root / "jobs" / job["unit"]
    with (root / f"gpu-{gpu}-{lane}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_source(source, bundle)
        if (root / "PAUSE").exists():
            raise RuntimeError("Dispatch paused")
        run.mkdir(parents=True, exist_ok=False)
        (run / "placement.json").write_text(json.dumps(job, indent=2) + "\n")
        (run / "pid").write_text(str(os.getpid()))
        rc = 1
        try:
            for profile in ("smoke", "pilot"):
                (run / "phase").write_text(profile)
                (run / (profile + ".started")).write_text(datetime.now(timezone.utc).isoformat())
                cmd = [str(py), "-B", "scripts/run_paper_suite.py", "--device", "musa",
                       "--compute-dtype", "bfloat16", "--suite", job["suite"], "--method", job["method"], "--profile", profile,
                       "--seed", str(job["seed"]), "--output", str(run / profile)]
                if bundle:
                    cmd.extend(["--upstream-bundle", relay_source(bundle)])
                with (run / (profile + ".log")).open("x") as log:
                    subprocess.run(cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                check_result(job, run / profile, profile)
            with (run / "SHA256SUMS").open("x") as out:
                subprocess.run(["sha256sum", "pilot/manifest.json", "pilot/updates.jsonl",
                                "pilot/boundaries.json", "pilot/summary.json", "pilot/inference.pt",
                                "pilot/precision.json"],
                               cwd=run, check=True, stdout=out)
            rc = 0
        finally:
            (run / "ended").write_text(datetime.now(timezone.utc).isoformat())
            (run / "exit.tmp").write_text(str(rc) + "\n")
            (run / "exit.tmp").replace(run / "exit")


def wait_for_prior(root: Path, jobs: list[dict], job: dict) -> None:
    """Wait on the predecessor's actual process lock and validate its exit ledger."""
    if job["wave"] != 2:
        raise ValueError("Only follow-up cells reuse an occupied slot")
    gpu, lane = job["gpu"], job["lane"]
    prior = next(j for j in jobs if (j["gpu"], j["lane"], j["wave"]) == (gpu, lane, 0))
    folder = root / "jobs" / prior["unit"]
    if not folder.is_dir():
        raise RuntimeError("Missing predecessor")
    print("Waiting for", prior["unit"], flush=True)
    with (root / f"gpu-{gpu}-{lane}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (folder / "exit").exists() or (folder / "exit").read_text().strip() != "0":
            raise RuntimeError("Predecessor failed or interrupted")
        check_result(prior, folder / "pilot", "pilot")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--unit")
    parser.add_argument("--wait-for-prior", action="store_true",
                        help="Wait for the first run in this slot and fetch fresh GitHub evidence")
    parser.add_argument("--upstream-bundle", type=Path, help="Fresh, verified training branch from GitHub")
    args = parser.parse_args()
    if not args.root.is_absolute():
        parser.error("Pass an absolute campaign root")
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    jobs = revised_jobs(json.loads((root / "reassignment.json").read_text()))
    if not args.unit:
        print(json.dumps(jobs, indent=2))
        return
    job = next((j for j in jobs if j["unit"] == args.unit), None)
    if not job:
        parser.error("Unit is outside this handoff")
    if args.wait_for_prior != (job["wave"] == 2):
        parser.error("Only wave 2 requires --wait-for-prior")
    if args.wait_for_prior:
        if args.upstream_bundle:
            parser.error("Do not queue an expiring relay bundle")
        wait_for_prior(root, jobs, job)
        while True:
            try:
                worker(root, job)
                return
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                if (root / "jobs" / job["unit"]).exists() or "fetch" not in exc.cmd:
                    raise
                print("Pre-launch Git fetch unavailable, retrying in 5 minutes", flush=True)
                time.sleep(300)
    worker(root, job, args.upstream_bundle)


if __name__ == "__main__":
    main()
