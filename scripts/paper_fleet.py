#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA queues for the three-seed PaperSuite extension. See the paper plan §2.4."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from clworldmodel.suites.spec import Experiment

LEGACY_PIN = "0a98a80f950b95d09a24ef90b364b526cd089dc5"
LEGACY_BRANCH = "codex/coom-three-benchmarks"
PIN = "f16c7184d4617d4ad2b7fe36a01ac3ddd063f5c7"
BRANCH = "codex/paper-suite-bf16"
SCNET_PIN = "1b28a7960b67bb10ad43dd1a6110591040cc336d"
ORIGIN = "https://github.com/iamwangyabin/clworldmodel.git"
SEEDS = (123456789, 1337, 31337)
INITIAL_SEEDS = SEEDS + (42, 987654321)
# Retain the original assignment only to verify source receipts.
INITIAL_LANES = {
    "4090-1": ("coinrun-awm", "coinrun-dream_rehearsal", "atari-ewc", "coinrun-er", "atari-pwm"),
    "4090-2": ("atari-packnet", "atari-awm", "coinrun-packnet", "coinrun-ewc", "coinrun-pwm"),
    "3090": ("coom-arrow", "coom-awm", "coom-packnet", "coom-dream_rehearsal",
             "coom-er", "coom-ewc", "coom-dv3", "coinrun-dv3", "coinrun-arrow", "coom-pwm"),
    "3080": ("atari-dv3", "atari-arrow", "atari-er", "atari-dream_rehearsal"),
}
# Keep both S0 assignments and run the long planning jobs on the 4090s.
LANES = {
    "4090-1": ("coinrun-dream_rehearsal", "atari-pwm"),
    "4090-2": ("atari-packnet", "coinrun-pwm"),
    "3090": ("coom-arrow", "coom-awm", "coom-packnet", "coom-dream_rehearsal",
             "coom-er", "coom-ewc", "coom-dv3", "coom-pwm"),
    "3080": ("atari-ewc",),
}
SINGLE_SLOT = {"coinrun-dream_rehearsal", "atari-packnet"}
BAD = {"failed", "interrupted", "invalid"}


@dataclass(frozen=True)
class Job:
    host: str
    slot: int
    suite: str
    method: str
    seed: int

    @property
    def name(self) -> str:
        return f"s{self.slot}-{self.suite}-{self.method}"

    @property
    def reused(self) -> bool:
        return self.name == "s0-coom-arrow"

    def record(self) -> dict:
        return dict(asdict(self), unit=self.name, profile="pilot",
                    commit=LEGACY_PIN if self.reused else PIN,
                    compute_dtype="float32" if self.reused else "bfloat16")


def initial_plan(host: str) -> list[Job]:
    """Read-only reconstruction of the original five-seed campaign."""
    return [Job(host, i, *pair.split("-"), seed) for i, seed in enumerate(INITIAL_SEEDS)
            for pair in INITIAL_LANES[host]]


def plan(host: str) -> list[Job]:
    return [Job(host, i, *pair.split("-"), seed) for i, seed in enumerate(SEEDS)
            for pair in LANES[host] if i == 0 or pair not in SINGLE_SLOT]


def valid(job: Job, manifest: dict, summary: dict) -> bool:
    record = job.record()
    branch = LEGACY_BRANCH if job.reused else BRANCH
    spec = Experiment(job.suite, job.method, "pilot", job.seed, compute_dtype=record["compute_dtype"])
    cfg = json.loads(json.dumps(spec.resolved()))
    n = len(spec.course.tasks)
    expected = {"agent_decisions": cfg["decision_budget"], "collected_transitions": cfg["decision_budget"],
                "wm_online_updates": cfg["wm_online_budget"], "actor_updates": cfg["actor_budget"],
                "critic_updates": cfg["critic_budget"], "eval_episodes": n * (n + 1) // 2 * spec.budget.eval_episodes}
    return (manifest["git"] == dict(commit=record["commit"], dirty=False, upstream="origin/" + branch, ahead=0, behind=0)
            and manifest["config"] == cfg and summary["complete"] is True
            and summary["classification"] == "pilot"
            and all(summary["counts"].get(k) == v for k, v in expected.items()))


def precision_valid(folder: Path, device: str) -> bool:
    proof = json.loads((folder / "precision.json").read_text())
    return set(proof) == {"world", "actor", "critic"} and all(
        v["output"] == "torch.bfloat16" and v["weight"] == "torch.float32"
        and v["device"].split(":")[0] == device for v in proof.values())


def scnet_target(job: Job) -> dict:
    if job.host != "3090" or job.reused or job not in plan("3090"):
        raise ValueError("Only unstarted, non-reused COOM units may be transferred")
    return dict(job.record(), host="scnet-wuzhen", commit=SCNET_PIN, backend="hip",
                partition="wzhdtest")


def reserve_scnet(root: Path, job: Job) -> dict:
    """Compete with the worker's exclusive mkdir. Never overwrite a run."""
    receipt = dict(source=job.record(), target=scnet_target(job),
                   reserved_utc=datetime.now(timezone.utc).isoformat())
    folder = root / "jobs" / job.name
    folder.mkdir(mode=0o700)
    write(folder / "scnet-transfer.json", receipt)
    return receipt


def inspect(root: Path, job: Job) -> str:
    folder = root / "jobs" / job.name
    if not folder.exists():
        return "pending"
    transfer = folder / "scnet-transfer.json"
    if transfer.is_file():
        try:
            receipt = json.loads(transfer.read_text())
            if (receipt["source"] == job.record() and receipt["target"] == scnet_target(job)
                    and datetime.fromisoformat(receipt["reserved_utc"]).tzinfo is not None
                    and not any((folder / k).exists() for k in ("pid", "exit", "smoke", "pilot"))):
                return "transferred"
        except (OSError, KeyError, ValueError, TypeError):
            return "invalid"
        return "invalid"
    if not (folder / "exit").exists():
        try:
            pid = int((folder / "pid").read_text())
            args = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\x00")
            if b"worker.sh" in [a.split(b"/")[-1] for a in args] and str(job.seed).encode() in args:
                return "running"
        except (FileNotFoundError, ProcessLookupError, ValueError):
            pass
        return "interrupted"
    if (folder / "exit").read_text().strip() != "0":
        return "failed"
    path = folder / "pilot"
    try:
        if (path / "failure.json").exists() or not all((folder / f).stat().st_size for f in
                ("SHA256SUMS", "pilot/updates.jsonl", "pilot/boundaries.json", "pilot/inference.pt")):
            return "invalid"
        if not job.reused and not precision_valid(path, "cuda"):
            return "invalid"
        if valid(job, json.loads((path / "manifest.json").read_text()), json.loads((path / "summary.json").read_text())):
            return "done"
    except (FileNotFoundError, KeyError, TypeError, ValueError, AttributeError):
        return "invalid"
    return "invalid"


def choose(jobs: list[Job], states: dict) -> Job | None:
    if "running" in states.values():
        return None
    blocked = {(j.suite, j.method) for j in jobs if states[j.name] in BAD}
    return next((j for j in jobs if not j.reused and states[j.name] == "pending"
                 and (j.suite, j.method) not in blocked), None)


def refresh(root: Path, direct: bool) -> str:
    """Fetch GitHub before each launch. A stale/moved/unavailable source never starts work."""
    cwd = root / "workspace"

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, timeout=60).strip()

    if git("remote", "get-url", "origin") != ORIGIN or git("branch", "--show-current") != BRANCH:
        raise RuntimeError("Unexpected training origin or branch")
    ref = "refs/heads/" + BRANCH
    opts = ("-c", "http.proxy=", "-c", "http.https://github.com.proxy=") if direct else ()
    git(*opts, "fetch", "--no-tags", "origin", f"{ref}:refs/remotes/origin/{BRANCH}")
    if (git("status", "--porcelain") or git("rev-parse", "--abbrev-ref", "@{upstream}") != "origin/" + BRANCH
            or git("rev-parse", "HEAD", "FETCH_HEAD", "@{upstream}").splitlines() != [PIN] * 3):
        raise RuntimeError("Training tree must be clean and match the pinned GitHub commit")
    bundle = root / "next.bundle"
    git("bundle", "create", str(bundle), ref, "^HEAD^")
    if git("bundle", "list-heads", str(bundle)).split() != [PIN, ref]:
        raise RuntimeError("Unexpected training bundle")
    return bundle.name

def snapshot(root: Path, jobs: list[Job]) -> dict:
    states = {j.name: inspect(root, j) for j in jobs}
    next_job = choose(jobs, states)
    active = {}
    for job in jobs:
        if states[job.name] != "running":
            continue
        path = root / "jobs" / job.name
        phase = (path / "phase").read_text().strip() if (path / "phase").exists() else "starting"
        updates = path / "pilot" / "updates.jsonl"
        lines = updates.read_bytes().split(b"\n")[:-1] if updates.exists() else []
        active[job.name] = {"phase": phase, "pilot_blocks": len(lines),
                            "counters": json.loads(lines[-1])["counters"] if lines else {}}
    return dict(host=jobs[0].host, checked_utc=datetime.now(timezone.utc).isoformat(),
                paused=(root / "PAUSE").exists(), counts=dict(Counter(states.values())), active=active,
                next=next_job.name if next_job else None, states=states)


def write(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def serve(root: Path, jobs: list[Job], interpreters: dict, direct: bool) -> None:
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (root / "queue.pid").write_text(f"{os.getpid()}\n")
        write(root / "plan.json", [j.record() for j in jobs])
        while True:
            report = snapshot(root, jobs)
            write(root / "status.json", report)
            if report["active"] or report["paused"]:
                time.sleep(60)
                continue
            if not report["next"]:
                print("Queue finished or blocked", report["counts"], flush=True)
                return
            job = next(j for j in jobs if j.name == report["next"])
            try:
                bundle = refresh(root, direct)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                print("Git unavailable, retrying in five minutes", exc, flush=True)
                time.sleep(300)
                continue
            print(report["checked_utc"], job.name, flush=True)
            command = ["bash", "./worker.sh", job.suite, job.method, f"s{job.slot}", str(job.seed),
                       str(interpreters[job.suite]), bundle]
            with subprocess.Popen(command, cwd=root, start_new_session=True) as worker:
                while worker.poll() is None:
                    try:
                        worker.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        write(root / "status.json", snapshot(root, jobs))
                if worker.returncode:
                    print("Worker exited", job.name, worker.returncode, flush=True)
                    # A preflight refusal creates no job folder. Retry when resources are available.
                    if not (root / "jobs" / job.name).exists():
                        time.sleep(300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=LANES)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--coom-python", type=Path)
    parser.add_argument("--direct", action="store_true", help="Use direct HTTPS for this GitHub fetch")
    parser.add_argument("--unit", help="One pending COOM unit for reserve-scnet")
    parser.add_argument("action", choices=("plan", "status", "check", "serve", "reserve-scnet"))
    args = parser.parse_args()
    if args.action == "plan":
        hosts = [args.host] if args.host else LANES
        print(json.dumps([j.record() for h in hosts for j in plan(h)], indent=2))
        return
    if not args.host or not args.root or not args.root.is_absolute():
        parser.error("Pass a host and an absolute campaign root")
    root = args.root.resolve(strict=True)
    jobs = plan(args.host)
    if args.action == "reserve-scnet":
        os.umask(0o077)
        job = next((j for j in jobs if j.name == args.unit), None)
        current = json.loads((root / "plan.json").read_text())
        if not job or current != [j.record() for j in jobs] or inspect(root, job) != "pending":
            parser.error("Expected a pending unit in the exact active source plan")
        print(json.dumps(reserve_scnet(root, job)))
        return
    if args.action == "status":
        print(json.dumps(snapshot(root, jobs)))
        return
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    os.umask(0o077)
    interpreters = {"atari": args.python, "coinrun": args.python, "coom": args.coom_python}
    for job in jobs:
        path = interpreters[job.suite]
        if not path or not path.is_absolute() or not os.access(path, os.X_OK):
            parser.error(f"Missing absolute interpreter path for {job.suite}")
    subprocess.run(["bash", "-n", "worker.sh"], cwd=root, check=True)
    if args.action == "check":
        print(refresh(root, args.direct), len(jobs), snapshot(root, jobs)["counts"])
    else:
        serve(root, jobs, interpreters, args.direct)


if __name__ == "__main__":
    main()
