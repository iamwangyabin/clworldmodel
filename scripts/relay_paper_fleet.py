#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Copy pilot logs to a connected checkout and relay a fresh GitHub ref to idle queues."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

from paper_fleet import BRANCH, LANES, PIN, choose, plan, refresh, write

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
       "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2"]


def eligible(host: str, report: dict):
    jobs = plan(host)
    if report["host"] != host or set(report["states"]) != {j.name for j in jobs}:
        raise ValueError(f"Unexpected queue on {host}")
    if report["active"] or report["paused"]:
        return None
    job = choose(jobs, report["states"])
    if report["next"] != (job.name if job else None):
        raise ValueError("Queue changed or inconsistent")
    return job


def sync(root: Path, host: str, remote: str, mode: str) -> dict:
    def ssh(command: str, data: bytes = b"") -> str:
        return subprocess.check_output([*SSH, host, f'set -eu; cd "$HOME/{remote}"; ' + command],
                                       input=data, timeout=90).decode()

    report = json.loads(ssh("bash queue.sh status"))
    job = eligible(host, report)
    print(report["checked_utc"], host, report["counts"], flush=True)
    dest = root / "backup" / host
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "status.json", report)
    if mode == "probe" or (mode == "watch" and job and not (root / "PAUSE_RELAY").exists()):
        bundle = root / refresh(root, False)
        name = "probe.bundle" if mode == "probe" else f"relay-{job.name}.bundle"
        check = (f'umask 077; cat > {name}.tmp; mv {name}.tmp {name}; '
                 f'git -C workspace bundle verify ../{name} >/dev/null; '
                 f'test "$(git -C workspace bundle list-heads ../{name})" = "{PIN} refs/heads/{BRANCH}"; '
                 'source ./interpreters; test -x "$TRAIN_PYTHON"; ')
        if host == "3090":
            check += 'test -x "$COOM_PYTHON"; '
        if mode == "probe":
            ssh(check, bundle.read_bytes())
            print(host, "verified relay transport", flush=True)
        else:
            py = "COOM_PYTHON" if job.suite == "coom" else "TRAIN_PYTHON"
            # This is the same guarded worker used by the host. Its lock and exclusive
            # output directory also cover a race with the host's own fetch.
            command = (f'nohup setsid bash ./worker.sh {job.suite} {job.method} s{job.slot} {job.seed} '
                       f'"${py}" {name} </dev/null >>relay.log 2>&1 &')
            ssh(check + command, bundle.read_bytes())
            print(host, "requested", job.name, flush=True)
    subprocess.run(["rsync", "-rt", "--exclude=*.tmp", "--exclude=_vizdoom", "-e", shlex.join(SSH),
                    f"{host}:{remote}/jobs/", str(dest / "jobs") + "/"], check=True, timeout=900)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("backup", "probe", "watch"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--remote-dir", required=True)
    args = parser.parse_args()
    if not args.root.is_absolute() or not re.fullmatch(r"[a-zA-Z0-9_-]+", args.remote_dir):
        parser.error("Pass an absolute local root and a single remote directory name under HOME")
    root = args.root.resolve(strict=True)
    os.umask(0o077)
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    with (root / "relay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "watch":
            (root / "relay.pid").write_text(str(os.getpid()) + "\n")
        while not (root / "STOP_RELAY").exists():
            reports = {}
            for host in LANES:
                try:
                    reports[host] = sync(root, host, args.remote_dir, args.mode)
                except (subprocess.SubprocessError, OSError, ValueError, KeyError, RuntimeError) as exc:
                    print(datetime.now(timezone.utc).isoformat(), host, type(exc).__name__, str(exc), flush=True)
            if args.mode != "watch":
                return int(len(reports) != len(LANES))
            if len(reports) == len(LANES) and all(not r["active"] and not r["next"] for r in reports.values()):
                return 0
            time.sleep(900)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
