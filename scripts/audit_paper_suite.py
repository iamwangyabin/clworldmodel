#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify a complete set of v3 smoke cells from their raw logs, without training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("dv3", "arrow", "er", "ewc", "packnet", "dream_rehearsal", "pwm", "awm")
COURSES = {"atari": (6, 18), "coinrun": (6, 15), "coom": (8, 12)}


def check(condition, label):
    if not condition:
        raise ValueError(label)


def inspect_cell(path: Path, suite: str, method: str) -> dict:
    manifest = json.loads((path / "manifest.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    rows = json.loads((path / "boundaries.json").read_text())
    updates = [json.loads(line) for line in (path / "updates.jsonl").read_text().splitlines()]
    git, cfg = manifest["git"], manifest["config"]
    count, actions = COURSES[suite]
    check(git["upstream"] and not git["dirty"] and git["ahead"] == git["behind"] == 0,
          f"{path}: unsynchronized source")
    check(cfg["suite"] == suite and cfg["method"] == method and cfg["profile"] == "smoke"
          and cfg["course"]["actions"] == actions and cfg["device"] == "cuda"
          and cfg["protocol"] == f"PaperSuite-v3-{suite}-smoke", f"{path}: wrong cell")
    check(summary["complete"] and not (path / "failure.json").exists(), f"{path}: incomplete")
    check(len(rows) == count and len(updates) == 2 * count, f"{path}: wrong schedule")
    counters = summary["counts"]
    check(counters == rows[-1]["counters"], f"{path}: missing final ledgers")
    for j, data in enumerate(updates):
        check(data["stage"] == j // 2 and data["block"] == j % 2, f"{path}: block order")
        check(all(math.isfinite(data[key]) for key in ("world_loss", "ac_loss", "raw_reward_sum")),
              f"{path}: nonfinite loss or reward")
        check(data["counters"]["agent_decisions"] == 8 * (j + 1), f"{path}: collection clock")
    expected = {"agent_decisions": count * 16, "collected_transitions": count * 16,
                "wm_online_updates": 2 * count, "actor_updates": 2 * count,
                "critic_updates": 2 * count, "eval_episodes": count * (count + 1) // 2}
    extra = {
        "packnet": {"packnet_recovery_updates": count},
        "ewc": {"fisher_batches": count},
        "dream_rehearsal": {"extra_actor_updates": count * (count - 1) // 2},
        "awm": {"awm_compression_updates": 4 * count, "awm_consolidation_updates": count,
                "selection_episodes": count * (count + 1), "compress_episodes": count * 5},
    }
    expected.update(extra.get(method, {}))
    for key, target in expected.items():
        check(counters[key] == target, f"{path}: {key} != {target}")
    eval_decisions = 0
    capped = 0
    raw = []
    for stage, row in enumerate(rows):
        tasks = row["tasks"]
        check(row["stage"] == stage and len(tasks) == stage + 1, f"{path}: coverage")
        check([t["task"] for t in tasks] == cfg["course"]["tasks"][:stage + 1], f"{path}: order")
        raw.append([t["raw_mean"] for t in tasks])
        if method == "pwm":
            check(row["boundary"]["frozen_experts"] == 4 * stage, f"{path}: expert schedule")
        if method == "er":
            check(row["boundary"]["historical_slots"] == min(stage + 1, count - 1),
                  f"{path}: expected stored ER history")
        for index, task in enumerate(tasks):
            episode, = task["episodes"]
            check(episode["seed"] == cfg["seed_streams"]["eval"][index][0]
                  and episode["seed"] != cfg["seed_streams"]["train"][index][0],
                  f"{path}: evaluation stream")
            check(math.isfinite(episode["raw_return"]) and episode["raw_return"] == task["raw_mean"],
                  f"{path}: raw episode")
            check(1 <= episode["decisions"] <= 8 and episode["raw_frames"] > 0, f"{path}: episode counters")
            if method in ("er", "ewc", "packnet", "pwm", "awm"):
                check(0 <= episode["route"] <= stage, f"{path}: ineligible route")
            eval_decisions += episode["decisions"]
            capped += int(episode["capped"])
    check(counters["eval_decisions"] == eval_decisions, f"{path}: evaluation budget")
    check(summary["raw"]["per_task_forgetting"] ==
          [r[i] - raw[-1][i] for i, r in enumerate(raw)], f"{path}: retention mismatch")
    return {"suite": suite, "method": method, "commit": git["commit"], "seed": cfg["seed"],
            "counters": counters, "capped_episodes": capped, "peak_cuda_bytes": summary["peak_cuda_bytes"],
            "sha256": {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                       for name in ("manifest.json", "summary.json", "boundaries.json", "updates.jsonl")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Parent of <suite>-<method> run directories")
    args = parser.parse_args()
    root = ROOT / args.directory
    cells = [inspect_cell(root / f"{suite}-{method}", suite, method)
             for suite in COURSES for method in METHODS]
    check(len({c["commit"] for c in cells}) == 1, "Mixed training revisions")
    check(len({c["seed"] for c in cells}) == 1, "Mixed seed set")
    print(json.dumps({"scope": "execution smoke only", "checked": len(cells),
                      "cells": cells}, indent=2))


if __name__ == "__main__":
    main()
