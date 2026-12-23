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


def replay_report(rows: list, cfg: dict) -> dict:
    """Check online storage independently of transient copies at ER boundaries."""
    b = cfg["budget_per_block"]
    slots = b["slots"]
    payload = b["length"] * (3 * 64 * 64 + 4 * (3 + cfg["course"]["actions"])) + 8
    priorities = {"awm": slots // 2, "arrow": slots // 2, "dream_rehearsal": slots}.get(cfg["method"], 0)
    online = [r["boundary"]["replay_online"] for r in rows]
    after = [r["boundary"]["replay_after_boundary"] for r in rows]
    check(cfg["replay"]["tensor_bytes_with_task_ids"] == payload * slots, "Wrong replay budget")
    for i, (start, end) in enumerate(zip(online, after)):
        extra = cfg["options"].get("slots_per_old_task", 0) if i + 1 < len(rows) else 0
        for record, expected in ((start, slots), (end, slots + extra)):
            check(record["slots"] == expected and record["tensor_bytes"] == expected * payload
                  and record["pixel_bytes"] == expected * b["length"] * 64 * 64 * 3,
                  "Replay payload diverged")
            check(record["priority_entries"] == priorities and
                  record["task_index_bytes"] == record["valid_slots"] * 8, "Replay index drift")
    return {"online_bytes": payload * slots,
            "max_boundary_bytes": max(a["tensor_bytes"] for a in after),
            "max_index_tensor_bytes": max(a["task_index_bytes"] for a in after),
            "priority_entries": priorities,
            "max_priority_entry_shallow_bytes": max(a["priority_entry_shallow_bytes"] for a in after)}


def musa_evidence(manifest: dict, summary: dict) -> dict:
    cards = manifest.get("gpu") or []
    visible = manifest.get("visible_devices") or ""
    check(manifest.get("musa") and manifest.get("torch_musa")
          and manifest.get("gpu_count") == 1 and len(cards) == 1
          and visible.isdecimal() and cards[0].split(",")[0].strip() == visible
          and summary.get("peak_musa_bytes", 0) > 0, "Missing or inconsistent MUSA evidence")
    return {"device": "musa", "physical_index": int(visible),
            "peak_musa_bytes": summary["peak_musa_bytes"]}


def hip_evidence(manifest: dict, summary: dict) -> dict:
    cards = manifest.get("gpu") or []
    check(manifest.get("accelerator_backend") == "hip" and manifest.get("hip")
          and manifest.get("hip_driver") and manifest.get("gpu_count") == 1
          and len(cards) == 1 and cards[0] and (manifest.get("gpu_memory_bytes") or 0) > 0
          and summary.get("peak_cuda_bytes", 0) > 0, "Missing or inconsistent HIP evidence")
    return {"device": "hip", "accelerator": cards[0], "hip": manifest["hip"],
            "peak_hip_bytes": summary["peak_cuda_bytes"]}


def inspect_cell(path: Path, suite: str, method: str, device: str = "cuda",
                 compute_dtype: str = "float32") -> dict:
    manifest = json.loads((path / "manifest.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    rows = json.loads((path / "boundaries.json").read_text())
    updates = [json.loads(line) for line in (path / "updates.jsonl").read_text().splitlines()]
    git, cfg = manifest["git"], manifest["config"]
    count, actions = COURSES[suite]
    prefix = "PaperSuite-v3"
    if compute_dtype == "bfloat16":
        prefix += "-bf16"
        proof = json.loads((path / "precision.json").read_text())
        check(set(proof) == {"world", "actor", "critic"} and all(
            layer["output"] == "torch.bfloat16" and layer["weight"] == "torch.float32"
            and layer["device"].split(":")[0] == device for layer in proof.values()),
            f"{path}: missing BF16 training evidence")
    check(git["upstream"] and not git["dirty"] and git["ahead"] == git["behind"] == 0,
          f"{path}: unsynchronized source")
    check(cfg["suite"] == suite and cfg["method"] == method and cfg["profile"] == "smoke"
          and cfg["course"]["actions"] == actions and cfg["device"] == device
          and cfg.get("compute_dtype", "float32") == compute_dtype
          and cfg["protocol"] == f"{prefix}-{suite}-smoke", f"{path}: wrong cell")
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
    evidence = musa_evidence(manifest, summary) if device == "musa" else {}
    if manifest.get("accelerator_backend") == "hip" or manifest.get("hip"):
        check(device == "cuda", "HIP requires the PyTorch CUDA device API")
        evidence = hip_evidence(manifest, summary)
    return {"suite": suite, "method": method, "commit": git["commit"], "seed": cfg["seed"], **evidence,
            "replay": replay_report(rows, cfg) if "replay_online" in rows[0]["boundary"] else None,
            "counters": counters, "capped_episodes": capped, "peak_cuda_bytes": summary["peak_cuda_bytes"],
            "sha256": {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                       for name in ("manifest.json", "summary.json", "boundaries.json", "updates.jsonl")}}


def check_live(tasks, cfg, counts):
    episodes = []
    for index, task in enumerate(tasks):
        episode, = task["episodes"]
        check(task["task"] == cfg["course"]["tasks"][index]
              and episode["seed"] == cfg["seed_streams"]["eval"][index][0], "Wrong CO8 task or seed")
        check(episode["terminal"] and not episode["truncated"] and not episode["capped"]
              and math.isfinite(episode["success_metric"]) and 0 <= episode["success"] <= 1
              and episode["raw_return"] == task["raw_mean"] and math.isfinite(task["raw_mean"]),
              "Invalid natural CO8 episode")
        check(0 < episode["decisions"] <= episode["raw_frames"] <= 4 * episode["decisions"],
              "Invalid CO8 tics or actions")
        episodes.append(episode)
    if counts is not None:
        for metric in ("decisions", "raw_frames"):
            check(counts[f"eval_{metric}"] == sum(e[metric] for e in episodes), f"Wrong {metric}")


def check_natural(root: Path, method: str, *, paired=False) -> dict:
    run = root / f"coom-{method}"
    reread = root / f"coom-{method}-reread"
    source = json.loads((run / "manifest.json").read_text())
    target = json.loads((reread / "manifest.json").read_text())
    for record in (source, target):
        git = record["git"]
        check(not git["dirty"] and git["ahead"] == git["behind"] == 0, "Unsynchronized run")
    check(source["config"] == target["config"] and source["config"]["profile"] == "verify"
          and source["config"]["suite"] == "coom" and source["config"]["method"] == method
          and source["adapter"] == target["adapter"], "Mismatched verification configuration")
    check(source["git"]["commit"] == target["git"]["commit"], "Mixed evaluation revisions")
    digest = hashlib.sha256()
    with (run / "inference.pt").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    check(target["inference_sha256"] == digest.hexdigest(), "Snapshot hash mismatch")
    stages = json.loads((run / "boundaries.json").read_text())
    eval_rows = json.loads((reread / "evaluation.json").read_text())
    totals = json.loads((run / "summary.json").read_text())
    repeat = json.loads((reread / "summary.json").read_text())
    check(totals["complete"] and repeat["complete"] and repeat["evaluation_only"], "Missing evaluation")
    check(all(k.startswith("eval_") for k in repeat["counts"]), "Unexpected training on reread")
    check(len(stages) == 8 and len(eval_rows) == 8 and repeat["counts"]["eval_episodes"] == 8,
          "Incomplete CO8 reread")
    episodes = [e for row in stages for task in row["tasks"] for e in task["episodes"]]
    check([len(r["tasks"]) for r in stages] == list(range(1, 9)), "Wrong verification coverage")
    check(totals["counts"]["eval_decisions"] == sum(e["decisions"] for e in episodes),
          "Wrong verification accounting")
    check(totals["counts"]["agent_decisions"] == 128 and
          totals["counts"]["wm_online_updates"] == 16 and totals["counts"]["actor_updates"] == 16,
          "Unexpected training budget on CO8 verification")
    check(len(episodes) == 36 and all(e["terminal"] and not e["capped"]
                                     and e["success"] is not None for e in episodes),
          "Expected all 36 complete CO8 episodes")
    cfg = source["config"]
    check(cfg["device"] == "cuda" and cfg["protocol"] == "PaperSuite-v3-coom-verify"
          and cfg["budget_per_block"]["eval_cap"] is None and target["evaluation_only"],
          "Wrong verification profile")
    check(not any((base / "failure.json").exists() for base in (run, reread)), "Failed run")
    for row in stages:
        check_live(row["tasks"], cfg, None)
    check_live(eval_rows, cfg, repeat["counts"])
    check(totals["counts"]["eval_episodes"] == 36 and totals["counts"]["eval_raw_frames"] ==
          sum(e["raw_frames"] for e in episodes), "Wrong totals")
    check(repeat["raw_means"] == [task["raw_mean"] for task in eval_rows], "Wrong reread means")
    final = stages[-1]["tasks"]
    differences = [{"task": a["task"], "original": a["episodes"][0], "reload": b["episodes"][0]}
                   for a, b in zip(final, eval_rows) if a != b]
    result = {"method": method, "commit": source["git"]["commit"], "inference_sha256": digest.hexdigest(),
              "seed": cfg["seed"], "total_counts": totals["counts"], "reread": repeat["counts"],
              "identical_live_episodes": len(eval_rows) - len(differences),
              "live_differences": differences,
              "sha256": {str(path): hashlib.sha256((root / path).read_bytes()).hexdigest()
                         for base, name in ((run, "boundaries.json"), (reread, "evaluation.json"),
                                            (run, "summary.json"), (reread, "summary.json"),
                                            (run, "manifest.json"), (reread, "manifest.json"))
                         for path in (Path(base.name) / name,)}}
    if paired:
        check(cfg["verify_actions_and_routes"], "Missing recorded input protocol")
        wanted = [task["episodes"][0]["decisions"] for task in final]
        verified = repeat["verified_decisions_per_task"]
        check(verified == wanted, "Incomplete fixed-input policy comparison")
        inputs = [hashlib.sha256((run / f"inputs-{i}.npz").read_bytes()).hexdigest() for i in range(8)]
        check(inputs == totals["policy_inputs"] == repeat["policy_inputs"], "Input checksum mismatch")
        result.update(fixed_input_decisions=verified, policy_input_sha256=inputs)
    return result


def inspect_diagnostic(root: Path, method: str, snapshot_sha: str) -> dict:
    path = root / f"coom-{method}"
    manifest = json.loads((path / "manifest.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    git = manifest["git"]
    check(summary["complete"] and summary["evaluation_only"] and summary["diagnostic_only"]
          and manifest["inference_sha256"] == snapshot_sha and manifest["config"]["diagnostic_task"] == 0
          and not git["dirty"] and git["ahead"] == git["behind"] == 0, "Invalid diagnostic source")
    files = sorted(path.glob("pair-*/trace-*.json"))
    traces = [json.loads(f.read_text()) for f in files]
    check(len(traces) == len(summary["trials"]) == summary["counts"]["eval_episodes"] == 4,
          "Missing diagnostics")
    for trace, trial in zip(traces, summary["trials"]):
        episode, = trial["episodes"]
        check(trial["task"] == "pitfall" and len(trace) == episode["decisions"]
              and sum(r["reward"] for r in trace) == episode["raw_return"]
              and sum(r["frames"] for r in trace) == episode["raw_frames"], "Invalid trace")
    first = {k: next((i for i, (a, b) in enumerate(zip(*traces[:2])) if a[k] != b[k]), None)
             for k in traces[0][0]}
    return {"method": method, "commit": git["commit"], "first_difference_zero_based": first,
            "returns": [t["raw_mean"] for t in summary["trials"]],
            "sha256": [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Parent of <suite>-<method> run directories")
    parser.add_argument("--device", choices=("cuda", "musa"), default="cuda",
                        help="Required backend of the entire smoke and storage matrices")
    parser.add_argument("--compute-dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--natural", type=Path, help="Parent of CO8 verify and reread runs")
    parser.add_argument("--natural-controls", type=Path, help="CO8 verification of the six additional controls")
    parser.add_argument("--storage", type=Path, help="Additional full matrix with runtime replay measurements")
    parser.add_argument("--paired", type=Path, help="All eight CO8 verify runs with recorded policy inputs")
    parser.add_argument("--diagnostics", type=Path, help="Four repeated Pitfall traces per affected method")
    parser.add_argument("--report-live-differences", action="store_true",
                        help="Retain unequal live episodes in JSON. Fixed-input checks remain strict.")
    args = parser.parse_args()
    if args.diagnostics and not args.natural_controls:
        parser.error("--diagnostics requires --natural-controls")
    if args.natural_controls and not args.natural:
        parser.error("--natural-controls requires --natural")
    root = ROOT / args.directory
    cells = [inspect_cell(root / f"{suite}-{method}", suite, method, args.device, args.compute_dtype)
             for suite in COURSES for method in METHODS]
    check(len({c["commit"] for c in cells}) == 1, "Mixed training revisions")
    check(len({c["seed"] for c in cells}) == 1, "Mixed seed set")
    report = {"scope": "execution smoke only", "compute_dtype": args.compute_dtype, "checked": len(cells), "cells": cells}
    if args.storage:
        storage = [inspect_cell(ROOT / args.storage / f"{s}-{m}", s, m, args.device, args.compute_dtype)
                   for s in COURSES for m in METHODS]
        check(len({c["commit"] for c in storage}) == 1 and all(c["replay"] is not None for c in storage),
              "Missing replay measurements or mixed revisions")
        check(all(c["seed"] == cells[0]["seed"] for c in storage), "Storage run seed mismatch")
        report["storage"] = storage
    if args.natural:
        report["natural"] = [check_natural(ROOT / args.natural, m) for m in ("awm", "arrow")]
    if args.natural_controls:
        report["natural"].extend(check_natural(ROOT / args.natural_controls, m)
                                 for m in METHODS if m not in ("awm", "arrow"))
        check(len({c["commit"] for c in report["natural"]}) == 1, "Mixed CO8 verify revisions")
    if args.paired:
        report["paired"] = [check_natural(ROOT / args.paired, m, paired=True) for m in METHODS]
        check(len({c["commit"] for c in report["paired"]}) == 1, "Mixed input verification revisions")
    if args.diagnostics:
        snapshots = {row["method"]: row["inference_sha256"] for row in report["natural"]}
        report["diagnostics"] = [inspect_diagnostic(ROOT / args.diagnostics, m, snapshots[m])
                                 for m in ("dv3", "pwm")]
    runs = report.get("natural", []) + report.get("paired", [])
    check(all(row["seed"] == cells[0]["seed"] for row in runs), "Verification seed mismatch")
    print(json.dumps(report, indent=2, allow_nan=False))
    if not args.report_live_differences and any(row["live_differences"] for row in runs):
        raise SystemExit("Live CO8 episodes differed. See live_differences in the JSON report.")


if __name__ == "__main__":
    main()
