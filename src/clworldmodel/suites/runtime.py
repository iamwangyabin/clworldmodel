# SPDX-License-Identifier: Apache-2.0
"""Single-stream training. A replay column holds one task and T executed actions."""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..evaluation.metrics import boundary_retention
from .envs import open_task
from ..precision import autocast_context
from .spec import Experiment


def write(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def sequence(images, actions, rewards, terminals, starts, n):
    """CPU tensors [T,1,...], including action leading to each post-action frame."""
    x = np.asarray(images)
    if x.shape != (len(actions), 64, 64, 3) or x.dtype != np.uint8:
        raise ValueError("Expected T × 64 × 64 × 3 uint8")
    def scalar(values):
        return torch.as_tensor(values, dtype=torch.float32).reshape(len(actions), 1, 1)
    return (F.one_hot(torch.tensor(actions, dtype=torch.long), n).float()[:, None],
            torch.from_numpy(x).permute(0, 3, 1, 2)[:, None], scalar(rewards),
            1 - scalar(terminals), scalar(starts))


@contextmanager
def frozen(agent):
    """Keep model modes and every training RNG stream independent of evaluation."""
    states = [(m, m.training) for m in agent.modules().values()]
    python, numpy = random.getstate(), np.random.get_state()
    try:
        for module, _ in states:
            module.eval()
        device = agent.spec.device
        rng = (torch.random.fork_rng(devices=[0], device_type="musa") if device == "musa"
               else torch.random.fork_rng(devices=[0] if device == "cuda" else []))
        with torch.no_grad(), rng:
            yield
    finally:
        for module, mode in states:
            module.train(mode)
        random.setstate(python)
        np.random.set_state(numpy)


def evaluate(agent, task, counts, split="eval", policy=None, *, trace=None, inputs=None):
    spec = agent.spec
    b = spec.budget
    episodes = []
    with frozen(agent), autocast_context(agent.spec.device, agent.spec.compute_dtype):
        for episode in range(b.eval_episodes):
            seed = spec.seed_for(split, task, episode)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            env, frame = open_task(spec, task, split, episode)
            try:
                act = agent.policy(False) if policy is None else policy()
                total = 0.
                steps = 0
                frames = 0
                while True:
                    action = act(frame, steps == 0)
                    if inputs is not None:
                        inputs.append((frame.copy(), action, getattr(act, "route", -1)))
                    if trace is not None:
                        rgb = hashlib.sha256(frame.tobytes()).hexdigest()
                    frame, reward, term, trunc, info = env.step(action)
                    if trace is not None:
                        trace.append(dict(rgb_sha256=rgb, action=action, reward=float(reward),
                                          frames=info["raw_frames"], route=getattr(act, "route", None)))
                    total += float(reward)
                    steps += 1
                    frames += info["raw_frames"]
                    if term or trunc or steps == b.eval_cap:
                        break
                counts[split + "_reset_frames"] += getattr(env, "reset_frames", 0)
                counts[split + "_decisions"] += steps
                counts[split + "_raw_frames"] += frames
                counts[split + "_episodes"] += 1
                episodes.append(dict(seed=seed, raw_return=total, decisions=steps,
                                     raw_frames=frames, terminal=bool(term), truncated=bool(trunc),
                                     capped=not (term or trunc), success=info.get("success"),
                                     success_metric=info.get("success_metric"),
                                     route=getattr(act, "route", None)))
            finally:
                env.close()
    return {"task": spec.course.tasks[task], "episodes": episodes,
            "raw_mean": float(np.mean([e["raw_return"] for e in episodes]))}


def replay_usage(agent) -> dict[str, int]:
    """Measure allocated CPU tensor storage including historical replay and task indices."""
    active = getattr(agent.replay, "replays", (agent.replay,))
    bufs = (*active, *getattr(agent, "history", ()))
    fields = ("obss", "acts", "rews", "conts", "resets", "task_ids")
    def storage(t):
        return t.untyped_storage().nbytes()
    # Count priority entries separately from the SortedList allocator and Python runtime.
    priorities = [getattr(b, "collection", ()) for b in bufs]
    return {
        "slots": sum(b.n for b in bufs),
        "valid_slots": sum(b.n_valid for b in bufs),
        "pixel_bytes": sum(storage(b.obss) for b in bufs),
        "tensor_bytes": sum(storage(getattr(b, key)) for b in bufs for key in fields),
        "task_index_bytes": sum(storage(v) for b in bufs for v in b.valid_slots_by_task.values()),
        "priority_entries": sum(map(len, priorities)),
        "priority_entry_shallow_bytes": sum(sys.getsizeof(entry) + sum(map(sys.getsizeof, entry))
                                            for index in priorities for entry in index),
    }


@contextmanager
def verify_precision(groups: dict[str, torch.nn.Module]):
    """Witness one gradient-bearing BF16 operator per network on the real update."""
    evidence = {}
    handles = {name: [] for name in groups}

    def remove(name):
        while handles[name]:
            handles[name].pop().remove()

    def observe(name, path):
        def record(layer, inputs, output):
            if (torch.is_grad_enabled() and output.requires_grad
                    and output.dtype == torch.bfloat16 and layer.weight.dtype == torch.float32):
                evidence[name] = dict(module=path, output=str(output.dtype),
                                      weight=str(layer.weight.dtype), device=str(output.device))
                remove(name)
        return record

    try:
        for name, network in groups.items():
            for path, layer in network.named_modules():
                if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
                    handles[name].append(layer.register_forward_hook(observe(name, path)))
        yield evidence
        missing = sorted(groups.keys() - evidence.keys())
        if missing:
            raise RuntimeError(f"Missing BF16 training outputs for {missing}")
    finally:
        for name in groups:
            remove(name)


def train_stage(agent, task, counts, out):
    spec = agent.spec
    b = spec.budget
    agent.begin(task)
    env, frame = open_task(spec, task, "train")
    try:
        first = True
        act = agent.policy(True)
        for block in range(b.blocks):
            raw = 0.
            with torch.no_grad(), autocast_context(spec.device, spec.compute_dtype):
                for _ in range(b.decisions // b.length):
                    images, actions, rewards, terminals, starts = [], [], [], [], []
                    for _ in range(b.length):
                        action = act(frame, first)
                        new, reward, term, trunc, info = env.step(action)
                        raw += float(reward)
                        counts["agent_decisions"] += 1
                        counts["raw_frames"] += info["raw_frames"]
                        images.append((frame if term and not spec.course.episode_image_available else new).copy())
                        actions.append(action)
                        rewards.append(float(reward) * spec.course.reward_scale[task])
                        terminals.append(bool(term))
                        starts.append(first)
                        first = bool(term or trunc)
                        frame = env.reset()[0] if first else new
                    agent.observe(sequence(images, actions, rewards, terminals, starts, spec.course.actions))
                    counts["collected_transitions"] += b.length
            if task == block == 0 and spec.compute_dtype == "bfloat16":
                with verify_precision(agent.precision_modules()) as evidence:
                    metrics = agent.learn(block, counts)
                write(out / "precision.json", evidence)
            else:
                metrics = agent.learn(block, counts)
            if spec.wm_grad_guard:
                metrics["wm_guard"] = agent.wm_guard.stats()
                if metrics["wm_guard"]["accepted"] != counts["wm_online_updates"]:
                    raise RuntimeError("Guarded WM update accounting mismatch")
            with (out / "updates.jsonl").open("a") as log:
                log.write(json.dumps(dict(stage=task, block=block, raw_reward_sum=raw,
                                          counters=dict(counts), **metrics), allow_nan=False) + "\n")
    finally:
        counts["reset_frames"] += getattr(env, "reset_frames", 0)
        env.close()


def make_agent(spec: Experiment):
    from .dreamer import Dreamer
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    torch.set_num_threads(2)
    if spec.method == "awm":
        from .awm import AutoRoute
        agent = AutoRoute(spec)
    elif spec.method == "pwm":
        from .pwm import Progressive
        agent = Progressive(spec)
    elif spec.method in ("er", "ewc", "packnet"):
        from .controls import PrivateHeads
        agent = PrivateHeads(spec)
    else:
        agent = Dreamer(spec)
    return agent


def check_snapshot(spec, payload):
    if (payload.get("resumable") is not False or payload["config"] != spec.resolved()
            or payload["counters"]["agent_decisions"] != spec.resolved()["decision_budget"]):
        raise ValueError("Snapshot must match the entire requested course and protocol")


def restore_agent(spec, payload):
    """Reconstruct only declared topologies. No collection, replay insertion or updates."""
    check_snapshot(spec, payload)
    agent = make_agent(spec)
    for i in range(len(spec.course.tasks)):
        agent.begin(i)
    states = payload["state"]
    for key, module in agent.modules().items():
        module.load_state_dict(states[key], strict=True)
        module.to(agent.device).eval().requires_grad_(False)
    if hasattr(agent, "prototypes"):
        agent.prototypes.total[:] = states["prototype_sum"].cpu().numpy()
        agent.prototypes.count[:] = states["prototype_n"].cpu().numpy()
    if spec.method == "awm":
        if agent.wm.rssm.adaptive_compression_layout() != states["layout"]:
            raise ValueError("AWM compression layout differs from snapshot")
        agent.teacher = None
    return agent


def diagnose_snapshot(spec, out: Path, path: Path, task: int):
    """Repeat a frozen evaluation twice in each of two fresh game directories."""
    agent = restore_agent(spec, torch.load(path, map_location="cpu", weights_only=True))
    counts = Counter()
    rows = []
    for pair in range(2):
        directory = out / f"pair-{pair}"
        directory.mkdir()
        previous = Path.cwd()
        try:
            os.chdir(directory)
            for trial in range(2):
                trace = []
                row = evaluate(agent, task, counts, trace=trace)
                write(directory / f"trace-{trial}.json", trace)
                rows.append(row)
        finally:
            os.chdir(previous)
    summary = dict(complete=True, evaluation_only=True, diagnostic_only=True,
                   counts=dict(counts), trials=rows)
    write(out / "summary.json", summary)
    return summary


def save_inputs(path: Path, steps: list) -> str:
    """Store a held-out episode outside replay. The checksum covers actions and routes too."""
    frames, actions, routes = zip(*steps)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, frames=np.stack(frames), actions=np.asarray(actions, dtype=np.int32),
                            routes=np.asarray(routes, dtype=np.int32))
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_inputs(agent, index: int, path: Path, expected_sha: str) -> int:
    """Compare every action and inferred route from the same ordered inputs, without a game."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError(f"Input checksum changed for task {index}")
    with np.load(path, allow_pickle=False) as episode:
        images, actions, routes = episode["frames"], episode["actions"], episode["routes"]
    if (len(images) == 0 or images.shape != (len(images), 64, 64, 3) or images.dtype != np.uint8
            or actions.shape != routes.shape or actions.shape != (len(images),)):
        raise ValueError(f"Invalid recorded policy inputs for task {index}")
    with frozen(agent), autocast_context(agent.spec.device, agent.spec.compute_dtype):
        seed = agent.spec.seed_for("eval", index)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        act = agent.policy(False)
        for i, frame in enumerate(images):
            if act(frame, i == 0) != actions[i] or getattr(act, "route", -1) != routes[i]:
                raise ValueError(f"Policy mismatch on task {index} at decision {i}")
    return len(images)


def evaluate_snapshot(spec, out, path, *, check_actions=False):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    agent = restore_agent(spec, payload)
    counts = Counter()
    results = [evaluate(agent, i, counts) for i in range(len(spec.course.tasks))]
    write(out / "evaluation.json", results)
    summary = {"complete": True, "evaluation_only": True, "counts": dict(counts),
               "raw_means": [r["raw_mean"] for r in results]}
    if check_actions:
        source = json.loads((path.parent / "summary.json").read_text())
        original = json.loads((path.parent / "boundaries.json").read_text())[-1]["tasks"]
        receipts = source["policy_inputs"]
        checked = []
        for i in range(len(spec.course.tasks)):
            length = replay_inputs(agent, i, path.parent / f"inputs-{i}.npz", receipts[i])
            if length != original[i]["episodes"][0]["decisions"]:
                raise ValueError(f"Missing decisions for task {i}")
            checked.append(length)
        summary["verified_decisions_per_task"] = checked
        summary["policy_inputs"] = receipts
    write(out / "summary.json", summary)
    return summary


def run(spec: Experiment, out: Path, *, check_actions=False):
    agent = make_agent(spec)
    if spec.wm_grad_guard:
        from .wm_guard import WorldGradientGuard

        def audit(event: dict) -> None:
            with (out / "wm_guard.jsonl").open("a") as log:
                log.write(json.dumps(event, allow_nan=False) + "\n")

        agent.wm_guard = WorldGradientGuard(agent.device, audit)
    counts = Counter()
    rows = []
    raw = []
    receipts = []
    for task in range(len(spec.course.tasks)):
        train_stage(agent, task, counts, out)
        def validate(index, split, policy):
            return evaluate(agent, index, counts, split, policy)["raw_mean"]
        allocated = replay_usage(agent)
        if allocated["tensor_bytes"] != spec.resolved()["replay"]["tensor_bytes_with_task_ids"]:
            raise RuntimeError("Allocated replay payload differs from the declared online budget")
        boundary = agent.boundary(validate, counts)
        boundary["replay_online"] = allocated
        boundary["replay_after_boundary"] = replay_usage(agent)
        results = []
        for i in range(task + 1):
            capture = check_actions and task == len(spec.course.tasks) - 1
            inputs = [] if capture else None
            results.append(evaluate(agent, i, counts, inputs=inputs))
            if capture:
                receipts.append(save_inputs(out / f"inputs-{i}.npz", inputs))
        models = agent.modules()
        params = {id(p): p for m in models.values() for p in m.parameters()}
        rows.append(dict(stage=task, tasks=results, boundary=boundary, counters=dict(counts),
                         allocated_parameters=sum(p.numel() for p in params.values()),
                         parameter_bytes=sum(p.numel() * p.element_size() for p in params.values())))
        raw.append([row["raw_mean"] for row in results])
        write(out / "boundaries.json", rows)
        print(json.dumps({"stage": task, "decisions": counts["agent_decisions"],
                          "evaluated": len(results)}), flush=True)
    plan = spec.resolved()
    if (counts["agent_decisions"] != plan["decision_budget"]
            or counts["collected_transitions"] != counts["agent_decisions"]
            or counts["wm_online_updates"] != plan["wm_online_budget"]
            or counts["actor_updates"] != plan["actor_budget"]
            or counts["critic_updates"] != plan["critic_budget"]):
        raise RuntimeError("Executed budgets differ from the registered course")
    if spec.profile != "smoke":
        tmp = out / "inference.pt.tmp"
        torch.save({"config": plan, "state": agent.state(), "counters": dict(counts),
                    "resumable": False}, tmp)
        os.replace(tmp, out / "inference.pt")
    summary = {"complete": True, "counts": dict(counts), "raw": boundary_retention(raw),
               "classification": plan["classification"], "resumable": False,
               "peak_cuda_bytes": torch.cuda.max_memory_allocated() if spec.device == "cuda" else 0}
    if spec.wm_grad_guard:
        summary["wm_guard"] = agent.wm_guard.stats()
    if spec.device == "musa":
        summary["peak_musa_bytes"] = torch.musa.max_memory_allocated()
    if check_actions:
        summary["policy_inputs"] = receipts
    if all(e["success"] is not None for r in rows for t in r["tasks"] for e in t["episodes"]):
        summary["success"] = boundary_retention([
            [np.mean([e["success"] for e in t["episodes"]]) for t in row["tasks"]] for row in rows])
    write(out / "summary.json", summary)
    return summary
