# SPDX-License-Identifier: Apache-2.0
"""Explicit reset, uint8 HWC, discrete action, raw reward, actual frame delta."""
from __future__ import annotations
from .spec import Experiment


def inspect(spec: Experiment) -> dict:
    from ..reference.coom import inspect_co8
    result = inspect_co8()
    if tuple(result["scenarios"]) != spec.course.tasks:
        raise ValueError("COOM schedule drift")
    return result


def open_task(spec: Experiment, index: int, split: str, episode: int = 0):
    from ..reference.coom import CO8Task
    seed = spec.seed_for(split, index, episode)
    action_seed = spec.seed_for("action", index, episode)
    env = CO8Task(index, seed, action_seed)()
    return env, env.reset()[0]
