# SPDX-License-Identifier: Apache-2.0
"""Explicit reset, uint8 HWC, discrete action, raw reward, measured frame deltas."""
from __future__ import annotations

from importlib.metadata import version

from .spec import Experiment


def inspect(spec: Experiment) -> dict:
    if spec.suite == "atari":
        if version("ale-py") != "0.11.1" or version("gymnasium") != "1.1.1":
            raise ValueError("Install the pinned Atari extra")
        return {"adapter": "AtariPreprocessing", "ale": version("ale-py"), "noop_max": 30,
                "repeat_action_probability": 0., "full_action_space": True}
    if spec.suite == "coinrun":
        from ..environments.coinrun import COINRUN_TASKS, PROCGEN_COMMIT, CoinRunFactory
        if spec.course.tasks != COINRUN_TASKS or version("procgen") != "0.10.7+5e1dbf3":
            raise ValueError("Expected the project Procgen build and original task order")
        return {"procgen": version("procgen"), "commit": PROCGEN_COMMIT,
                "options": [CoinRunFactory(t).options for t in COINRUN_TASKS]}
    from ..reference.coom import inspect_co8
    result = inspect_co8()
    if tuple(result["scenarios"]) != spec.course.tasks:
        raise ValueError("COOM schedule drift")
    return result


class FrameDeltas:
    """Count executed frames, including repeat-shortening, and reset no-ops separately."""

    def __init__(self, env, counter=None):
        self.env = env
        self.counter = counter
        self.reset_frames = 0

    def reset(self, **kwargs):
        before = self.counter.frames if self.counter else 0
        result = self.env.reset(**kwargs)
        if self.counter:
            self.reset_frames += self.counter.frames - before
        return result

    def step(self, action):
        before = self.counter.frames if self.counter else 0
        frame, reward, term, trunc, _ = self.env.step(action)
        frames = self.counter.frames - before if self.counter else 1
        return frame, reward, term, trunc, {"raw_frames": frames}

    def close(self):
        self.env.close()


def _atari(name, action_seed):
    import ale_py
    import gymnasium as gym

    class Count(gym.Wrapper):
        frames = 0

        def step(self, action):
            result = self.env.step(action)
            self.frames += 1
            return result

    gym.register_envs(ale_py)
    native = Count(gym.make(name, frameskip=1, repeat_action_probability=0.,
                            full_action_space=True))
    env = gym.wrappers.AtariPreprocessing(native, frame_skip=4, screen_size=64,
                                          grayscale_obs=False, scale_obs=False, noop_max=30)
    env.action_space.seed(action_seed)
    return FrameDeltas(env, native)


def open_task(spec: Experiment, index: int, split: str, episode: int = 0):
    seed = spec.seed_for(split, index, episode)
    action_seed = spec.seed_for("action", index, episode)
    name = spec.course.tasks[index]
    if spec.suite == "atari":
        env = _atari(name, action_seed)
    elif spec.suite == "coinrun":
        from ..environments.coinrun import CoinRunFactory
        env = FrameDeltas(CoinRunFactory(name).prepare(1, action_seed))
    else:
        from ..reference.coom import CO8Task
        env = CO8Task(index, seed, action_seed)()
    try:
        frame, _ = env.reset(seed=seed) if isinstance(env, FrameDeltas) else env.reset()
        return env, frame
    except BaseException:
        env.close()
        raise
