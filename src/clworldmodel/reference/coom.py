# SPDX-License-Identifier: Apache-2.0
"""Single-scenario CO8 workers. The scheduler owns task changes and evaluation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
from COOM.env import scenario
from COOM.env.builder import build_multi_discrete_actions, make_env
from COOM.utils.config import Sequence, sequence_scenarios, sequence_tasks


PROTOCOL = "COOM-CO8-RGB64-v1"
UPSTREAM = "7929801176c6e2e036c7c1c7dd6ce9b84a9d1f3e"
SCENARIOS = tuple(sequence_scenarios[Sequence.CO8])
IMAGE_SHAPE = (64, 64, 3)
FRAME_SKIP = 4


def inspect_co8() -> dict[str, object]:
    """Resolve the benchmark and fingerprint its external assets without starting Doom."""
    actions = build_multi_discrete_actions()
    if len(SCENARIOS) != 8 or sequence_tasks[Sequence.CO8] != ["default"]:
        raise ValueError("Expected COOM CO8 with eight default scenarios")
    if len(actions) != 12 or len(set(map(tuple, actions))) != 12:
        raise ValueError("CO8 requires 12 distinct joint actions")
    root = Path(scenario.__file__).resolve().parent / "scenarios"
    assets = {}
    for task in SCENARIOS:
        for filename in ("conf.cfg", "default.wad"):
            path = root / task.name.lower() / filename
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Use the pinned COOM source checkout.")
            assets[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    checkout = root.parents[2]
    if not (checkout / ".git").exists():
        raise ValueError("Use the editable COOM Git checkout in requirements/coom.txt")
    git = ["git", "-C", str(checkout)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM:
        raise ValueError(f"Expected COOM commit {UPSTREAM}, got {commit}")
    status = subprocess.check_output(
        [*git, "status", "--porcelain", "--untracked-files=no", "--", "COOM"], text=True
    )
    if status:
        raise ValueError(f"Modified COOM sources or assets: {status}")
    return {
        "protocol": PROTOCOL,
        "upstream_commit": commit,
        "scenarios": [task.name.lower() for task in SCENARIOS],
        "variant": "default",
        "actions": actions,
        "frame_skip": FRAME_SKIP,
        "image_shape": list(IMAGE_SHAPE),
        "image_format": "single HWC uint8 RGB, OpenCV INTER_LINEAR",
        "reward": "COOM dense",
        "asset_sha256": assets,
    }


def rgb64(frame: np.ndarray, *, terminal: bool) -> np.ndarray:
    """Convert native HWC RGB pixels, including COOM's missing-state terminal image."""
    if frame.shape != (120, 160, 3):
        raise ValueError(f"Unexpected CO8 frame shape {frame.shape}")
    if frame.dtype != np.uint8:
        if terminal and frame.dtype == np.float32 and not frame.any():
            return np.zeros(IMAGE_SHAPE, dtype=np.uint8)
        raise ValueError(f"Expected CO8 uint8 pixels, got {frame.dtype}")
    return cv2.resize(frame, IMAGE_SHAPE[:2], interpolation=cv2.INTER_LINEAR)


@dataclass(frozen=True)
class CO8Task:
    """Picklable worker factory. Allocate independent seeds for each worker and split."""

    index: int
    seed: int
    action_seed: int

    def __post_init__(self) -> None:
        if type(self.index) is not int or not 0 <= self.index < len(SCENARIOS):
            raise ValueError("CO8 index must be an integer in [0, 7]")
        for seed in (self.seed, self.action_seed):
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("CO8 seeds must be unsigned 32-bit integers")

    def resolved(self) -> dict[str, object]:
        return {
            "protocol": PROTOCOL,
            "scenario": SCENARIOS[self.index].name.lower(),
            "seed": self.seed,
            "action_seed": self.action_seed,
            "frame_skip": FRAME_SKIP,
            "render": False,
            "test_only": False,
        }

    def __call__(self) -> CO8Env:
        return CO8Env(self)


class CO8Env(gym.Env):
    """Explicit reset, scalar discrete action, single RGB frame. No sequence metadata."""

    def __init__(self, task: CO8Task):
        super().__init__()
        self._task = task
        self.observation_space = gym.spaces.Box(0, 255, IMAGE_SHAPE, dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(12, seed=task.action_seed)
        self._env = self._build()
        self._needs_reset = True

    def _build(self):
        # COOM applies the seed at construction and changes frame skip if test_only=True.
        return make_env(
            SCENARIOS[self._task.index],
            doom_kwargs=dict(
                env="default",
                action_space_fn=build_multi_discrete_actions,
                frame_skip=FRAME_SKIP,
                seed=self._task.seed,
                render=False,
                test_only=False,
            ),
            wrapper_config={"sparse_rewards": False},
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if options:
            raise ValueError("CO8 worker does not accept reset options")
        self._needs_reset = True
        if seed is not None:
            if seed != self._task.seed:
                raise ValueError("Create a new CO8Task to change the recorded worker seed")
            self._env.close()
            self._env = self._build()
        super().reset(seed=seed)
        image, _ = self._env.reset()
        pixels = rgb64(image, terminal=False)
        self._needs_reset = False
        return pixels, {}

    def step(self, action: int):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Reset the CO8 worker before stepping")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError(f"Invalid CO8 action {action!r}")
        native = self._env.unwrapped
        before = native.game.get_episode_time()
        image, reward, terminated, truncated, _ = self._env.step(int(action))
        self._needs_reset = bool(terminated or truncated)
        info = {"raw_frames": native.game.get_episode_time() - before}
        if self._needs_reset:
            info["success_metric"] = float(native.get_success_metric())
            info["success"] = float(native.get_success())
        return rgb64(image, terminal=self._needs_reset), float(reward), terminated, truncated, info

    def close(self) -> None:
        self._env.close()
        self._needs_reset = True


if __name__ == "__main__":
    print(json.dumps(inspect_co8(), indent=2))
