# SPDX-License-Identifier: Apache-2.0
"""Immutable experiment presets. No game or accelerator is imported by a dry run."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Course:
    tasks: tuple[str, ...]
    actions: int
    repeat: int
    reward_scale: tuple[float, ...]
    episode_image_available: bool = True
    dummy_action: int = 0


COURSES = {
    "atari": Course(tuple(f"ALE/{game}-v5" for game in (
        "MsPacman", "Boxing", "CrazyClimber", "Frostbite", "Seaquest", "Enduro")),
        18, 4, (.05, 1., .001, .2, .5, .5)),
    "coinrun": Course(("CoinRun", "CoinRun+NB", "CoinRun+NB+RT", "CoinRun+NB+RT+GA",
                       "CoinRun+NB+RT+GA+MA", "CoinRun+NB+RT+GA+MA+CA"),
                      15, 1, (1.,) * 6, False, 4),
    "coom": Course(("pitfall", "arms_dealer", "hide_and_seek", "floor_is_lava",
                    "chainsaw", "raise_the_roof", "run_and_gun", "health_gathering"),
                   12, 4, (1.,) * 8),
}
METHODS = ("dv3", "arrow", "er", "ewc", "packnet", "dream_rehearsal", "awm", "pwm")
PROFILES = ("smoke", "verify", "pilot")
DEVICES = ("cpu", "cuda", "musa")
SPLITS = ("train", "eval", "selection", "action", "compress")


@dataclass(frozen=True)
class Budget:
    blocks: int
    decisions: int
    length: int
    slots: int
    wm_updates: int
    ac_updates: int
    batch_time: int
    batch_size: int
    imag_batch: int
    horizon: int
    eval_episodes: int
    eval_cap: int | None
    model_width: int
    depth: int


@dataclass(frozen=True)
class Experiment:
    suite: str
    method: str
    profile: str
    seed: int
    device: str = "cuda"
    wm_lr: float = 1.e-4
    ac_lr: float = 1.e-4
    compute_dtype: str = "float32"
    wm_grad_guard: bool = False

    def __post_init__(self):
        if self.suite not in COURSES or self.method not in METHODS:
            raise ValueError("Unsupported suite or method")
        if self.profile not in PROFILES or self.device not in DEVICES:
            raise ValueError("Invalid profile or device")
        if self.compute_dtype not in ("float32", "bfloat16"):
            raise ValueError("Invalid compute dtype")
        if self.compute_dtype == "bfloat16" and self.device == "cpu":
            raise ValueError("PaperSuite BF16 requires a CUDA or MUSA accelerator")
        if type(self.wm_grad_guard) is not bool or (self.wm_grad_guard and (
                self.method not in ("er", "ewc") or self.device != "musa"
                or self.compute_dtype != "bfloat16")):
            raise ValueError("wm_grad_guard is only defined for MUSA BF16 ER/EWC")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Require a uint32 seed")
        if self.wm_lr != 1.e-4 or self.ac_lr != 1.e-4:
            raise ValueError("Learning rates are fixed in this protocol")

    @property
    def course(self) -> Course:
        return COURSES[self.suite]

    @property
    def budget(self) -> Budget:
        if self.profile != "pilot":
            # Two collection/update cycles per task exercise the learned policy.
            return Budget(2, 8, 8, 32, 1, 1, 4, 4, 4, 3, 1,
                          8 if self.profile == "smoke" else None, 128, 32)
        if self.suite == "coom":
            return Budget(25, 8000, 64, 8192, 488, 391, 32, 16, 128, 16, 16, None, 512, 32)
        return Budget(90, 16384, 512, 1024, 1000, 800, 32, 16, 128, 16, 16, None, 512, 32)

    def seed_for(self, split: str, task: int, episode: int = 0) -> int:
        if split not in SPLITS or not 0 <= task < len(self.course.tasks) or episode < 0:
            raise ValueError("Invalid seed coordinates")
        raw = f"{self.seed}/{split}/{task}/{episode}".encode("ascii")
        return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") % 2**31

    @property
    def options(self) -> dict:
        pilot = self.profile == "pilot"
        if self.method == "awm":
            return dict(router_version=4, uses_shared_prediction_heads=True, compute_dtype=self.compute_dtype,
                        mb_n_size=self.budget.batch_size, memory_batch_n=self.budget.batch_size // 4,
                        current_batch_n=self.budget.batch_size * 3 // 4, first_task_shared_core_lr=.0002,
                        task_private_lr=.0002, task_route_lr=.001, memory_loss_scale=1.,
                        interface_q_scale=.1, interface_h_scale=.05, interface_actor_scale=.05,
                        task_atom_output_regularization=.0001, shared_prediction_distill_scale=.1,
                        component_gradient_projection=True, consolidation_steps=1000 if pilot else 1,
                        consolidation_lr=2.e-5, max_drop=.05, fractions=(.75, .5, .25, .125),
                        recovery_steps=250 if pilot else 1, compression_lr=.0002, qfp_distill_scale=1.)
        if self.method == "pwm":
            return dict(experts_per_task=4, latent=256 if pilot else 64, gamma=.99, tau=.01,
                        population=256 if pilot else 16, elites=32 if pilot else 4,
                        iterations=4 if pilot else 2, horizon=5 if pilot else 3,
                        entropy=.01, consistency=2., rho=.9)
        if self.method == "dream_rehearsal":
            return dict(interval=2000 if pilot else 16, updates=50 if pilot else 1,
                        n_sync=16 if pilot else 2, context_steps=64 if pilot else 4,
                        dream_steps=15 if pilot else 3, discount=.997, top_fraction=.25,
                        realized_threshold=.3, realized_bonus=10.,
                        bootstrap_last_imagined_feature=True)
        if self.method == "er":
            return dict(slots_per_old_task=max(1, int(.025 * self.budget.slots)),
                        history_fraction=.25)
        if self.method == "ewc":
            return dict(fisher_batches=50 if pilot else 1, strength=5000.)
        if self.method == "packnet":
            return dict(prune_fraction=.75, recovery_updates=max(
                1, round(self.budget.blocks * self.budget.wm_updates * .1)))
        return {}

    def resolved(self) -> dict:
        b = self.budget
        count = len(self.course.tasks)
        pixels = 64 * 64 * 3
        transition_bytes = pixels + 4 * (self.course.actions + 3)
        fields = asdict(self)
        protocol = "PaperSuite-v3"
        if self.compute_dtype == "float32":
            # Preserve strict snapshot equality for the original protocol.
            fields.pop("compute_dtype")
        else:
            protocol += "-bf16"
            fields["precision"] = dict(autocast="bfloat16", parameters="float32",
                                       optimizer="float32", gradient_scaling=False)
        if self.wm_grad_guard:
            protocol += "-wmguard1"
            fields["precision"]["wm_gradient_recovery"] = dict(
                max_norm=1000., overflow_norm="cpu_float64", retry_limit=1,
                retry_compute="float32", retry_backward_scale=2. ** -32,
                restore_rng=True, same_batch=True)
        else:
            fields.pop("wm_grad_guard")
        return {
            **fields, "protocol": f"{protocol}-{self.suite}-{self.profile}",
            "classification": "pilot" if self.profile == "pilot" else "smoke",
            "options": self.options, "course": asdict(self.course), "budget_per_block": asdict(b),
            "decision_budget": b.decisions * b.blocks * count,
            "wm_online_budget": b.wm_updates * b.blocks * count,
            "actor_budget": b.ac_updates * b.blocks * count,
            "critic_budget": (b.wm_updates if self.method == "pwm" else b.ac_updates) * b.blocks * count,
            "replay": {"transition_capacity": b.slots * b.length,
                       "observation": "uint8 RGB CHW on CPU, uncompressed",
                       "observation_bytes": pixels * b.slots * b.length,
                       "tensor_bytes_with_task_ids": b.slots * (b.length * transition_bytes + 8),
                       "selection": {"awm": "task-filtered mixed + protected LTDM",
                                     "arrow": "50% FIFO, 50% LTDM per batch",
                                     "dream_rehearsal": "bounded LTDM",
                                     "er": "FIFO plus fixed old-task quotas",
                                     "dv3": "FIFO"}.get(self.method, "per-stage FIFO")},
            "seed_streams": {s: [[self.seed_for(s, i, j) for j in
                                   range(b.eval_episodes if s in ("eval", "selection", "compress") else 1)]
                                  for i in range(count)] for s in SPLITS},
            "agent_receives_task_id_at_inference": False,
            "evaluation": "deterministic, every seen task after each boundary",
        }
