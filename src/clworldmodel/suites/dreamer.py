# SPDX-License-Identifier: Apache-2.0
"""Bindings to the pinned ARROW world model, replay, and imagined actor-critic."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ..precision import autocast_context
from .spec import Experiment


def build_replay(spec: Experiment):
    from replay import FifoReplay, LongTermReplay, MultiTypeReplay
    b = spec.budget
    def buffer(kind, slots):
        return kind(b.length, slots, spec.course.actions, "cpu",
                    store_task_ids=True, observation_dtype="uint8")
    if spec.method == "dream_rehearsal":
        return buffer(LongTermReplay, b.slots)
    if spec.method in ("arrow", "awm"):
        return MultiTypeReplay(buffer(FifoReplay, b.slots // 2),
                               buffer(LongTermReplay, b.slots // 2),
                               sampling_weights=(0.5, 0.5))
    return buffer(FifoReplay, b.slots)


def pixels(frame, device):
    return torch.as_tensor(frame, device=device).permute(2, 0, 1)[None].float().div_(255)


class Dreamer:
    def __init__(self, spec: Experiment):
        from ac import build_actor_critic_opt
        from wm import WorldModel
        self.spec = spec
        b = spec.budget
        self.device = torch.device(spec.device)
        self.wm = WorldModel(3, (32, 32), spec.course.actions, b.model_width,
                             b.depth, b.model_width, 2, compute_dtype=spec.compute_dtype).to(self.device)
        self.optimizer = torch.optim.Adam(self.wm.parameters(), lr=spec.wm_lr)
        self.aco = build_actor_critic_opt(self.wm, lr=spec.ac_lr)
        self.replay = build_replay(spec)
        self.wm_guard = None

    def begin(self, index: int):
        self.index = index

    def policy(self, stochastic: bool):
        """Create a fresh recurrent state. No scenario identifier enters this call."""
        from ac import zh_to_ac_state
        z, h = self.wm.rssm.initial_state(1)
        previous = self.spec.course.dummy_action
        def act(frame, first):
            nonlocal z, h, previous
            a = F.one_hot(torch.tensor([previous], device=self.device), self.wm.a_dim).float()
            mask = torch.tensor([[float(first)]], device=self.device)
            _, z, h = self.wm.rssm(z, a, h, pixels(frame, self.device), mask,
                                  stochastic=stochastic)
            logits = self.aco.ac.actor(zh_to_ac_state(z, h)).float()
            selected = torch.distributions.Categorical(logits=logits).sample() if stochastic else logits.argmax(-1)
            previous = int(selected.item())
            return previous
        return act

    def observe(self, data):
        self.replay.add(*data, task_id=self.index)

    def world_objective(self, batch):
        return self.wm.compute_loss(*batch)[0]

    def learn_world(self):
        b = self.spec.budget
        batch = self.replay.minibatch(b.batch_time, b.batch_size, mb_device=self.device)
        if self.spec.wm_grad_guard:
            if self.wm_guard is None:
                raise RuntimeError("The WM guard requires a run-specific audit log")

            def objective(retry: bool) -> torch.Tensor:
                dtype = "float32" if retry else self.spec.compute_dtype
                with autocast_context(self.device, dtype):
                    return self.world_objective(batch)

            loss = self.wm_guard.backward(self.wm, objective)
            self.optimizer.step()
            return loss
        with autocast_context(self.device, self.spec.compute_dtype):
            loss = self.world_objective(batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 1000., error_if_nonfinite=True)
        self.optimizer.step()
        return loss.detach()

    def ac_args(self):
        return {}

    def learn(self, block: int, counts):
        from ac import train_ac_from_wm, train_bounded_dream_rehearsal
        b = self.spec.budget
        losses = [self.learn_world() for _ in range(b.wm_updates)]
        counts["wm_online_updates"] += len(losses)
        _, _, stats = train_ac_from_wm(
            self.wm, self.replay, b.ac_updates, n_sync=b.imag_batch, dream_steps=b.horizon,
            aco=self.aco, lr=self.spec.ac_lr, **self.ac_args())
        counts["actor_updates"] += b.ac_updates
        counts["critic_updates"] += b.ac_updates
        counts["imagined_transitions"] += b.ac_updates * b.imag_batch * b.horizon
        if self.spec.method == "dream_rehearsal":
            from ..continual.dream_rehearsal import crossed_rehearsal_intervals
            options = self.spec.options
            end = counts["agent_decisions"]
            due = crossed_rehearsal_intervals(end - b.decisions, end, options.pop("interval"))
            updates = options.pop("updates") * due
            if updates:
                for task in range(self.index):
                    result = train_bounded_dream_rehearsal(
                        self.wm, self.replay, self.aco, replay_task_id=task,
                        updates=updates, **options)
                    counts["extra_actor_updates"] += updates
                    counts["rehearsal_trajectories"] += int(result["dreamed_trajectories"])
                    counts["rehearsal_imagined_transitions"] += (
                        int(result["dreamed_trajectories"]) * options["dream_steps"])
        return {"world_loss": float(torch.stack(losses).mean()), "ac_loss": stats["total_loss"]}

    def boundary(self, validate, counts):
        return {}

    def precision_modules(self):
        return {"world": self.wm, "actor": self.aco.ac.actor, "critic": self.aco.ac.critic}

    def modules(self):
        return {"wm": self.wm, "actor_critic": self.aco.ac}

    def state(self):
        return {name: module.state_dict() for name, module in self.modules().items()}
