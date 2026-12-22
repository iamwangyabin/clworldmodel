# SPDX-License-Identifier: Apache-2.0
"""Task-private Dreamer controls with a two-frame, training-only prototype classifier."""
from __future__ import annotations

import copy
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from ..precision import autocast_context
from .dreamer import Dreamer, pixels


class Prototypes:
    """One 8×8 RGB centroid per seen task. Never fit on evaluation frames."""

    def __init__(self, tasks):
        self.total = np.zeros((tasks, 192), dtype=np.float64)
        self.count = np.zeros(tasks, dtype=np.int64)

    @staticmethod
    def feature(image):
        return image.reshape(8, 8, 8, 8, 3).mean(axis=(1, 3)).reshape(-1)

    def add(self, index, image):
        self.total[index] += self.feature(image)
        self.count[index] += 1

    def classifier(self):
        seen, route, accumulated = 0, 0, None

        def infer(image, first):
            nonlocal seen, route, accumulated
            if first:
                seen = 0
            if seen < 2:
                feature = self.feature(image)
                accumulated = feature if not seen else accumulated + feature
                seen += 1
                ids = np.flatnonzero(self.count)
                if len(ids):
                    means = self.total[ids] / self.count[ids, None]
                    route = int(ids[np.square(means - accumulated / seen).sum(1).argmin()])
            return route
        return infer


class Owner(nn.Module):
    """PackNet weight ownership. -1 denotes free weights, eligible for new training."""

    def __init__(self, param):
        super().__init__()
        self.register_buffer("owner", torch.full_like(param, -1, dtype=torch.int8))
        self.route = None
        self.recovery = False

    def forward(self, weight):
        if self.route is not None:
            return weight * ((self.owner >= 0) & (self.owner <= self.route))
        if self.recovery:
            return weight * (self.owner >= 0)
        return weight

    @torch.no_grad()
    def allocate(self, weight, task, prune_fraction):
        flat = self.owner.flatten()
        free = (flat == -1).nonzero().flatten()
        if free.numel() == 0:
            return
        keep = len(free) - int(len(free) * prune_fraction)
        chosen = weight.flatten()[free].abs().topk(keep).indices
        flat[free[chosen]] = task
        weight.masked_fill_(self.owner == -1, 0.)


def backbone(model):
    for name, param in model.named_parameters():
        if name.startswith(("rssm.", "decoder.", "zh_transform.")):
            yield name, param


class PrivateHeads(Dreamer):
    """Shared visual dynamics, frozen old reward/continuation and policy/value heads."""

    def __init__(self, spec):
        super().__init__(spec)
        self.prototypes = Prototypes(len(spec.course.tasks))
        self.heads = []
        self.actors = []
        self.history = []
        self.fishers = []
        self.masks = []
        self.recovering = False
        if spec.method == "packnet":
            for name, param in list(backbone(self.wm)):
                if param.ndim < 2:
                    continue
                path, key = name.rsplit(".", 1)
                module = self.wm.get_submodule(path)
                mask = Owner(param)
                parametrize.register_parametrization(module, key, mask)
                self.masks.append((mask, param))
                param.register_hook(lambda g, m=mask: g * (
                    m.owner == (self.index if self.recovering else -1)))

    def begin(self, index):
        from ac import build_actor_critic_opt
        from replay import FifoReplay
        super().begin(index)
        if index:
            for module in (*self.heads[-1], self.actors[-1]):
                module.requires_grad_(False)
            self.wm.reward_fc, self.wm.continue_fc = [
                copy.deepcopy(head).requires_grad_(True) for head in self.heads[-1]]
            for head in (self.wm.reward_fc, self.wm.continue_fc):
                for layer in head.modules():
                    if isinstance(layer, (nn.Linear, nn.LayerNorm)):
                        layer.reset_parameters()
            self.aco = build_actor_critic_opt(self.wm, lr=self.spec.ac_lr)
            b = self.spec.budget
            slots = b.slots - sum(old.n_valid for old in self.history)
            del self.replay
            self.replay = FifoReplay(b.length, slots, self.wm.a_dim, "cpu",
                                     store_task_ids=True, observation_dtype="uint8")
        self.actors.append(self.aco.ac)
        self.heads.append((self.wm.reward_fc, self.wm.continue_fc))
        # Reset Adam momentum when ownership changes so masked weights cannot drift.
        self.optimizer = torch.optim.Adam(self.wm.parameters(), lr=self.spec.wm_lr)

    def observe(self, data):
        super().observe(data)
        for frame in data[1][:, 0].permute(0, 2, 3, 1).numpy():
            self.prototypes.add(self.index, frame)

    @contextmanager
    def task_heads(self, index):
        current = self.wm.reward_fc, self.wm.continue_fc
        try:
            self.wm.reward_fc, self.wm.continue_fc = self.heads[index]
            yield
        finally:
            self.wm.reward_fc, self.wm.continue_fc = current

    def world_objective(self, batch):
        loss = super().world_objective
        if self.history:
            old = int(np.random.randint(len(self.history)))
            t, n = batch[0].shape[:2]
            k = max(1, int(n * self.spec.options["history_fraction"]))
            current = loss(tuple(x[:, :n-k] for x in batch))
            with self.task_heads(old):
                memory = loss(self.history[old].minibatch(t, k, mb_device=self.device))
            return ((n - k) * current + k * memory) / n
        total = loss(batch)
        if self.fishers:
            for name, p in backbone(self.wm):
                for snapshot in self.fishers:
                    ref, fisher = snapshot[name]
                    total = total + .5 * self.spec.options["strength"] * (
                        fisher * (p - ref).square()).sum()
        return total

    def policy(self, stochastic):
        from ac import zh_to_ac_state
        classify = self.prototypes.classifier()
        z, h = self.wm.rssm.initial_state(1)
        previous = self.spec.course.dummy_action

        def act(frame, first):
            nonlocal z, h, previous
            route = classify(frame, first)
            reset = first or route != getattr(act, "route", route)
            act.route = route
            a = torch.nn.functional.one_hot(
                torch.tensor([self.spec.course.dummy_action if reset else previous],
                             device=self.device), self.wm.a_dim).float()
            for m, _ in self.masks:
                m.route = None if stochastic and route == self.index else route
            try:
                _, z, h = self.wm.rssm(z, a, h, pixels(frame, self.device),
                                      z.new_tensor([[float(reset)]]), stochastic=stochastic)
                logits = self.actors[route].actor(zh_to_ac_state(z, h)).float()
                selected = torch.distributions.Categorical(logits=logits).sample() if stochastic else logits.argmax(-1)
                previous = int(selected.item())
                return previous
            finally:
                for m, _ in self.masks:
                    m.route = None
        return act

    def boundary(self, validate, counts):
        b = self.spec.budget
        options = self.spec.options
        if self.spec.method == "er":
            if self.index + 1 < len(self.spec.course.tasks):
                from replay import FifoReplay
                quota = min(self.replay.n_valid, options["slots_per_old_task"])
                sample = FifoReplay(b.length, quota, self.wm.a_dim, "cpu",
                                    store_task_ids=True, observation_dtype="uint8")
                idx = torch.randperm(self.replay.n_valid)[:quota]
                r = self.replay
                sample.add(*(x[:, idx] for x in (r.acts, r.obss, r.rews, r.conts, r.resets)),
                           task_id=self.index)
                self.history.append(sample)
            return {"historical_slots": sum(r.n_valid for r in self.history)}
        if self.spec.method == "ewc":
            params = dict(backbone(self.wm))
            snapshot = {k: (p.detach().clone(), torch.zeros_like(p)) for k, p in params.items()}
            n = options["fisher_batches"]
            for _ in range(n):
                data = self.replay.minibatch(b.batch_time, b.batch_size, mb_device=self.device)
                with autocast_context(self.device, self.spec.compute_dtype):
                    loss = self.wm.compute_loss(*data)[0]
                gradients = torch.autograd.grad(loss, tuple(params.values()))
                for key, grad in zip(params, gradients):
                    snapshot[key][1].addcmul_(grad, grad, value=1. / n)
            self.fishers.append(snapshot)
            counts["fisher_batches"] += n
            return {"fisher_snapshot_bytes": 2 * len(self.fishers) * sum(
                p.numel() * p.element_size() for p in params.values())}
        self.recovering = True
        for m, p in self.masks:
            m.allocate(p, self.index, options["prune_fraction"])
            m.recovery = True
        self.optimizer.state.clear()
        for _ in range(options["recovery_updates"]):
            self.learn_world()
            counts["packnet_recovery_updates"] += 1
        self.recovering = False
        for m, _ in self.masks:
            m.recovery = False
        return {"mask_bytes": sum(m.owner.numel() for m, _ in self.masks),
                "new_weights": sum(int((m.owner == self.index).sum()) for m, _ in self.masks)}

    def modules(self):
        result = {"wm": self.wm}
        for i, (actor, heads) in enumerate(zip(self.actors, self.heads)):
            result[f"ac_{i}"] = actor
            if i != self.index:
                result[f"reward_{i}"], result[f"continue_{i}"] = heads
        return result

    def state(self):
        return {**super().state(), "prototype_sum": torch.from_numpy(self.prototypes.total),
                "prototype_n": torch.from_numpy(self.prototypes.count)}
