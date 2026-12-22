# SPDX-License-Identifier: Apache-2.0
"""Discrete adaptation of progressive Prismatic World Models.

The planner operates on categorical action sequences. The latent consistency
objective uses the exact discrete actions executed in the visual environment.
"""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F

from .controls import Prototypes
from .dreamer import pixels
from ..precision import autocast_context
from .spec import Experiment


def mlp(d_in, hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden),
                         nn.Mish(), nn.Linear(hidden, d_out))


def simnorm(x):
    return x.float().unflatten(-1, (-1, 8)).softmax(-1).flatten(-2)


class Dynamics(nn.Module):
    """Four new experts per task. Old routes see only their original prefix."""

    def __init__(self, latent, actions, tasks, per_task):
        super().__init__()
        self.latent, self.actions, self.tasks = latent, actions, tasks
        self.per_task = per_task
        self.experts = nn.ModuleList()
        self.gate = nn.Linear(tasks, tasks * per_task, bias=False)
        self.output = nn.Linear(latent, latent)

    def expand(self):
        self.experts.requires_grad_(False)
        for _ in range(self.per_task):
            self.experts.append(mlp(self.latent + self.actions + self.tasks,
                                    self.latent, self.latent).to(self.gate.weight))

    def forward(self, z, action, route):
        end = (route + 1) * self.per_task
        if end > len(self.experts):
            raise ValueError("Unacquired dynamics route")
        context = z.new_zeros(len(z), self.tasks)
        context[:, route] = 1.
        logits = self.gate(context)[:, :end]
        weights = logits.float().softmax(-1)
        inputs = torch.cat((z, action, context), -1)
        features = torch.stack([self.experts[j](inputs) for j in range(end)], dim=1)
        return simnorm(self.output((weights[..., None] * features).sum(1))), weights


class Heads(nn.Module):
    """Task-specific reward, termination, twin action values and categorical proposal."""

    def __init__(self, latent, actions):
        super().__init__()
        self.reward = mlp(latent + actions, latent, 1)
        self.done = mlp(latent, latent, 1)
        self.q = nn.ModuleList([mlp(latent, latent, actions) for _ in range(2)])
        self.actor = mlp(latent, latent, actions)

    def values(self, z):
        return torch.stack([model(z) for model in self.q]).float()


def elite_distribution(actions, scores, elites, n):
    """Fit [horizon, actions] probabilities to score-weighted elite sequences."""
    values, idx = scores.topk(elites)
    weights = (values - values.max()).softmax(0)
    freq = (F.one_hot(actions[idx], n).float() * weights[:, None, None]).sum(0)
    return .98 * freq + .02 / n


class Progressive:
    def __init__(self, spec: Experiment):
        from vae import Encoder
        self.spec = spec
        self.device = torch.device(spec.device)
        self.options = spec.options
        self.actions = spec.course.actions
        latent = self.options["latent"]
        tasks = len(spec.course.tasks)
        depth = spec.budget.depth
        self.encoder = nn.Sequential(Encoder(3, depth), nn.Linear(depth * 8 * 4 * 4, latent)).to(self.device)
        self.dyn = Dynamics(latent, self.actions, tasks, self.options["experts_per_task"]).to(self.device)
        self.heads = nn.ModuleList()
        self.prototypes = Prototypes(tasks)
        self.planning_steps = 0
        self.replay = None

    def begin(self, index):
        from replay import FifoReplay
        self.index = index
        self.dyn.expand()
        self.heads.requires_grad_(False)
        head = Heads(self.options["latent"], self.actions).to(self.device)
        self.heads.append(head)
        self.target = copy.deepcopy(head.q).eval().requires_grad_(False)
        self.params = [p for module in (self.encoder, self.dyn, head.q, head.reward, head.done)
                       for p in module.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=self.spec.wm_lr)
        self.actor_opt = torch.optim.Adam(head.actor.parameters(), lr=self.spec.ac_lr)
        b = self.spec.budget
        self.replay = None
        self.replay = FifoReplay(b.length, b.slots, self.actions, "cpu",
                                 store_task_ids=True, observation_dtype="uint8")

    def observe(self, data):
        self.replay.add(*data, task_id=self.index)
        for frame in data[1][:, 0].permute(0, 2, 3, 1).numpy():
            self.prototypes.add(self.index, frame)

    def encode(self, frames):
        return simnorm(self.encoder(frames))

    def _plan(self, z, route, rng, explore):
        opts = self.options
        head = self.heads[route]
        h, n = opts["horizon"], opts["population"]
        probs = head.actor(z).float().softmax(-1).expand(h, -1)
        for _ in range(opts["iterations"]):
            states = z.expand(n, -1)
            scores = z.new_zeros(n)
            discount = z.new_ones(n)
            draws = []
            for t in range(h):
                # Keep a latent-state policy proposal alongside the elite proposal.
                prior = head.actor(states).float().softmax(-1)
                dist = .75 * probs[t] + .25 * prior
                actions = torch.multinomial(dist, 1, generator=rng).squeeze(-1)
                draws.append(actions)
                a = F.one_hot(actions, self.actions).float()
                scores += discount * head.reward(torch.cat((states, a), -1)).flatten()
                states, _ = self.dyn(states, a, route)
                discount *= opts["gamma"] * (1 - head.done(states).float().sigmoid().flatten())
            values = head.values(states).amin(0)
            scores += discount * (head.actor(states).float().softmax(-1) * values).sum(-1)
            probs = elite_distribution(torch.stack(draws, dim=1), scores, opts["elites"], self.actions)
        if explore:
            return int(torch.multinomial(probs[0], 1, generator=rng).item())
        return int(probs[0].argmax().item())

    def policy(self, stochastic):
        infer = self.prototypes.classifier()
        rng = torch.Generator(device=self.device)
        rng.manual_seed(self.spec.seed if not stochastic else int(torch.randint(2**31, ()).item()))

        def act(frame, first):
            act.route = infer(frame, first)
            if stochastic:
                self.planning_steps += self.options["iterations"] * self.options["population"] * self.options["horizon"]
            return self._plan(self.encode(pixels(frame, self.device)), act.route, rng, stochastic)
        return act

    def _world_step(self):
        b, opts = self.spec.budget, self.options
        head = self.heads[self.index]
        horizon = opts["horizon"]
        a, x, rewards, cont, starts = self.replay.minibatch(
            horizon + 1, b.batch_size, mb_device=self.device)
        with autocast_context(self.device, self.spec.compute_dtype):
            z = self.encode(x[0])
            with torch.no_grad():
                target = self.encode(x[1:].flatten(0, 1)).reshape(horizon, b.batch_size, -1)
                q = torch.stack([net(target) for net in self.target]).amin(0)
                v = (q * head.actor(target).float().softmax(-1)).sum(-1, keepdim=True)
                td = rewards[1:] + opts["gamma"] * cont[1:] * v
            total = z.new_zeros(())
            mass = z.new_zeros(())
            for t in range(horizon):
                action = a[t + 1]
                z_next, _ = self.dyn(z, action, self.index)
                r = head.reward(torch.cat((z, action), -1))
                values = (head.values(z) * action).sum(-1, keepdim=True)
                error = (values - td[t]).square().mean(0)
                error += (r - rewards[t + 1]).square()
                error += opts["consistency"] * (z_next - target[t]).square().mean(-1, keepdim=True)
                error += F.binary_cross_entropy_with_logits(head.done(z_next).float(), 1. - cont[t + 1], reduction="none")
                # Do not fit a dynamics transition from a terminal into a reset episode.
                valid = (1. - starts[t + 1]) * opts["rho"] ** t
                total = total + (valid * error).sum()
                mass = mass + valid.sum()
                z = torch.where(starts[t + 1].bool(), target[t], z_next)
            if not mass:
                raise RuntimeError("No within-episode dynamics samples in PWM batch")
            loss = total / mass
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, 20., error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            for target_p, p in zip(self.target.parameters(), head.q.parameters()):
                target_p.lerp_(p, opts["tau"])
        return loss.detach()

    def _actor_step(self):
        head = self.heads[self.index]
        with autocast_context(self.device, self.spec.compute_dtype):
            with torch.no_grad():
                _, images, _, _, _ = self.replay.minibatch(1, self.spec.budget.imag_batch, mb_device=self.device)
                z = self.encode(images[0])
                q = head.values(z).amin(0)
            logp = head.actor(z).float().log_softmax(-1)
            loss = (logp.exp() * (self.options["entropy"] * logp - q)).sum(-1).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.actor.parameters(), 20., error_if_nonfinite=True)
        self.actor_opt.step()
        return loss.detach()

    def learn(self, block, counts):
        b = self.spec.budget
        world = [self._world_step() for _ in range(b.wm_updates)]
        actor = [self._actor_step() for _ in range(b.ac_updates)]
        counts["wm_online_updates"] += len(world)
        counts["critic_updates"] += len(world)
        counts["actor_updates"] += len(actor)
        counts["planning_transitions"] += self.planning_steps
        self.planning_steps = 0
        return {"world_loss": float(torch.stack(world).mean()), "ac_loss": float(torch.stack(actor).mean())}

    def boundary(self, validate, counts):
        return {"acquired_experts": len(self.dyn.experts),
                "frozen_experts": self.index * self.options["experts_per_task"]}

    def precision_modules(self):
        return {"world": self.encoder, "actor": self.heads[self.index].actor, "critic": self.heads[self.index].q}

    def modules(self):
        return {"encoder": self.encoder, "dynamics": self.dyn, "heads": self.heads}

    def state(self):
        return {**{k: v.state_dict() for k, v in self.modules().items()},
                "prototype_sum": torch.from_numpy(self.prototypes.total),
                "prototype_n": torch.from_numpy(self.prototypes.count)}
