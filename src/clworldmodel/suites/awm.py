# SPDX-License-Identifier: Apache-2.0
"""CO8, Atari and CoinRun bindings for the single maintained AWM-AutoRoute v4."""
from __future__ import annotations

import copy
import random
from contextlib import nullcontext
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import train
from ac import build_actor_critic_opt, zh_to_ac_state
from generate_trajectory import _routed_policy_step
from wm import WorldModel

from ..continual import ActorCriticBank
from ..routing import RoutedActorBank, TwoFrameReconstructionRouter
from .dreamer import Dreamer, build_replay, pixels
from ..precision import autocast_context
from .spec import Experiment


class TaskReplay:
    """Specify the device for the upstream task sampler, including CPU smoke."""

    def __init__(self, buffer, device):
        self.buffer = buffer
        self.device = device

    def minibatch_for_task(self, *args, **kwargs):
        return self.buffer.minibatch_for_task(*args, mb_device=self.device, **kwargs)


class AutoRoute(Dreamer):
    def __init__(self, spec: Experiment):
        self.spec = spec
        self.cfg = SimpleNamespace(**spec.options)
        b = spec.budget
        self.device = torch.device(spec.device)
        self.wm = WorldModel(
            3, (32, 32), spec.course.actions, b.model_width, b.depth, b.model_width, 2,
            num_task_experts=len(spec.course.tasks), task_shared_prediction_heads=True,
            evolving_shared_core=True, task_projected_image_encoder=True,
            task_symmetric_image_projectors=True, task_projector_bottleneck_features=64,
            task_mechanism_bank=True, task_mechanism_reuse=True,
            task_mechanism_recurrent_width=b.model_width,
            task_mechanism_representation_width=b.model_width,
            task_mechanism_transition_width=b.model_width // 2,
            task_mechanism_residual_scale=.1, task_mechanism_num_atoms=4,
            task_mechanism_parameterization="adaptive_dense_width",
            task_symmetric_mechanisms=True, compute_dtype=spec.compute_dtype).to(self.device)
        self.bank = ActorCriticBank()
        self.replay = build_replay(spec)
        self.sampler = TaskReplay(self.replay, self.device)
        groups = train._evolving_shared_optimizer_parameter_groups(
            self.wm, core_lr=self.cfg.first_task_shared_core_lr,
            prediction_head_lr=self.cfg.task_private_lr)
        self.optimizer = torch.optim.Adam(groups)
        self.teacher = None

    def begin(self, index):
        super().begin(index)
        if index:
            self.teacher = copy.deepcopy(self.wm).eval().requires_grad_(False)
            self.wm.initialize_task_expert(index, index - 1)
        self.wm.activate_task_expert(index)
        train._set_evolving_shared_optimizer_learning_rates(
            self.optimizer, core_lr=self.spec.wm_lr if index else self.cfg.first_task_shared_core_lr,
            prediction_head_lr=self.cfg.task_private_lr)
        self.private = torch.optim.Adam(self.wm.private_parameters(index), lr=self.cfg.task_private_lr)
        params = list(self.wm.route_parameters(index))
        self.route = torch.optim.Adam(params, lr=self.cfg.task_route_lr) if params else None
        self.aco = self.bank.ensure(index, lambda _: build_actor_critic_opt(self.wm, lr=self.spec.ac_lr))
        self.bank.activate(index)

    def learn_world(self):
        metrics, _, norm = train._evolving_world_model_update(
            config=self.cfg, wm=self.wm, boundary_teacher=self.teacher,
            actor_critic_bank=self.bank, replay_buffer=self.sampler,
            current_task_id=self.index, memory_task_id=random.randrange(self.index) if self.index else None,
            sequence_length=self.spec.budget.batch_time, shared_optimizer=self.optimizer,
            private_optimizer=self.private, route_optimizer=self.route, materialize_diagnostics=False)
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite AWM model update")
        return metrics["Loss/evolving_current_total"]

    def ac_args(self):
        return {"task_id": self.index}

    def policy(self, stochastic):
        ids = self.bank.task_ids()
        actor = RoutedActorBank({i: self.bank.get(i).ac.actor for i in ids})
        router = TwoFrameReconstructionRouter(ids)
        z, h = self.wm.rssm.initial_state(1)
        previous = F.one_hot(torch.tensor([self.spec.course.dummy_action], device=self.device),
                             self.wm.a_dim).float()

        def act(frame, first):
            nonlocal z, h, previous
            mask = z.new_tensor([[float(first)]])
            z, h, action = _routed_policy_step(
                self.wm, actor, router, pixels(frame, self.device), z, h, previous,
                mask, route_reset=mask, stochastic=stochastic)
            previous = F.one_hot(action, self.wm.a_dim).float()
            act.route = int(router.routes.item())
            return int(action.item())
        return act

    def _selection_policy(self, index):
        # Used exclusively for return gates on the independent selection cohort.
        z, h = self.wm.rssm.initial_state(1)
        previous = self.spec.course.dummy_action
        def act(frame, first):
            nonlocal z, h, previous
            a = F.one_hot(torch.tensor([previous], device=self.device), self.wm.a_dim).float()
            _, z, h = self.wm.rssm(z, a, h, pixels(frame, self.device),
                                  z.new_tensor([[float(first)]]), task_id=index, stochastic=False)
            previous = int(self.bank.get(index).ac.actor(zh_to_ac_state(z, h)).argmax(-1).item())
            return previous
        return act

    def _sample(self, task):
        b = self.spec.budget
        return self.sampler.minibatch_for_task(task, b.batch_time, b.batch_size, source="ltdm")

    def _passes(self, before, after):
        return train._adaptive_compression_candidate_passes(
            teacher_return=before, candidate_return=after, maximum_relative_drop=self.cfg.max_drop)

    def _consolidate(self, score, counts):
        seen = self.bank.task_ids()
        before = [score(i, "selection") for i in seen]
        backup = self.wm.shared_core_state_dict()
        state = copy.deepcopy(self.optimizer.state_dict())
        self.wm.activate_shared_only()
        train._set_optimizer_learning_rate(self.optimizer, self.cfg.consolidation_lr)
        params = train._flatten_parameter_groups(self.wm.shared_parameter_groups())
        for j in range(self.cfg.consolidation_steps):
            i = j % len(seen)
            self.optimizer.zero_grad(set_to_none=True)
            with autocast_context(self.device, self.spec.compute_dtype):
                loss, _ = self.wm.compute_loss(*self._sample(i), task_id=i)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1000, error_if_nonfinite=True)
            self.optimizer.step()
            counts["awm_consolidation_updates"] += 1
        after = [score(i, "selection") for i in seen]
        rollback = any(not self._passes(a, b) for a, b in zip(before, after))
        if rollback:
            self.wm.load_shared_core_state_dict(backup)
            self.optimizer.load_state_dict(state)
        return dict(before=before, after=after, rollback=rollback)

    def _compress(self, score, counts):
        task = self.index
        teacher = copy.deepcopy(self.wm).eval().requires_grad_(False)
        actor = copy.deepcopy(self.aco.ac.actor).eval().requires_grad_(False)
        baseline = score(task, "compress")
        best = train._adaptive_qfp_modules(teacher, task)
        selected = 1.
        trials = []
        for fraction in self.cfg.fractions:
            # Each width sees identical replay draws without changing online RNGs.
            # The upstream context saves Python, NumPy, CPU and CUDA only.
            extra_rng = (torch.random.fork_rng(devices=[0], device_type="musa")
                         if self.spec.device == "musa" else nullcontext())
            with train._preserve_training_rng_state(), extra_rng:
                _, modules = train._structured_adaptive_qfp_candidate(
                    wm=self.wm, dense_teacher=teacher, task_id=task, fraction=fraction)
                self.wm.requires_grad_(False)
                params = [p for m in modules.values() for p in m.parameters()]
                for param in params:
                    param.requires_grad_(True)
                opt = torch.optim.Adam(params, lr=self.cfg.compression_lr)
                for _ in range(self.cfg.recovery_steps):
                    opt.zero_grad(set_to_none=True)
                    loss, _ = train._evolving_memory_loss(
                        config=self.cfg, wm=self.wm, teacher=teacher,
                        frozen_actor=actor, batch=self._sample(task), task_id=task,
                        mechanism_output_scale=self.cfg.qfp_distill_scale)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1000, error_if_nonfinite=True)
                    opt.step()
                    counts["awm_compression_updates"] += 1
                candidate = score(task, "compress")
                passed = self._passes(baseline, candidate)
                trials.append(dict(fraction=fraction, raw_mean=candidate, passed=passed))
                if passed and fraction < selected:
                    selected, best = fraction, copy.deepcopy(modules)
        train._install_adaptive_qfp_modules(self.wm, task, best)
        self.wm.activate_task_expert(task)
        return dict(dense=baseline, candidates=trials, selected=selected)

    def boundary(self, validate, counts):
        self.teacher = None
        def score(i, split):
            return validate(i, split, lambda: self._selection_policy(i))
        consolidated = self._consolidate(score, counts)
        compressed = self._compress(score, counts)
        return {"consolidation": consolidated, "compression": compressed}

    def modules(self):
        return {"wm": self.wm, **{f"ac_{i}": self.bank.get(i).ac for i in self.bank.task_ids()}}

    def state(self):
        return {**super().state(), "layout": self.wm.rssm.adaptive_compression_layout()}
