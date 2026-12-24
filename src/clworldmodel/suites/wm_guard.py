# SPDX-License-Identifier: Apache-2.0
"""Strict L2 clipping with an audited recovery path for MUSA ER/EWC pilots."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from torch import nn

MAX_NORM = 1000.
RETRY_SCALE = 2. ** -32


def _rng(device: torch.device) -> tuple:
    # ER selects a history buffer and samples its minibatch through NumPy.
    return (np.random.get_state(), torch.get_rng_state(),
            torch.musa.get_rng_state(0) if device.type == "musa" else None)


def _restore(state: tuple) -> None:
    np.random.set_state(state[0])
    torch.set_rng_state(state[1])
    if state[2] is not None:
        torch.musa.set_rng_state(state[2], 0)


@torch.no_grad()
def _wide_clip(model: nn.Module, scale: float) -> tuple[float, list[str]]:
    """Slow path only. Undo the backward scale and clip globally before casting."""
    values = [(name, p.grad, p.grad.detach().cpu().double())
              for name, p in model.named_parameters() if p.grad is not None]
    if not values:
        raise RuntimeError("No world-model gradients")
    norms = [float(torch.linalg.vector_norm(g)) / scale for _, _, g in values]
    bad = [v[0] for v, n in zip(values, norms) if not math.isfinite(n)]
    if bad:
        return math.inf, bad
    norm = math.hypot(*norms)
    factor = min(1., MAX_NORM / (norm + 1.e-6)) / scale
    for _, dest, g in values:
        dest.copy_(g.mul_(factor).to(dtype=dest.dtype))
    # Check the actual device tensors before permitting an optimizer update.
    checked = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM,
                                             error_if_nonfinite=True)
    if float(checked) > MAX_NORM * 1.0001:
        raise FloatingPointError("Clipped world-model gradient exceeds limit")
    return norm, []


class WorldGradientGuard:
    """One batch, one accepted gradient. Emit evidence only for exceptions."""

    def __init__(self, device: torch.device, emit: Callable[[dict], None]):
        self.device = device
        self.emit = emit
        self.updates = self.wide_norms = self.retries = 0

    def stats(self) -> dict[str, int]:
        return dict(accepted=self.updates, wide_norms=self.wide_norms, retries=self.retries)

    def backward(self, model: nn.Module, objective: Callable[[bool], torch.Tensor]) -> torch.Tensor:
        before = _rng(self.device)
        model.zero_grad(set_to_none=True)
        loss = objective(False)
        loss.backward()
        finite = math.isfinite(float(loss.detach()))
        if finite:
            try:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM,
                                               error_if_nonfinite=True)
            except RuntimeError as exc:
                if "non-finite" not in str(exc) or "total norm" not in str(exc):
                    raise
            else:
                self.updates += 1
                return loss.detach()
        norm, bad = _wide_clip(model, 1.) if finite else (math.inf, [])
        if math.isfinite(norm):
            self.wide_norms += 1
            self.updates += 1
            self.emit(dict(kind="wide_norm", update=self.updates, norm=norm))
            return loss.detach()

        # A real invalid loss/gradient must not enter Adam. Discard that backward
        # and replay the same objective exactly once with autocast disabled.
        after = _rng(self.device)
        model.zero_grad(set_to_none=True)
        self.retries += 1
        self.emit(dict(kind="retry_fp32", update=self.updates + 1,
                       loss_finite=finite, bad_parameters=bad))
        try:
            _restore(before)
            retry_loss = objective(True)
            (retry_loss * RETRY_SCALE).backward()
            valid = math.isfinite(float(retry_loss.detach()))
            norm, bad = _wide_clip(model, RETRY_SCALE) if valid else (math.inf, [])
        finally:
            _restore(after)
        if not math.isfinite(norm):
            model.zero_grad(set_to_none=True)
            self.emit(dict(kind="failed_retry", update=self.updates + 1,
                           loss_finite=valid, bad_parameters=bad))
            raise FloatingPointError(f"Invalid FP32 world-model retry, parameters {bad}")
        self.updates += 1
        self.emit(dict(kind="accepted_retry", update=self.updates, norm=norm))
        return retry_loss.detach()
