# SPDX-License-Identifier: Apache-2.0
"""PaperSuite HIP kernels for DTK 24.04.1."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .spec import Experiment


def is_hip_bf16(spec: Experiment) -> bool:
    return (spec.device == "cuda" and bool(getattr(torch.version, "hip", None))
            and spec.compute_dtype == "bfloat16")


def needs_unfused_gru(spec: Experiment) -> bool:
    return is_hip_bf16(spec) and spec.method != "pwm"


def _contiguous_input(layer: nn.Module, args: tuple) -> tuple:
    return (args[0].contiguous(), *args[1:])


def use_contiguous_convolutions(module: nn.Module) -> None:
    """DTK MIOpen needs NCHW storage for these convolutions. Keep replay intact."""
    for layer in module.modules():
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
            layer.register_forward_pre_hook(_contiguous_input)


class UnfusedGRUCell(nn.Module):
    """PyTorch GRUCell equations for RSSM [batch, features] and [batch, hidden]."""

    def __init__(self, original: nn.GRUCell) -> None:
        super().__init__()
        if not isinstance(original, nn.GRUCell) or not original.bias:
            raise ValueError("Expected a biased RSSM GRUCell")
        # Preserve parameter identities, checkpoint keys and the initialization RNG.
        self.weight_ih = original.weight_ih
        self.weight_hh = original.weight_hh
        self.bias_ih = original.bias_ih
        self.bias_hh = original.bias_hh

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        inputs = F.linear(x, self.weight_ih)
        hidden = F.linear(h, self.weight_hh)
        dtype = inputs.dtype
        # The two matrix products follow autocast. Accumulate gates in FP32.
        if dtype == torch.bfloat16:
            inputs, hidden, h = inputs.float(), hidden.float(), h.to(dtype).float()
        ir, iz, inn = (inputs + self.bias_ih).chunk(3, -1)
        hr, hz, hn = (hidden + self.bias_hh).chunk(3, -1)
        reset = torch.sigmoid(ir + hr)
        update = torch.sigmoid(iz + hz)
        candidate = torch.tanh(inn + reset * hn)
        return (candidate + update * (h - candidate)).to(dtype)
