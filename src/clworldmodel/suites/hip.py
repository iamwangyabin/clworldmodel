# SPDX-License-Identifier: Apache-2.0
"""HIP support for the PaperSuite RSSM with a missing fused BF16 GRU kernel."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .spec import Experiment


def needs_unfused_gru(spec: Experiment) -> bool:
    return (spec.device == "cuda" and bool(getattr(torch.version, "hip", None))
            and spec.compute_dtype == "bfloat16" and spec.method != "pwm")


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
