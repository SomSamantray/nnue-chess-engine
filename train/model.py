"""From-scratch Perspective (768 -> 512)x2 -> 1 SCReLU NNUE model in PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn

NNUE_VERSION = 1
NNUE_INPUT_SIZE = 768
NNUE_HIDDEN_SIZE = 512
NNUE_QA = 255
NNUE_QB = 64
NNUE_SCALE = 400


class PerspectiveNNUE(nn.Module):
    """Dual-perspective SCReLU NNUE matching engine/src/nnue.cpp."""

    def __init__(
        self,
        input_size: int = NNUE_INPUT_SIZE,
        hidden_size: int = NNUE_HIDDEN_SIZE,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.ft = nn.EmbeddingBag(input_size, hidden_size, mode="sum", sparse=False)
        self.ft_bias = nn.Parameter(torch.zeros(hidden_size))
        self.out = nn.Linear(2 * hidden_size, 1)

        # Conservative initialization to prevent early int16 saturation.
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.ft_bias)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        us_indices: torch.Tensor,
        them_indices: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        us_acc = self.ft(us_indices, offsets) + self.ft_bias
        th_acc = self.ft(them_indices, offsets) + self.ft_bias
        us_act = torch.clamp(us_acc, 0.0, 1.0).square()
        th_act = torch.clamp(th_acc, 0.0, 1.0).square()
        hidden = torch.cat([us_act, th_act], dim=1)
        return self.out(hidden).squeeze(-1)

    @torch.no_grad()
    def clamp_weights_for_quantization(self) -> None:
        """Keep weights safely inside int16 quantization range."""
        max_ft = 1.98
        max_out = 1.98
        self.ft.weight.clamp_(-max_ft, max_ft)
        self.ft_bias.clamp_(-max_ft, max_ft)
        self.out.weight.clamp_(-max_out, max_out)
        self.out.bias.clamp_(-8.0, 8.0)
