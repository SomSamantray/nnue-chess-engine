"""From-scratch Perspective SCReLU NNUE models (v1 and v2) in PyTorch."""

from __future__ import annotations

import torch
import torch.nn as nn

NNUE_VERSION = 1
NNUE_V2_VERSION = 2
NNUE_INPUT_SIZE = 768
NNUE_HIDDEN_SIZE = 512
NNUE_V2_KING_BUCKETS = 8
NNUE_V2_HIDDEN_SIZE = 1024
NNUE_V2_OUTPUT_BUCKETS = 8
NNUE_QA = 255
NNUE_QB = 64
NNUE_SCALE = 400


class PerspectiveNNUE(nn.Module):
    """Dual-perspective (768 -> 512)x2 -> 1 SCReLU NNUE matching NNUEV1."""

    def __init__(
        self,
        input_size: int = NNUE_INPUT_SIZE,
        hidden_size: int = NNUE_HIDDEN_SIZE,
    ) -> None:
        super().__init__()
        self.version = NNUE_VERSION
        self.input_size = input_size
        self.king_buckets = 1
        self.hidden_size = hidden_size
        self.output_buckets = 1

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
        out_buckets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del out_buckets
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


class PerspectiveNNUEv2(nn.Module):
    """Dual-perspective (768x8 -> 1024)x2 -> 8 SCReLU NNUE matching NNUEV2."""

    def __init__(
        self,
        input_size: int = NNUE_INPUT_SIZE,
        king_buckets: int = NNUE_V2_KING_BUCKETS,
        hidden_size: int = NNUE_V2_HIDDEN_SIZE,
        output_buckets: int = NNUE_V2_OUTPUT_BUCKETS,
    ) -> None:
        super().__init__()
        self.version = NNUE_V2_VERSION
        self.input_size = input_size
        self.king_buckets = king_buckets
        self.hidden_size = hidden_size
        self.output_buckets = output_buckets

        self.ft = nn.EmbeddingBag(king_buckets * input_size, hidden_size, mode="sum", sparse=False)
        self.ft_bias = nn.Parameter(torch.zeros(hidden_size))
        self.out = nn.Linear(2 * hidden_size, output_buckets)

        nn.init.normal_(self.ft.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.ft_bias)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.04)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        us_indices: torch.Tensor,
        them_indices: torch.Tensor,
        offsets: torch.Tensor,
        out_buckets: torch.Tensor,
    ) -> torch.Tensor:
        us_acc = self.ft(us_indices, offsets) + self.ft_bias
        th_acc = self.ft(them_indices, offsets) + self.ft_bias
        us_act = torch.clamp(us_acc, 0.0, 1.0).square()
        th_act = torch.clamp(th_acc, 0.0, 1.0).square()
        hidden = torch.cat([us_act, th_act], dim=1)
        all_logits = self.out(hidden)  # [B, output_buckets]
        return all_logits.gather(1, out_buckets.unsqueeze(1)).squeeze(1)

    @torch.no_grad()
    def clamp_weights_for_quantization(self) -> None:
        """Keep weights safely inside int16 quantization range."""
        max_ft = 1.98
        max_out = 1.98
        self.ft.weight.clamp_(-max_ft, max_ft)
        self.ft_bias.clamp_(-max_ft, max_ft)
        self.out.weight.clamp_(-max_out, max_out)
        self.out.bias.clamp_(-8.0, 8.0)
