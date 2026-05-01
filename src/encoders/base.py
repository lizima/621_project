"""Common interface for frame-level audio encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class AudioEncoder(nn.Module, ABC):
    """All encoders implement this contract.

    Each encoder declares its expected input sample rate and output hidden dim
    as class-level attributes. Forward takes a (B, T_audio) mono waveform at
    `self.sample_rate` and returns (B, T_frames, output_dim).
    """

    name: str = ""
    sample_rate: int = 0
    output_dim: int = 0

    @abstractmethod
    def forward(
        self,
        waveform: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """waveform: (B, T_audio); returns (B, T_frames, output_dim)."""
        raise NotImplementedError

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def unfreeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = True
