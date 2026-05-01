"""Encoder + linear classification head for the baselines.

Mirrors the M1/M2 audio-LM stack as closely as possible — same encoder
adapter, same `(B, T, D)` frame-level output — but replaces the
MLP-connector + LLM with a single linear head over a mean-pooled clip
embedding. This is the *audio-only* counterpart to the full audio-LM.
"""

from __future__ import annotations

import torch
from torch import nn

from src.encoders.base import AudioEncoder


class LinearHead(nn.Module):
    """Mean-pool over time, then a single linear layer to `n_classes` logits."""

    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_classes)

    def forward(self, frame_feats: torch.Tensor) -> torch.Tensor:
        clip = frame_feats.mean(dim=1)         # (B, T, D) -> (B, D)
        return self.linear(clip)               # (B, n_classes)


class EncoderClassifier(nn.Module):
    """Wraps an `AudioEncoder` plus a `LinearHead`."""

    def __init__(self, encoder: AudioEncoder, n_classes: int):
        super().__init__()
        self.encoder = encoder
        self.head = LinearHead(encoder.output_dim, n_classes)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        encoder_trainable = any(p.requires_grad for p in self.encoder.parameters())
        if encoder_trainable:
            feats = self.encoder(waveform)
        else:
            with torch.no_grad():
                feats = self.encoder(waveform)
        return self.head(feats)


def masked_bce_with_logits(
    logits: torch.Tensor,    # (B, C)
    target: torch.Tensor,    # (B, C) in {0, 1}
    mask: torch.Tensor,      # (B, C) in {0, 1}, 1 = annotated
) -> torch.Tensor:
    """BCE-with-logits averaged only over annotated (sample, class) pairs.

    Unknown pairs (mask=0) contribute zero gradient. This matches the
    OpenMIC partial-label protocol used by `src/eval/metrics.py`.
    """
    per_pair = nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    )
    denom = mask.sum().clamp(min=1.0)
    return (per_pair * mask).sum() / denom
