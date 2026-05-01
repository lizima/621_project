"""BEATs frame-level encoder.

Wraps the official BEATs implementation. We disable the AudioSet predictor
head so `extract_features` returns raw transformer hidden states instead of
sigmoid logits. Output: (B, T, 768) for the iter3+ AS2M base model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from .base import AudioEncoder

_BEATS_DIR = Path(__file__).resolve().parents[2] / "third_party/encoders/beats"
if str(_BEATS_DIR) not in sys.path:
    sys.path.insert(0, str(_BEATS_DIR))

from BEATs import BEATs, BEATsConfig  # noqa: E402


class BEATsEncoder(AudioEncoder):
    name = "beats"
    sample_rate = 16000
    output_dim = 768

    def __init__(self, ckpt_path: str | Path):
        super().__init__()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = BEATsConfig(ckpt["cfg"])
        self.backbone = BEATs(cfg)
        self.backbone.load_state_dict(ckpt["model"])
        # Drop the AudioSet predictor so extract_features returns raw frame-level features.
        self.backbone.predictor = None

    def forward(
        self,
        waveform: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_mask is not None:
            padding_mask = ~attn_mask.bool()  # attn_mask: True = valid, padding_mask: True = pad
        else:
            padding_mask = torch.zeros_like(waveform, dtype=torch.bool)
        features, _ = self.backbone.extract_features(
            source=waveform, padding_mask=padding_mask
        )
        return features  # (B, T, 768)
