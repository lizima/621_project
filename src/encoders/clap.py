"""CLAP (LAION HTSAT) frame-level encoder.

Loads the LAION CLAP model (audio + text branch + projections) and exposes
the audio backbone's frame-level features via HTSAT.forward_features ->
`fine_grained_embedding` (B, T, 768) for HTSAT-tiny.

The default LAION ckpt `630k-audioset-best.pt` pairs with HTSAT-tiny + RoBERTa.
We drop the text branch and projections after init to save memory; only the
audio path is used downstream.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

from .base import AudioEncoder

_CLAP_SRC = Path(__file__).resolve().parents[2] / "third_party/encoders/CLAP/src"
if str(_CLAP_SRC) not in sys.path:
    sys.path.insert(0, str(_CLAP_SRC))

# laion_clap.__init__ adds its own dir to sys.path so `clap_module` resolves.
from laion_clap import CLAP_Module  # noqa: E402


class CLAPEncoder(AudioEncoder):
    name = "clap"
    sample_rate = 48000
    output_dim = 768  # HTSAT-tiny hidden dim, matches `fine_grained_embedding`

    def __init__(self, ckpt_path: str | Path, amodel: str = "HTSAT-tiny"):
        super().__init__()
        # device='cpu' so CLAP_Module doesn't auto-move to cuda:0.
        self.clap = CLAP_Module(enable_fusion=False, amodel=amodel, device="cpu")
        self.clap.load_ckpt(str(ckpt_path), verbose=False)

        # We only need the HTSAT audio_branch. Drop everything else to free memory.
        self.audio_branch = self.clap.model.audio_branch
        del self.clap

    def forward(
        self,
        waveform: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # HTSAT (non-fusion) expects {'waveform': (B, T_audio)} at 48 kHz.
        out = self.audio_branch(
            {"waveform": waveform},
            device=waveform.device,
        )
        return out["fine_grained_embedding"]  # (B, T, 768)
