"""PANNs (Cnn14) frame-level encoder.

We re-execute Cnn14.forward up to conv_block6, then mean-pool over the
frequency axis to get (B, T', 2048) frame-level features. The clip-level
fc layers (fc1, fc_audioset) are loaded from the checkpoint but unused.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from .base import AudioEncoder

_PANNS_DIR = Path(__file__).resolve().parents[2] / "third_party/encoders/audioset_tagging_cnn"
_PANNS_PYTORCH = _PANNS_DIR / "pytorch"
if str(_PANNS_PYTORCH) not in sys.path:
    sys.path.insert(0, str(_PANNS_PYTORCH))

from models import Cnn14  # noqa: E402

# AudioSet defaults (matches the published Cnn14_mAP=0.431 checkpoint)
_PANNS_DEFAULTS = dict(
    sample_rate=32000,
    window_size=1024,
    hop_size=320,
    mel_bins=64,
    fmin=50,
    fmax=14000,
    classes_num=527,
)


class PANNsEncoder(AudioEncoder):
    name = "panns"
    sample_rate = 32000
    output_dim = 2048

    def __init__(self, ckpt_path: str | Path):
        super().__init__()
        self.backbone = Cnn14(**_PANNS_DEFAULTS)
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        state = ckpt["model"] if "model" in ckpt else ckpt
        self.backbone.load_state_dict(state, strict=True)

    def forward(
        self,
        waveform: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = self.backbone
        x = b.spectrogram_extractor(waveform)              # (B, 1, T_spec, F_bin)
        x = b.logmel_extractor(x)                          # (B, 1, T_spec, n_mels)
        x = x.transpose(1, 3)
        x = b.bn0(x)
        x = x.transpose(1, 3)
        x = b.conv_block1(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = b.conv_block2(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = b.conv_block3(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = b.conv_block4(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = b.conv_block5(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = b.conv_block6(x, pool_size=(1, 1), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = torch.mean(x, dim=3)                           # (B, 2048, T')
        x = x.transpose(1, 2).contiguous()                 # (B, T', 2048)
        return x
