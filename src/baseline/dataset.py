"""Multi-label OpenMIC Dataset for the encoder-only baselines.

Reuses the same JSON files written by `scripts/prepare_openmic.py` (so the
train/val/test partitions match the audio-LM experiments exactly), but
yields multi-hot target + annotation-mask vectors instead of instruction /
response strings.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset


class OpenMICMultiLabel(Dataset):
    """Yields per-sample dicts with waveform + multi-hot target + annotation mask.

    Returned dict keys:
        audio_waveform: (T_audio,) float32 — mono, padded/truncated to fixed length
        target:         (n_classes,) float32 — 1 if positive, 0 otherwise
        mask:           (n_classes,) float32 — 1 if annotated, 0 if unknown
        sample_key:     str
        annotated_instruments: dict (kept verbatim for downstream metrics)
    """

    def __init__(
        self,
        json_path: str | Path,
        sample_rate: int,
        max_audio_seconds: int,
        class_list: list[str],
        limit: int | None = None,
    ):
        with open(json_path) as f:
            records = json.load(f)
        if limit is not None:
            records = records[:limit]
        self.records = records
        self.sample_rate = int(sample_rate)
        self.target_len = int(self.sample_rate * max_audio_seconds)
        self.class_list = list(class_list)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_list)}
        self.n_classes = len(self.class_list)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        wave, _ = librosa.load(rec["audio_path"], sr=self.sample_rate, mono=True)
        if wave.shape[0] < self.target_len:
            wave = np.pad(wave, (0, self.target_len - wave.shape[0]))
        else:
            wave = wave[: self.target_len]

        target = np.zeros(self.n_classes, dtype=np.float32)
        mask = np.zeros(self.n_classes, dtype=np.float32)
        for c, info in rec.get("annotated_instruments", {}).items():
            j = self.class_to_idx.get(c)
            if j is None:
                continue
            mask[j] = 1.0
            if info.get("positive", False):
                target[j] = 1.0

        return {
            "audio_waveform": torch.from_numpy(wave).float(),
            "target": torch.from_numpy(target),
            "mask": torch.from_numpy(mask),
            "sample_key": rec["sample_key"],
            "annotated_instruments": rec.get("annotated_instruments", {}),
        }


def collate_baseline(batch: list[dict]) -> dict:
    return {
        "audio_waveform": torch.stack([b["audio_waveform"] for b in batch], dim=0),
        "target": torch.stack([b["target"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "sample_keys": [b["sample_key"] for b in batch],
        "annotated_instruments": [b["annotated_instruments"] for b in batch],
    }
