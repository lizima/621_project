"""Instruction-tuning Dataset for OpenMIC-2018.

Reads JSON produced by `scripts/prepare_openmic.py` and yields per-sample
dicts with the raw 10-second waveform plus the instruction/response strings.
Tokenization happens later in the collator (it needs the tokenizer, which
in turn lives on the AudioLM, so it's deferred to collate-time).
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset


class OpenMICDataset(Dataset):
    def __init__(
        self,
        json_path: str | Path,
        sample_rate: int,
        max_audio_seconds: int = 10,
        limit: int | None = None,
    ):
        with open(json_path) as f:
            records = json.load(f)
        if limit is not None:
            records = records[:limit]
        self.records = records
        self.sample_rate = int(sample_rate)
        self.target_len = int(self.sample_rate * max_audio_seconds)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        wave, _ = librosa.load(rec["audio_path"], sr=self.sample_rate, mono=True)
        if wave.shape[0] < self.target_len:
            wave = np.pad(wave, (0, self.target_len - wave.shape[0]))
        else:
            wave = wave[: self.target_len]
        return {
            "audio_waveform": torch.from_numpy(wave).float(),
            "instruction": rec["instruction"],
            "response": rec["response"],
            "sample_key": rec["sample_key"],
        }
