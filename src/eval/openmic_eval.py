"""End-to-end OpenMIC evaluation: load adapter → generate → compute F1."""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import torch

from src.data.openmic import load_class_map
from src.eval.decode import generate_predictions
from src.eval.load_model import load_audio_lm_for_eval
from src.eval.metrics import compute_metrics


def _make_audio_loader(sample_rate: int, max_audio_seconds: int):
    target_len = int(sample_rate) * int(max_audio_seconds)

    def _load(path: str) -> torch.Tensor:
        wave, _ = librosa.load(path, sr=sample_rate, mono=True)
        if wave.shape[0] < target_len:
            wave = np.pad(wave, (0, target_len - wave.shape[0]))
        else:
            wave = wave[:target_len]
        return torch.from_numpy(wave).float()

    return _load


def evaluate_on_test(
    cfg,
    adapter_dir: str | Path,
    project_root: str | Path,
    output_dir: str | Path,
    device: str = "cuda:0",
    limit: int | None = None,
    batch_size: int = 4,
) -> dict:
    project_root = Path(project_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_audio_lm_for_eval(cfg, adapter_dir, project_root, device=device)

    test_path = project_root / cfg.data.prepared_dir / "test.json"
    with open(test_path) as f:
        records = json.load(f)
    if limit is not None:
        records = records[:limit]

    class_list = load_class_map(project_root / cfg.data.class_map)

    audio_loader = _make_audio_loader(
        sample_rate=model.encoder.sample_rate,
        max_audio_seconds=int(cfg.data.max_audio_seconds),
    )

    predictions = generate_predictions(
        model=model,
        records=records,
        class_list=class_list,
        audio_loader=audio_loader,
        device=device,
        batch_size=batch_size,
        max_new_tokens=int(cfg.eval.generation.max_new_tokens),
    )

    metrics = compute_metrics(predictions, class_list)

    with open(output_dir / "predictions.json", "w") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics
