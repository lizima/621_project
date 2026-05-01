"""End-to-end CMI-Bench instrument-task evaluation: load adapter →
generate → compute task-appropriate metric.

Two tasks supported:
    * ``nsynth`` — multi-class top-1 accuracy
    * ``mtg``    — multi-label micro/macro F1

Audio cropping note: our trained models were exposed to at most
``cfg.data.max_audio_seconds`` of audio (10 s for OpenMIC training).
NSynth clips are 4 s (will be zero-padded). MTG clips on disk are 30 s
(will be truncated to the first 10 s). This intentionally keeps the
input distribution matched to training; the proposal does not require
30 s evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import torch

from src.data.cmi_dataset import class_list_for, load_cmi_records
from src.eval.cmi_decode import generate_cmi_predictions
from src.eval.cmi_metrics import compute_mtg_f1, compute_nsynth_accuracy
from src.eval.load_model import load_audio_lm_for_eval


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


def _run_one_task(
    cfg,
    task: str,
    model,
    project_root: Path,
    output_dir: Path,
    adapter_dir: Path,
    device: str,
    limit: int | None,
    batch_size: int,
) -> dict:
    records = load_cmi_records(task, project_root=project_root, limit=limit)
    class_list = class_list_for(task)
    audio_loader = _make_audio_loader(
        sample_rate=model.encoder.sample_rate,
        max_audio_seconds=int(cfg.data.max_audio_seconds),
    )
    predictions = generate_cmi_predictions(
        model=model,
        records=records,
        class_list=class_list,
        audio_loader=audio_loader,
        device=device,
        batch_size=batch_size,
        max_new_tokens=int(cfg.eval.generation.max_new_tokens),
    )
    if task == "nsynth":
        metrics = compute_nsynth_accuracy(predictions, class_list)
    else:
        metrics = compute_mtg_f1(predictions, class_list)
    metrics["task"] = task
    metrics["adapter"] = str(adapter_dir.resolve())
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "predictions.json").open("w") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    with (output_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


def evaluate_cmi_task(
    cfg,
    task: str,                        # "nsynth" | "mtg"
    adapter_dir: str | Path,
    project_root: str | Path,
    output_dir: str | Path,
    device: str = "cuda:0",
    limit: int | None = None,
    batch_size: int = 4,
) -> dict:
    project_root = Path(project_root)
    adapter_dir = Path(adapter_dir)
    model = load_audio_lm_for_eval(cfg, adapter_dir, project_root, device=device)
    return _run_one_task(
        cfg=cfg, task=task, model=model,
        project_root=project_root,
        output_dir=Path(output_dir),
        adapter_dir=adapter_dir,
        device=device, limit=limit, batch_size=batch_size,
    )


def evaluate_cmi_both(
    cfg,
    adapter_dir: str | Path,
    project_root: str | Path,
    output_root: str | Path,         # parent dir; we make eval_cmi_<task>/ inside
    device: str = "cuda:0",
    limit: int | None = None,
    batch_size: int = 4,
) -> dict[str, dict]:
    """Run both tasks back-to-back, sharing one model load."""
    project_root = Path(project_root)
    adapter_dir = Path(adapter_dir)
    output_root = Path(output_root)
    model = load_audio_lm_for_eval(cfg, adapter_dir, project_root, device=device)
    out: dict[str, dict] = {}
    for task in ("nsynth", "mtg"):
        out[task] = _run_one_task(
            cfg=cfg, task=task, model=model,
            project_root=project_root,
            output_dir=output_root / f"eval_cmi_{task}",
            adapter_dir=adapter_dir,
            device=device, limit=limit, batch_size=batch_size,
        )
    return out
