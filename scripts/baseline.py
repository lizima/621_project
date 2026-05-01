"""Encoder-only baselines on OpenMIC-2018.

Runs a single experimental cell of the form

    waveform -> AudioEncoder -> mean-pool over T -> Linear(D, 20) -> sigmoid

on the same train/val/test partitions as the audio-LM experiments. Loss is
masked BCE-with-logits over OpenMIC's *annotated* (sample, instrument)
pairs only, so the partial-label protocol matches `src/eval/metrics.py`
end-to-end.

The same script handles two settings, switched by `cfg.encoder.freeze`:

  * Linear probe (encoder frozen, only the linear head is trained)
  * Encoder fine-tune (encoder + head jointly trained; per-group LR via
    `cfg.training.encoder_lr_scale`, mirroring the M2-LR audio-LM run)

After training, evaluates on `data/prepared/test.json` at threshold 0.5
and dumps `predictions.json`, `metrics.json`, and `baseline_state.pt` to
`outputs/<exp_name>[<_seed{N}>]/`.

Usage:
    # linear probe (frozen encoder + linear head)
    CUDA_VISIBLE_DEVICES=N python scripts/baseline.py \
        --config configs/exp/probe_beats.yaml

    # encoder fine-tune (unfrozen encoder + linear head, per-group LR)
    CUDA_VISIBLE_DEVICES=N python scripts/baseline.py \
        --config configs/exp/ft_beats.yaml

    # tiny sanity overfit (50 train samples, 3 epochs)
    CUDA_VISIBLE_DEVICES=N python scripts/baseline.py \
        --config configs/exp/probe_beats.yaml --mini 50 --epochs 3

    # second seed
    CUDA_VISIBLE_DEVICES=N python scripts/baseline.py \
        --config configs/exp/probe_beats.yaml --seed 43
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from src.baseline.dataset import OpenMICMultiLabel, collate_baseline  # noqa: E402
from src.baseline.model import (  # noqa: E402
    EncoderClassifier,
    masked_bce_with_logits,
)
from src.data.openmic import load_class_map  # noqa: E402
from src.encoders.factory import build_encoder  # noqa: E402
from src.eval.metrics import compute_metrics  # noqa: E402


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=str)
    p.add_argument("--epochs", type=int, default=None,
                   help="override training.num_epochs")
    p.add_argument("--seed", type=int, default=None,
                   help="override cfg.seed; non-default seeds suffix the output dir")
    p.add_argument("--mini", type=int, default=None,
                   help="if set, train on only N samples (sanity-check overfit)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="sigmoid threshold for instrument prediction at eval time")
    p.add_argument("--no_test_eval", action="store_true",
                   help="skip the final test-set evaluation (training only)")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Train + eval loops                                                           #
# --------------------------------------------------------------------------- #
def train_one_epoch(
    model: EncoderClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    device: str,
    max_grad_norm: float,
    log_every: int,
    epoch_idx: int,
    total_epochs: int,
) -> float:
    encoder_trainable = any(p.requires_grad for p in model.encoder.parameters())
    if encoder_trainable:
        model.encoder.train()
    else:
        model.encoder.eval()
    model.head.train()

    running_loss = 0.0
    running_n = 0
    t0 = time.time()
    for step, batch in enumerate(loader, start=1):
        wave = batch["audio_waveform"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        logits = model(wave)
        loss = masked_bce_with_logits(logits, target, mask)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if max_grad_norm and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_grad_norm
            )
        optimizer.step()
        scheduler.step()

        running_loss += float(loss.item())
        running_n += 1
        if step % log_every == 0 or step == len(loader):
            avg = running_loss / max(1, running_n)
            lr0 = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - t0
            print(
                f"[ep {epoch_idx + 1}/{total_epochs} step {step}/{len(loader)}] "
                f"loss={avg:.4f}  lr={lr0:.2e}  elapsed={elapsed:.0f}s",
                flush=True,
            )
            running_loss = 0.0
            running_n = 0

    return float(loss.item())


@torch.no_grad()
def evaluate_on_split(
    model: EncoderClassifier,
    loader: DataLoader,
    class_list: list[str],
    device: str,
    threshold: float,
) -> tuple[list[dict], dict]:
    model.encoder.eval()
    model.head.eval()
    predictions: list[dict] = []
    for batch in loader:
        wave = batch["audio_waveform"].to(device, non_blocking=True)
        logits = model(wave)
        probs = torch.sigmoid(logits).cpu().numpy()
        picks = probs >= threshold                       # (B, C) bool
        for i, sk in enumerate(batch["sample_keys"]):
            pred_set = [class_list[j] for j in range(len(class_list)) if picks[i, j]]
            predictions.append({
                "sample_key": sk,
                "annotated_instruments": batch["annotated_instruments"][i],
                "pred_instruments": pred_set,
            })
    metrics = compute_metrics(predictions, class_list)
    return predictions, metrics


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs/base.yaml"),
        OmegaConf.load(args.config),
    )
    if args.epochs is not None:
        cfg.training.num_epochs = int(args.epochs)
    if args.seed is not None:
        cfg.seed = int(args.seed)

    seed = int(cfg.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    seed_suffix = f"_seed{seed}" if seed != 42 else ""
    mini_suffix = "_mini" if args.mini else ""
    output_dir = ROOT / cfg.paths.output_root / (
        cfg.exp_name + mini_suffix + seed_suffix
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== {cfg.exp_name}  (seed={seed})  ===")
    print(f"output: {output_dir}")
    print(f"frozen encoder: {bool(cfg.encoder.get('freeze', True))}")

    # ----- model -----
    encoder = build_encoder(cfg, project_root=ROOT)  # respects cfg.encoder.freeze
    class_list = load_class_map(ROOT / cfg.data.class_map)
    n_classes = len(class_list)
    model = EncoderClassifier(encoder=encoder, n_classes=n_classes).to(args.device)

    n_train_enc = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
    n_train_head = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    print(
        f"[trainable] encoder={n_train_enc / 1e6:.2f}M  head={n_train_head / 1e3:.1f}K  "
        f"total={(n_train_enc + n_train_head) / 1e6:.2f}M"
    )

    # ----- data -----
    prepared = ROOT / cfg.data.prepared_dir
    train_ds = OpenMICMultiLabel(
        prepared / "train.json",
        sample_rate=encoder.sample_rate,
        max_audio_seconds=int(cfg.data.max_audio_seconds),
        class_list=class_list,
        limit=args.mini,
    )
    val_ds = OpenMICMultiLabel(
        prepared / "val.json",
        sample_rate=encoder.sample_rate,
        max_audio_seconds=int(cfg.data.max_audio_seconds),
        class_list=class_list,
        limit=min(args.mini, 32) if args.mini else None,
    )
    test_ds = OpenMICMultiLabel(
        prepared / "test.json",
        sample_rate=encoder.sample_rate,
        max_audio_seconds=int(cfg.data.max_audio_seconds),
        class_list=class_list,
    )
    print(f"[data] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    bs_train = int(cfg.training.per_device_train_batch_size)
    bs_eval = int(cfg.training.per_device_eval_batch_size)
    nw = int(cfg.training.dataloader_num_workers)
    train_loader = DataLoader(
        train_ds, batch_size=bs_train, shuffle=True, num_workers=nw,
        collate_fn=collate_baseline, drop_last=False, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs_eval, shuffle=False, num_workers=nw,
        collate_fn=collate_baseline, drop_last=False, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs_eval, shuffle=False, num_workers=nw,
        collate_fn=collate_baseline, drop_last=False, pin_memory=True,
    )

    # ----- optimizer -----
    base_lr = float(cfg.training.learning_rate)
    enc_scale = float(cfg.training.get("encoder_lr_scale", 1.0))
    wd = float(cfg.training.weight_decay)

    head_params = [p for p in model.head.parameters() if p.requires_grad]
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if enc_params:
        param_groups = [
            {"params": head_params, "lr": base_lr, "weight_decay": wd},
            {"params": enc_params, "lr": base_lr * enc_scale, "weight_decay": wd},
        ]
        print(f"[optim] head_lr={base_lr:.1e}  encoder_lr={base_lr * enc_scale:.1e}")
    else:
        param_groups = [{"params": head_params, "lr": base_lr, "weight_decay": wd}]
        print(f"[optim] head_lr={base_lr:.1e}  (encoder frozen)")
    optimizer = torch.optim.AdamW(param_groups)

    n_epochs = int(cfg.training.num_epochs)
    n_total_steps = max(1, n_epochs * len(train_loader))
    warmup_ratio = float(cfg.training.get("warmup_ratio", 0.0))
    n_warmup = int(round(warmup_ratio * n_total_steps))

    def lr_lambda(step: int) -> float:
        if n_warmup > 0 and step < n_warmup:
            return float(step) / float(max(1, n_warmup))
        progress = float(step - n_warmup) / float(max(1, n_total_steps - n_warmup))
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ----- train -----
    max_gn = float(cfg.training.max_grad_norm)
    log_every = int(cfg.training.logging_steps)
    val_history: list[dict] = []
    for ep in range(n_epochs):
        train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=args.device,
            max_grad_norm=max_gn,
            log_every=log_every,
            epoch_idx=ep,
            total_epochs=n_epochs,
        )
        _, val_metrics = evaluate_on_split(
            model, val_loader, class_list, args.device, args.threshold
        )
        print(
            f"[val ep {ep + 1}/{n_epochs}] "
            f"micro F1={val_metrics['micro_f1']:.4f}  "
            f"macro F1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )
        val_history.append({
            "epoch": ep + 1,
            "micro_f1": val_metrics["micro_f1"],
            "macro_f1": val_metrics["macro_f1"],
        })

    # ----- save state -----
    state = {
        "head": model.head.state_dict(),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "val_history": val_history,
        "seed": seed,
        "threshold": float(args.threshold),
    }
    if any(p.requires_grad for p in model.encoder.parameters()):
        state["encoder"] = {
            k: v.detach().clone().contiguous()
            for k, v in model.encoder.state_dict().items()
        }
    torch.save(state, output_dir / "baseline_state.pt")
    print(f"[save] {output_dir / 'baseline_state.pt'}")

    if args.no_test_eval:
        return

    # ----- test eval -----
    predictions, metrics = evaluate_on_split(
        model, test_loader, class_list, args.device, args.threshold
    )
    with open(output_dir / "predictions.json", "w") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print()
    print("=" * 64)
    print(f"experiment:    {cfg.exp_name}  (seed={seed})")
    print(f"n predictions: {metrics['n_predictions']}")
    print(f"n eval pairs:  {metrics['n_eval_pairs']}  (only annotated pairs)")
    print(
        f"micro F1:      {metrics['micro_f1']:.4f}  "
        f"(P={metrics['micro_precision']:.3f}, R={metrics['micro_recall']:.3f})"
    )
    print(f"macro F1:      {metrics['macro_f1']:.4f}")
    print("-" * 64)
    print(
        f"{'class':<22s} {'P':>6s} {'R':>6s} {'F1':>6s} "
        f"{'tp':>5s} {'fp':>5s} {'fn':>5s} {'sup':>5s}"
    )
    for c, m in metrics["per_class"].items():
        print(
            f"{c:<22s} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} "
            f"{m['tp']:>5d} {m['fp']:>5d} {m['fn']:>5d} {m['support']:>5d}"
        )
    print("=" * 64)
    print(f"saved: {output_dir}/")


if __name__ == "__main__":
    main()
