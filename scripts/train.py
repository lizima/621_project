"""Train AudioLM on OpenMIC-2018 (one stage at a time).

Usage:
    # tiny overfit sanity (single GPU, fast):
    python scripts/train.py --config configs/exp/m1_panns.yaml --mini 100 \
                            --epochs 5 --device cuda:1

    # full training (DDP across GPUs 1-7):
    accelerate launch --multi_gpu --num_processes 7 \
        scripts/train.py --config configs/exp/m1_panns.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from src.connectors.mlp import MLPConnector  # noqa: E402
from src.data.instr_dataset import OpenMICDataset  # noqa: E402
from src.encoders.factory import build_encoder  # noqa: E402
from src.models.audio_lm import AudioLM  # noqa: E402
from src.training.trainer import build_trainer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=str)
    p.add_argument(
        "--mini", type=int, default=None,
        help="if set, use only N samples from train (for overfit sanity)",
    )
    p.add_argument(
        "--epochs", type=int, default=None,
        help="override training.num_epochs (useful for tiny overfit)",
    )
    p.add_argument(
        "--device", type=str, default=None,
        help="single-GPU device override (e.g., cuda:1). Ignored under accelerate launch.",
    )
    p.add_argument(
        "--seed", type=int, default=None,
        help="override cfg.seed; non-default seeds also append '_seed{N}' to output dir",
    )
    p.add_argument(
        "--output_subdir", type=str, default=None,
        help="override output dir suffix (default = exp_name, plus '_mini' if --mini)",
    )
    return p.parse_args()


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

    # mini overfit mode: kill eval/multi-worker overhead, log every step,
    # save a couple of intermediate ckpts so we exercise the save path
    if args.mini:
        cfg.training.eval_strategy = "no"
        cfg.training.save_strategy = "steps"
        cfg.training.save_steps = 50
        cfg.training.save_total_limit = 2
        cfg.training.load_best_model_at_end = False
        cfg.training.logging_steps = 1
        cfg.training.gradient_accumulation_steps = 1
        cfg.training.dataloader_num_workers = 0

    seed_suffix = f"_seed{int(cfg.seed)}" if int(cfg.seed) != 42 else ""
    exp_subdir = args.output_subdir or (
        cfg.exp_name + ("_mini" if args.mini else "") + seed_suffix
    )
    output_dir = ROOT / cfg.paths.output_root / exp_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    distributed = "LOCAL_RANK" in os.environ
    device = (args.device or "cuda:0") if not distributed else None
    is_main = (not distributed) or int(os.environ.get("LOCAL_RANK", "0")) == 0
    if is_main:
        print(f"=== {cfg.exp_name} ===")
        print(f"output: {output_dir}")
        print(f"distributed: {distributed}, device: {device}")

    # ----- model -----
    encoder = build_encoder(cfg, project_root=ROOT)
    connector = MLPConnector(
        in_dim=int(cfg.encoder.output_dim),
        out_dim=int(cfg.connector.hidden_dim),
        inner_dim=int(cfg.connector.inner_dim),
        num_layers=int(cfg.connector.num_layers),
        activation=str(cfg.connector.activation),
        dropout=float(cfg.connector.dropout),
        pool=str(cfg.connector.get("pool", "none")),
        pool_stride=int(cfg.connector.get("pool_stride", 1)),
        output_norm=str(cfg.connector.get("output_norm", "none")),
    )
    lora_cfg = dict(
        r=int(cfg.llm.lora.r),
        lora_alpha=int(cfg.llm.lora.alpha),
        lora_dropout=float(cfg.llm.lora.dropout),
        bias=str(cfg.llm.lora.bias),
        target_modules=list(cfg.llm.lora.target_modules),
    )
    model = AudioLM(
        encoder=encoder,
        connector=connector,
        llm_name=str(cfg.llm.name),
        lora_cfg=lora_cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation=str(cfg.llm.attn_implementation),
        trust_remote_code=bool(cfg.llm.trust_remote_code),
    )
    if not distributed and device is not None:
        model.to(device)

    if is_main:
        s = model.trainable_param_summary()
        print(f"[trainable] {s}, total = {sum(s.values()) / 1e6:.1f}M")

    # ----- data -----
    prepared = ROOT / cfg.data.prepared_dir
    train_ds = OpenMICDataset(
        prepared / "train.json",
        sample_rate=encoder.sample_rate,
        max_audio_seconds=int(cfg.data.max_audio_seconds),
        limit=args.mini,
    )
    val_ds = OpenMICDataset(
        prepared / "val.json",
        sample_rate=encoder.sample_rate,
        max_audio_seconds=int(cfg.data.max_audio_seconds),
        # in mini mode, also shrink val (else eval dominates wall time)
        limit=min(args.mini, 16) if args.mini else None,
    )
    if is_main:
        print(f"[data] train={len(train_ds)}, val={len(val_ds)}")

    # ----- trainer -----
    trainer = build_trainer(
        cfg=cfg,
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        output_dir=output_dir,
    )

    trainer.train()

    if is_main:
        adapter_dir = output_dir / "final_adapter"
        adapter_dir.mkdir(exist_ok=True)
        if hasattr(model.llm, "save_pretrained"):
            model.llm.save_pretrained(adapter_dir / "lora")
        torch.save(model.connector.state_dict(), adapter_dir / "connector.pt")
        model.tokenizer.save_pretrained(adapter_dir / "tokenizer")
        # If encoder was trainable (M2), also persist its tuned weights.
        if any(p.requires_grad for p in model.encoder.parameters()):
            enc_state = {
                k: v.detach().clone().contiguous()
                for k, v in model.encoder.state_dict().items()
            }
            torch.save(enc_state, adapter_dir / "encoder.pt")
            print(f"[done] saved adapter (incl. encoder.pt, {len(enc_state)} keys) to {adapter_dir}")
        else:
            print(f"[done] saved adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
