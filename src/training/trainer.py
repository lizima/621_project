"""Build a HF Trainer for the AudioLM. Used by `scripts/train.py`.

Kept small on purpose: the heavy lifting is inside `AudioLM` and the
collator. This module just translates our YAML into HF `TrainingArguments`
and instantiates the Trainer with our custom collator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments

from src.data.collate import AudioLMCollator


def build_training_args(cfg, output_dir: str | Path) -> TrainingArguments:
    t = cfg.training
    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=int(t.num_epochs),
        per_device_train_batch_size=int(t.per_device_train_batch_size),
        per_device_eval_batch_size=int(t.per_device_eval_batch_size),
        gradient_accumulation_steps=int(t.gradient_accumulation_steps),
        learning_rate=float(t.learning_rate),
        weight_decay=float(t.weight_decay),
        warmup_ratio=float(t.warmup_ratio),
        lr_scheduler_type=str(t.lr_scheduler_type),
        max_grad_norm=float(t.max_grad_norm),
        bf16=bool(t.bf16),
        fp16=bool(t.fp16),
        gradient_checkpointing=bool(t.gradient_checkpointing),
        logging_steps=int(t.logging_steps),
        save_strategy=str(t.get("save_strategy", "steps")),
        save_steps=int(t.save_steps),
        save_total_limit=int(t.save_total_limit),
        eval_strategy=str(t.eval_strategy),
        eval_steps=int(t.eval_steps),
        load_best_model_at_end=bool(t.load_best_model_at_end),
        metric_for_best_model=str(t.metric_for_best_model),
        greater_is_better=bool(t.greater_is_better),
        report_to=str(t.report_to),
        dataloader_num_workers=int(t.dataloader_num_workers),
        remove_unused_columns=bool(t.remove_unused_columns),
        seed=int(cfg.seed),
        # AudioLM has its own custom forward signature; HF can't infer this.
        label_names=["labels"],
    )


def _maybe_build_optimizer(cfg, model: torch.nn.Module):
    """If `encoder_lr_scale != 1.0` and the encoder has trainable params,
    build a 2-group AdamW: encoder gets `base_lr * scale`, everything
    else gets `base_lr`. Otherwise return None and let HF Trainer build
    the default single-group optimizer.
    """
    scale = float(cfg.training.get("encoder_lr_scale", 1.0))
    if scale == 1.0:
        return None
    encoder_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and n.startswith("encoder.")
    ]
    other_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("encoder.")
    ]
    if not encoder_params:
        return None  # encoder is frozen — scaling moot
    base_lr = float(cfg.training.learning_rate)
    wd = float(cfg.training.weight_decay)
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": base_lr * scale, "weight_decay": wd},
            {"params": other_params,   "lr": base_lr,         "weight_decay": wd},
        ],
    )
    return optimizer


def build_trainer(
    cfg,
    model: torch.nn.Module,        # AudioLM
    train_dataset: Dataset,
    eval_dataset: Dataset | None,
    output_dir: str | Path,
) -> Trainer:
    collator = AudioLMCollator(
        tokenizer=model.tokenizer,
        audio_token_id=model.audio_token_id,
        max_seq_length=int(cfg.training.max_seq_length),
    )
    args = build_training_args(cfg, output_dir)
    custom_optimizer = _maybe_build_optimizer(cfg, model)
    optimizers = (custom_optimizer, None) if custom_optimizer is not None else (None, None)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        optimizers=optimizers,
    )
    return trainer
