"""Convert a Trainer-written checkpoint into the `final_adapter/` layout
expected by `src/eval/load_model.py`.

Trainer ckpt layout (after our state_dict override):
    checkpoint-N/
      model.safetensors          # connector.* + llm.*lora_* keys
      optimizer.pt, scheduler.pt, ...

final_adapter layout (what eval expects):
    final_adapter/
      lora/                      # PeftModel.save_pretrained output
      connector.pt               # raw state_dict
      tokenizer/

Usage:
    python scripts/finalize_adapter.py \
        --config configs/exp/m1_panns.yaml \
        --checkpoint outputs/m1_panns/checkpoint-1839 \
        --output    outputs/m1_panns/final_adapter
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from src.connectors.mlp import MLPConnector  # noqa: E402
from src.encoders.factory import build_encoder  # noqa: E402
from src.models.audio_lm import AudioLM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True,
                    help="checkpoint-N dir produced by HF Trainer")
    ap.add_argument("--output", required=True,
                    help="output dir; will be created (e.g. outputs/m1_panns/final_adapter)")
    args = ap.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs/base.yaml"),
        OmegaConf.load(args.config),
    )
    ckpt_dir = Path(args.checkpoint).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build a fresh AudioLM with LoRA applied (random init), CPU-only is fine.
    print(f"[1/4] building AudioLM (lora_cfg → wrapped, on CPU) ...")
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

    # 2. Load trainer state_dict (connector.* + llm.*lora_*) over our random init.
    state_path = ckpt_dir / "model.safetensors"
    print(f"[2/4] loading {state_path} ...")
    state = load_file(str(state_path))
    missing, unexpected = model.load_state_dict(state, strict=False)
    n_loaded = sum(1 for _ in state.keys())
    print(f"      loaded {n_loaded} tensors  "
          f"(missing={len(missing)}, unexpected={len(unexpected)} — expected, base LLM is frozen)")

    # 3. Save in final_adapter layout
    print(f"[3/4] saving final_adapter layout to {out_dir} ...")
    (out_dir / "lora").mkdir(exist_ok=True)
    model.llm.save_pretrained(str(out_dir / "lora"))
    torch.save(model.connector.state_dict(), out_dir / "connector.pt")
    model.tokenizer.save_pretrained(str(out_dir / "tokenizer"))
    # If the trainer ckpt contained encoder.* keys (M2 unfrozen), save them too.
    encoder_state = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
    if encoder_state:
        torch.save(encoder_state, out_dir / "encoder.pt")
        print(f"      also saved encoder.pt ({len(encoder_state)} keys, "
              f"sum={sum(v.numel() for v in encoder_state.values()) / 1e6:.1f}M params)")

    # 4. Verify by listing
    print(f"[4/4] contents:")
    for sub in sorted((out_dir).rglob("*")):
        if sub.is_file():
            size = sub.stat().st_size
            print(f"  {sub.relative_to(out_dir)}: {size / 1e6:.1f} MB")
    print("done.")


if __name__ == "__main__":
    main()
