"""Rebuild an inference-ready AudioLM from a saved `final_adapter/` directory.

The saved adapter contains:
    final_adapter/
      ├── lora/                # PEFT adapter (adapter_config.json + adapter_model.safetensors)
      ├── connector.pt         # raw state_dict
      └── tokenizer/           # tokenizer with the <|audio|> additional token

We reconstruct the AudioLM *without* a fresh LoRA, then attach the trained
LoRA via `PeftModel.from_pretrained`, and finally restore the connector
weights. The encoder is frozen and reloaded fresh from its own ckpt.
"""

from __future__ import annotations

from pathlib import Path

import torch
from peft import PeftModel

from src.connectors.mlp import MLPConnector
from src.encoders.factory import build_encoder
from src.models.audio_lm import AudioLM


def load_audio_lm_for_eval(
    cfg,
    adapter_dir: str | Path,
    project_root: str | Path,
    device: str = "cuda:0",
    torch_dtype: torch.dtype = torch.bfloat16,
) -> AudioLM:
    adapter_dir = Path(adapter_dir)

    encoder = build_encoder(cfg, project_root=project_root)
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

    model = AudioLM(
        encoder=encoder,
        connector=connector,
        llm_name=str(cfg.llm.name),
        lora_cfg=None,                  # no fresh LoRA — we attach the trained one below
        torch_dtype=torch_dtype,
        attn_implementation=str(cfg.llm.attn_implementation),
        trust_remote_code=bool(cfg.llm.trust_remote_code),
    )

    state = torch.load(adapter_dir / "connector.pt", map_location="cpu")
    model.connector.load_state_dict(state)

    # M2: if the adapter saved a fine-tuned encoder, load it on top of the
    # pretrained one. (Absent for M1 frozen runs.)
    enc_path = adapter_dir / "encoder.pt"
    if enc_path.exists():
        enc_state = torch.load(enc_path, map_location="cpu")
        missing, unexpected = model.encoder.load_state_dict(enc_state, strict=False)
        print(f"[load_model] applied tuned encoder weights from {enc_path.name} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    model.llm = PeftModel.from_pretrained(model.llm, str(adapter_dir / "lora"))

    model.to(device)
    model.eval()
    return model
