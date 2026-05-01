"""End-to-end sanity test for AudioLM:
    encoder → connector → Qwen + LoRA, with a real OpenMIC clip and a
    realistic chat-templated prompt.

Verifies:
    1. forward returns finite loss
    2. backward populates gradients on connector + LoRA weights
    3. backward populates NO gradients on the (frozen) encoder
       and on the base LLM weights
    4. trainable param tally matches expectation

Usage:
    python scripts/test_audio_lm.py [--config configs/exp/m1_panns.yaml]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import librosa
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from src.connectors.mlp import MLPConnector  # noqa: E402
from src.data.openmic import load_class_map  # noqa: E402
from src.data.prompts import AUDIO_TAG, build_instruction, build_response  # noqa: E402
from src.encoders.factory import build_encoder  # noqa: E402
from src.models.audio_lm import AudioLM  # noqa: E402


def load_audio(path: Path, sr: int) -> torch.Tensor:
    wave, _ = librosa.load(str(path), sr=sr, mono=True)
    return torch.from_numpy(wave).float()


def build_mock_batch(
    tokenizer,
    instruction: str,
    response: str,
    audio_token_id: int,
    max_seq: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (input_ids, attention_mask, labels) for a single sample.
    Labels mask out everything before the assistant response.
    """
    msgs = [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]
    full_text = tokenizer.apply_chat_template(msgs, tokenize=False)
    user_only = tokenizer.apply_chat_template(
        msgs[:1], tokenize=False, add_generation_prompt=True
    )

    full = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=max_seq)
    user_len = tokenizer(user_only, return_tensors="pt").input_ids.shape[1]

    input_ids = full.input_ids[0]
    attn = full.attention_mask[0]
    labels = input_ids.clone()
    labels[:user_len] = -100  # only score assistant span

    audio_pos = (input_ids == audio_token_id).nonzero(as_tuple=False)
    if audio_pos.numel() != 1:
        raise RuntimeError(
            f"expected exactly one <|audio|> in tokenized prompt, got {audio_pos.numel()}.\n"
            f"first 80 tokens: {input_ids[:80].tolist()}"
        )
    return input_ids, attn, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp/m1_panns.yaml")
    ap.add_argument("--audio", default="openmic-2018/audio/000/000046_3840.ogg")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs/base.yaml"),
        OmegaConf.load(args.config),
    )
    print(f"=== AudioLM sanity for {cfg.exp_name} on {args.device} ===")
    device = args.device

    # 1. encoder
    t0 = time.time()
    encoder = build_encoder(cfg, project_root=ROOT)
    print(f"[encoder]  loaded in {time.time() - t0:.1f}s, sr={encoder.sample_rate}, dim={encoder.output_dim}")

    # 2. connector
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
    n_conn = sum(p.numel() for p in connector.parameters())
    print(f"[connector] dim {cfg.encoder.output_dim} -> {cfg.connector.hidden_dim}, "
          f"pool={cfg.connector.get('pool', 'none')}, params={n_conn / 1e6:.1f}M")

    # 3. AudioLM (Qwen + LoRA)
    t0 = time.time()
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
    model.to(device)
    print(f"[audiolm]  loaded LLM + LoRA in {time.time() - t0:.1f}s on {device}")

    summary = model.trainable_param_summary()
    print(f"[trainable] {summary}")
    total_train = sum(summary.values())
    print(f"[trainable] total = {total_train / 1e6:.1f}M parameters")
    assert summary["encoder"] == 0, "encoder must be frozen at M1"
    assert summary["connector"] > 0
    assert summary["lora"] > 0, "LoRA params not trainable"
    assert summary["llm_base"] == 0, (
        f"base LLM should be fully frozen under LoRA, but {summary['llm_base']} params are trainable"
    )

    # 4. mock batch
    cl = load_class_map(ROOT / cfg.data.class_map)
    instruction = build_instruction(cl)
    response = build_response(["voice", "piano"])
    iid, attn, lbl = build_mock_batch(
        model.tokenizer, instruction, response,
        model.audio_token_id, max_seq=int(cfg.training.max_seq_length),
    )
    audio_path = ROOT / args.audio
    wave = load_audio(audio_path, encoder.sample_rate).to(device)
    input_ids = iid.unsqueeze(0).repeat(args.batch, 1).to(device)
    attention_mask = attn.unsqueeze(0).repeat(args.batch, 1).to(device)
    labels = lbl.unsqueeze(0).repeat(args.batch, 1).to(device)
    audio_b = wave.unsqueeze(0).repeat(args.batch, 1).to(device)
    print(f"[batch]    input_ids {tuple(input_ids.shape)}, audio {tuple(audio_b.shape)}")

    # 5. forward
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        audio_waveform=audio_b,
        labels=labels,
    )
    fwd_s = time.time() - t0
    loss = out.loss
    print(f"[forward]  {fwd_s * 1000:.0f}ms, loss={loss.item():.4f}, finite={torch.isfinite(loss).item()}")
    assert torch.isfinite(loss), "loss is NaN/Inf"

    # 6. backward
    t0 = time.time()
    loss.backward()
    bwd_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated(device) / 1e9
    print(f"[backward] {bwd_s * 1000:.0f}ms, peak GPU mem = {peak:.1f} GB")

    # 7. grad-flow assertions
    enc_grads = sum(
        1 for p in encoder.parameters() if p.requires_grad and p.grad is not None
    )
    conn_grads = sum(
        1 for p in connector.parameters() if p.requires_grad and p.grad is not None
    )
    lora_grads = sum(
        1 for n, p in model.llm.named_parameters()
        if p.requires_grad and p.grad is not None and "lora_" in n.lower()
    )
    base_grads = sum(
        1 for n, p in model.llm.named_parameters()
        if p.requires_grad and p.grad is not None and "lora_" not in n.lower()
    )
    print(f"[grad]     encoder={enc_grads}, connector={conn_grads}, lora={lora_grads}, llm_non_lora={base_grads}")
    assert conn_grads > 0, "connector params got NO gradient"
    assert lora_grads > 0, "no LoRA params got gradient"

    print("OK")


if __name__ == "__main__":
    main()
