"""Sanity test: each encoder loads its ckpt and produces (B, T, D) features
on a real OpenMIC clip.

Usage:
    python scripts/test_encoders.py                       # all 3 encoders
    python scripts/test_encoders.py --config configs/exp/m1_beats.yaml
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

from src.encoders.factory import build_encoder  # noqa: E402


def load_audio(path: Path, target_sr: int) -> torch.Tensor:
    """Load mono audio at target_sr; returns (T,) float32."""
    wave, _ = librosa.load(str(path), sr=target_sr, mono=True)
    return torch.from_numpy(wave).float()


def test_one(cfg_path: Path, audio_path: Path, device: str) -> None:
    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs/base.yaml"),
        OmegaConf.load(cfg_path),
    )
    name = cfg.encoder.name
    print(f"\n========== {name} ==========")
    print(f"  ckpt:    {cfg.encoder.ckpt}")
    print(f"  declared sr={cfg.encoder.sample_rate}  dim={cfg.encoder.output_dim}  freeze={cfg.encoder.freeze}")

    t0 = time.time()
    encoder = build_encoder(cfg, project_root=ROOT)
    encoder.to(device)
    load_s = time.time() - t0
    n_params = sum(p.numel() for p in encoder.parameters())
    n_train = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"  loaded in {load_s:.1f}s on {device}")
    print(f"  encoder.sample_rate={encoder.sample_rate}  encoder.output_dim={encoder.output_dim}")
    print(f"  params: total={n_params / 1e6:.1f}M  trainable={n_train / 1e6:.1f}M")

    wave = load_audio(audio_path, encoder.sample_rate).to(device)
    expected_T = encoder.sample_rate * 10
    print(f"  audio:   {tuple(wave.shape)}  (10s expected ≈ {expected_T})")

    wave_b = wave.unsqueeze(0).repeat(2, 1)  # batch 2 to exercise batching
    t1 = time.time()
    with torch.no_grad():
        feat = encoder(wave_b)
    fwd_s = time.time() - t1
    print(f"  forward: {fwd_s * 1000:.0f}ms  output={tuple(feat.shape)}  dtype={feat.dtype}")

    assert feat.dim() == 3, f"expected (B, T, D), got {feat.shape}"
    assert feat.shape[0] == 2, f"batch dim mismatch: {feat.shape}"
    assert feat.shape[2] == encoder.output_dim, (
        f"output_dim mismatch: feat dim={feat.shape[2]} vs declared={encoder.output_dim}"
    )
    finite = torch.isfinite(feat).all().item()
    print(f"  finite={finite}  mean={feat.mean().item():+.3f}  std={feat.std().item():.3f}")
    assert finite, "NaN/Inf in encoder output"
    print(f"  OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--audio", type=str, default="openmic-2018/audio/000/000046_3840.ogg")
    ap.add_argument("--device", type=str, default="cuda:1")
    args = ap.parse_args()

    audio_path = ROOT / args.audio
    assert audio_path.exists(), f"missing audio: {audio_path}"

    if args.config is not None:
        configs = [Path(args.config)]
    else:
        configs = sorted((ROOT / "configs/exp").glob("m1_*.yaml"))

    print(f"Project root: {ROOT}")
    print(f"Testing {len(configs)} encoder(s) on {audio_path.name}, device={args.device}")
    for c in configs:
        test_one(c, audio_path, device=args.device)
    print("\nAll encoders OK.")


if __name__ == "__main__":
    main()
