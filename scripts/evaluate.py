"""Evaluate a trained AudioLM adapter on the OpenMIC test set.

Usage:
    python scripts/evaluate.py \
        --config configs/exp/m1_panns.yaml \
        --adapter outputs/m1_panns_mini/final_adapter \
        --limit 200 --batch 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from src.eval.openmic_eval import evaluate_on_test  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--adapter", required=True,
        help="path to a trained final_adapter dir (with lora/ + connector.pt)",
    )
    ap.add_argument(
        "--output", default=None,
        help="dir to save predictions.json + metrics.json (default: <adapter>/eval)",
    )
    ap.add_argument("--limit", type=int, default=None,
                    help="evaluate on only the first N test samples (for sanity)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs/base.yaml"),
        OmegaConf.load(args.config),
    )
    adapter_dir = Path(args.adapter).resolve()
    output_dir = Path(args.output).resolve() if args.output else adapter_dir / "eval"

    metrics = evaluate_on_test(
        cfg=cfg,
        adapter_dir=adapter_dir,
        project_root=ROOT,
        output_dir=output_dir,
        device=args.device,
        limit=args.limit,
        batch_size=args.batch,
    )

    print()
    print("=" * 64)
    print(f"adapter:       {adapter_dir}")
    print(f"n predictions: {metrics['n_predictions']}")
    print(f"n eval pairs:  {metrics['n_eval_pairs']}  (only annotated pairs counted)")
    print(f"micro F1:      {metrics['micro_f1']:.4f}  "
          f"(P={metrics['micro_precision']:.3f}, R={metrics['micro_recall']:.3f})")
    print(f"macro F1:      {metrics['macro_f1']:.4f}")
    print("-" * 64)
    print(f"{'class':<22s} {'P':>6s} {'R':>6s} {'F1':>6s} {'tp':>5s} {'fp':>5s} {'fn':>5s} {'sup':>5s}")
    for c, m in metrics["per_class"].items():
        print(f"{c:<22s} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} "
              f"{m['tp']:>5d} {m['fp']:>5d} {m['fn']:>5d} {m['support']:>5d}")
    print("=" * 64)
    print(f"saved to: {output_dir}/")


if __name__ == "__main__":
    main()
