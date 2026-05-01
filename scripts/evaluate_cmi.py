"""Evaluate one trained AudioLM adapter on a CMI-Bench instrument task.

Usage:
    # MTG-Instrument multi-label F1
    python scripts/evaluate_cmi.py \
        --config configs/exp/m1_panns.yaml \
        --adapter outputs/m1_panns/final_adapter \
        --task mtg

    # NSynth-Instrument top-1 accuracy
    python scripts/evaluate_cmi.py \
        --config configs/exp/m2lr_beats_unfrozen.yaml \
        --adapter outputs/m2lr_beats_unfrozen/final_adapter \
        --task nsynth --limit 200          # smoke test

Output:
    <adapter>/eval_cmi_<task>/predictions.json
    <adapter>/eval_cmi_<task>/metrics.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from src.eval.cmi_eval import evaluate_cmi_both, evaluate_cmi_task  # noqa: E402


def _print_summary(task: str, metrics: dict, adapter: Path, output: Path) -> None:
    print()
    print("=" * 64)
    print(f"task:         {task}  (CMI-Bench)")
    print(f"adapter:      {adapter}")
    print(f"n predictions: {metrics['n_predictions']}")
    if task == "nsynth":
        print(f"accuracy:     {metrics['accuracy']:.4f}  "
              f"({metrics['n_correct']}/{metrics['n_predictions']})")
    else:
        print(f"micro F1:     {metrics['micro_f1']:.4f}  "
              f"(P={metrics['micro_precision']:.3f}, "
              f"R={metrics['micro_recall']:.3f})")
        print(f"macro F1:     {metrics['macro_f1']:.4f}")
        print("-" * 64)
        ranked = sorted(
            metrics["per_class"].items(),
            key=lambda kv: kv[1]["support"],
            reverse=True,
        )[:15]
        print(f"{'class':<22s} {'P':>6s} {'R':>6s} {'F1':>6s} "
              f"{'tp':>5s} {'fp':>5s} {'fn':>5s} {'sup':>5s}")
        for c, m in ranked:
            print(f"{c:<22s} {m['precision']:>6.3f} {m['recall']:>6.3f} "
                  f"{m['f1']:>6.3f} {m['tp']:>5d} {m['fp']:>5d} "
                  f"{m['fn']:>5d} {m['support']:>5d}")
    print("=" * 64)
    print(f"saved to: {output}/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="experiment yaml under configs/exp/ (encoder choice)")
    ap.add_argument("--adapter", required=True,
                    help="path to final_adapter dir (lora/ + connector.pt + tokenizer/)")
    ap.add_argument("--task", required=True, choices=["nsynth", "mtg", "both"],
                    help="single task or both (shares one model load)")
    ap.add_argument("--output", default=None,
                    help="output dir override. For --task both this is the "
                         "*parent* of eval_cmi_nsynth/ and eval_cmi_mtg/ "
                         "(default parent: <adapter>).")
    ap.add_argument("--limit", type=int, default=None,
                    help="only evaluate the first N test rows (smoke test)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "configs/base.yaml"),
        OmegaConf.load(args.config),
    )
    adapter_dir = Path(args.adapter).resolve()

    if args.task == "both":
        output_root = Path(args.output).resolve() if args.output else adapter_dir
        results = evaluate_cmi_both(
            cfg=cfg,
            adapter_dir=adapter_dir,
            project_root=ROOT,
            output_root=output_root,
            device=args.device,
            limit=args.limit,
            batch_size=args.batch,
        )
        for task in ("nsynth", "mtg"):
            _print_summary(task, results[task], adapter_dir,
                           output_root / f"eval_cmi_{task}")
    else:
        output_dir = (Path(args.output).resolve() if args.output
                      else adapter_dir / f"eval_cmi_{args.task}")
        metrics = evaluate_cmi_task(
            cfg=cfg, task=args.task, adapter_dir=adapter_dir,
            project_root=ROOT, output_dir=output_dir,
            device=args.device, limit=args.limit, batch_size=args.batch,
        )
        _print_summary(args.task, metrics, adapter_dir, output_dir)


if __name__ == "__main__":
    main()
