"""Convert OpenMIC-2018 labels into instruction-following JSON.

Usage:
    python scripts/prepare_openmic.py [--config configs/base.yaml]

Outputs (under data.prepared_dir from the config):
    train.json   sample_keys with >=1 positive instrument, val carved out
    val.json     5% (data.val_fraction) of train, deterministic via seed
    test.json    all sample_keys from split01_test
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from src.data.openmic import (  # noqa: E402
    audio_path_for,
    load_aggregated_labels,
    load_class_map,
    load_partition,
)
from src.data.prompts import build_instruction, build_response  # noqa: E402


def make_records(
    sample_keys: list[str],
    labels: dict[str, dict[str, dict]],
    class_list: list[str],
    audio_dir: Path,
    instruction: str,
    drop_no_positive: bool,
) -> tuple[list[dict], int]:
    records: list[dict] = []
    dropped = 0
    for sk in sample_keys:
        annot = labels.get(sk, {})
        positives = [c for c in class_list if annot.get(c, {}).get("positive", False)]
        if drop_no_positive and not positives:
            dropped += 1
            continue
        records.append(
            dict(
                sample_key=sk,
                audio_path=str(audio_path_for(sk, audio_dir)),
                annotated_instruments=annot,
                positive_instruments=positives,
                instruction=instruction,
                response=build_response(positives),
            )
        )
    return records, dropped


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--seed", type=int, default=None,
                   help="Override cfg.seed for the train/val carve.")
    args = p.parse_args()

    cfg = OmegaConf.load(args.config)
    seed = args.seed if args.seed is not None else int(cfg.seed)
    rng = random.Random(seed)

    class_map_path = ROOT / cfg.data.class_map
    labels_csv = ROOT / cfg.data.labels_csv
    audio_dir = ROOT / cfg.data.audio_dir
    partition_dir = ROOT / cfg.data.partition_dir
    out_dir = ROOT / cfg.data.prepared_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    class_list = load_class_map(class_map_path)
    print(f"[class-map] {len(class_list)} instruments: {class_list}")

    labels = load_aggregated_labels(
        labels_csv, positive_threshold=float(cfg.data.positive_threshold)
    )
    print(f"[labels] annotated samples: {len(labels)}")

    partition = cfg.data.partition
    train_keys = load_partition(partition_dir / f"{partition}_train.csv")
    test_keys = load_partition(partition_dir / f"{partition}_test.csv")
    print(f"[partition {partition}] train={len(train_keys)}, test={len(test_keys)}")

    instruction = build_instruction(class_list)
    print(f"[instruction] {len(instruction)} chars")

    train_records, dropped_train = make_records(
        train_keys, labels, class_list, audio_dir, instruction, drop_no_positive=True
    )
    test_records, _ = make_records(
        test_keys, labels, class_list, audio_dir, instruction, drop_no_positive=False
    )
    print(f"[train] kept={len(train_records)}  dropped(no-positive)={dropped_train}")
    print(f"[test ] kept={len(test_records)}")

    val_frac = float(cfg.data.val_fraction)
    rng.shuffle(train_records)
    n_val = max(1, int(len(train_records) * val_frac))
    val_records = train_records[:n_val]
    train_records = train_records[n_val:]
    print(f"[val  ] carved {len(val_records)} from train ({val_frac * 100:.1f}%)")

    for name, records in (("train", train_records), ("val", val_records), ("test", test_records)):
        out = out_dir / f"{name}.json"
        with open(out, "w") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        print(f"[write] {out}  ({len(records)} records)")

    cnt = Counter()
    for r in train_records:
        cnt.update(r["positive_instruments"])
    print("\n[train label distribution (positive count, train only)]")
    width = max(len(c) for c in class_list)
    for c in class_list:
        print(f"  {c:<{width}}  {cnt.get(c, 0)}")
    print(f"  {'(total positives)':<{width}}  {sum(cnt.values())}")

    print("\n[sample record]")
    sample = train_records[0]
    preview = {k: (v if k != "instruction" else v[:120] + "...") for k, v in sample.items()}
    print(json.dumps(preview, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
