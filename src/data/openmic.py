"""OpenMIC-2018 dataset utilities.

OpenMIC labels are *partial*: only a subset of (sample, instrument) pairs
are annotated. Pairs not in the aggregated-labels CSV are unknown — they
must NOT be treated as negatives during evaluation.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


def load_class_map(path: str | Path) -> list[str]:
    """Return instruments ordered by their class index (0..19)."""
    with open(path) as f:
        m = json.load(f)
    return [name for name, _ in sorted(m.items(), key=lambda kv: kv[1])]


def load_aggregated_labels(
    path: str | Path,
    positive_threshold: float = 0.5,
) -> dict[str, dict[str, dict]]:
    """sample_key -> instrument -> {'relevance': float, 'positive': bool}.

    Only annotated (sample, instrument) pairs appear in the result.
    """
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            sk = row["sample_key"]
            instr = row["instrument"]
            rel = float(row["relevance"])
            out[sk][instr] = {
                "relevance": rel,
                "positive": rel >= positive_threshold,
            }
    return dict(out)


def load_partition(path: str | Path) -> list[str]:
    """Read a split01_*.csv file (one sample_key per line, no header)."""
    keys: list[str] = []
    with open(path) as f:
        for line in f:
            sk = line.strip()
            if sk:
                keys.append(sk)
    return keys


def audio_path_for(sample_key: str, audio_dir: str | Path) -> Path:
    """audio/<first 3 chars of sample_key>/<sample_key>.ogg"""
    return Path(audio_dir) / sample_key[:3] / f"{sample_key}.ogg"
