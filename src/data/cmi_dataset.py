"""CMI-Bench instrument-task dataset adapter.

Reads CMI-Bench's released JSONL annotation files (one task per file) and
emits per-sample records aligned to our evaluator's contract. Two tasks are
supported:

  * ``nsynth``  — NSynth-Instrument: 10-class single-label (multi-class).
  * ``mtg``     — MTG-Jamendo Instrument: 40-class multi-label.

JSONL audio paths are rooted at the CMI-bench repo tree
(``data/NSynth/...``, ``data/MTG/...``); we rebase them under our
``data/cmi/`` mirror, with a ``.low.mp3`` → ``.flac`` extension swap for MTG
since we re-encoded those clips to 16 kHz mono FLAC.

Only rows with ``split == ["test"]`` are returned.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# CMI's "instrument_set" — copied verbatim from third_party/CMI-bench/evaluate.py
# (line 647). The MTG-Instrument label space is exactly these 40 tags.
MTG_INSTRUMENT_CLASSES: tuple[str, ...] = (
    "accordion", "acousticbassguitar", "acousticguitar", "bass", "beat",
    "bell", "bongo", "brass", "cello", "clarinet", "classicalguitar",
    "computer", "doublebass", "drummachine", "drums", "electricguitar",
    "electricpiano", "flute", "guitar", "harmonica", "harp", "horn",
    "keyboard", "oboe", "orchestra", "organ", "pad", "percussion", "piano",
    "pipeorgan", "rhodes", "sampler", "saxophone", "strings", "synthesizer",
    "trombone", "trumpet", "viola", "violin", "voice",
)

# NSynth-Instrument label space (10 classes). Pulled from the CMI jsonl —
# every test row's `output` is one of these.
NSYNTH_INSTRUMENT_CLASSES: tuple[str, ...] = (
    "bass", "brass", "flute", "guitar", "keyboard",
    "mallet", "organ", "reed", "string", "vocal",
)


@dataclass
class CMIRecord:
    """Per-sample evaluation record returned by ``load_cmi_records``.

    Fields:
        sample_key: stable identifier (e.g. ``mtg/4887``, ``nsynth/bass_xx``)
        audio_path: absolute path on disk
        instruction: CMI-Bench's per-row instruction (verbatim ``instruction``
            field), with no audio placeholder appended yet.
        gold_text: original gold ``output`` field (for logging)
        gold_labels: list of label strings (1 element for nsynth, 1+ for mtg)
        task: "nsynth" or "mtg"
    """
    sample_key: str
    audio_path: str
    instruction: str
    gold_text: str
    gold_labels: list[str]
    task: str


def _rebase_nsynth(jsonl_path: str, project_root: Path) -> Path:
    # jsonl path: data/NSynth/nsynth-test/audio/<basename>.wav
    fname = jsonl_path.split("/")[-1]
    return project_root / "data/cmi/NSynth/nsynth-test/audio" / fname


def _rebase_mtg(jsonl_path: str, project_root: Path) -> Path:
    # jsonl path: data/MTG/audio-low/<XX>/<trackid>.low.mp3
    parts = jsonl_path.split("/")
    bucket = parts[-2]
    track = parts[-1].split(".")[0]
    return project_root / "data/cmi/MTG/audio-low" / bucket / f"{track}.flac"


def load_cmi_records(
    task: str,
    project_root: str | Path,
    limit: int | None = None,
) -> list[CMIRecord]:
    """Load test-split records from a CMI-Bench instrument-task JSONL.

    Args:
        task: "nsynth" | "mtg"
        project_root: project root (the CMI jsonl + audio dirs are resolved
            relative to this, under ``data/cmi/...``).
        limit: optional cap (debug / smoke tests).
    """
    project_root = Path(project_root)
    if task == "nsynth":
        jsonl = project_root / "data/cmi/NSynth/CMI_Nsynth_instrument.jsonl"
        rebase = _rebase_nsynth
    elif task == "mtg":
        jsonl = project_root / "data/cmi/MTG/CMI_MTG_instrument.jsonl"
        rebase = _rebase_mtg
    else:
        raise ValueError(f"unknown task {task!r}; choose nsynth | mtg")

    records: list[CMIRecord] = []
    with jsonl.open() as f:
        for ln in f:
            d = json.loads(ln)
            if d.get("split") != ["test"]:
                continue
            rel = d["audio_path"][0]
            audio_path = rebase(rel, project_root)
            if not audio_path.exists():
                raise FileNotFoundError(
                    f"missing audio for {task}: {rel} → {audio_path}"
                )
            gold = d["output"].strip()
            if task == "nsynth":
                labels = [gold]
                key = f"nsynth/{audio_path.stem}"
            else:
                labels = [t.strip() for t in gold.split(",") if t.strip()]
                key = f"mtg/{audio_path.stem}"
            records.append(CMIRecord(
                sample_key=key,
                audio_path=str(audio_path),
                instruction=d["instruction"],
                gold_text=gold,
                gold_labels=labels,
                task=task,
            ))
    if limit is not None:
        records = records[:limit]
    return records


def class_list_for(task: str) -> list[str]:
    if task == "nsynth":
        return list(NSYNTH_INSTRUMENT_CLASSES)
    if task == "mtg":
        return list(MTG_INSTRUMENT_CLASSES)
    raise ValueError(f"unknown task {task!r}")
