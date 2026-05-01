"""Metrics for CMI-Bench instrument tasks.

Two metric families:

* ``compute_nsynth_accuracy`` — top-1 multi-class accuracy. Uses CMI-Bench's
  own substring + mutual-exclusion rule (see CMI ``get_multiclass_acc`` /
  ``normalise``): the gold label string must appear inside the response,
  and no other class string may appear.

* ``compute_mtg_f1`` — multi-label micro/macro F1 against the 40 MTG
  instrument classes. Hard-match: a class is "predicted" iff its
  normalised name appears as a substring in the response.

The proposal explicitly specifies F1 metrics (Sokolova & Lapalme 2009),
so we use hard-match F1 instead of CMI's BERT-embedding ROC-AUC pipeline.
This keeps the comparison directly interpretable against our existing
OpenMIC F1 numbers.
"""

from __future__ import annotations


def normalise(text: str) -> str:
    """CMI-Bench's normaliser (verbatim from third_party/CMI-bench/evaluate.py:29)."""
    if isinstance(text, list):
        text = text[0] if text else ""
    return (
        text.replace("_", "").replace("-", "").replace("#", "♯")
        .replace("'", "").replace(" ", "").replace(".", "").lower()
    )


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


# -------------------- multi-class (NSynth) -------------------- #

def compute_nsynth_accuracy(
    predictions: list[dict],
    class_list: list[str],
) -> dict:
    """CMI-Bench substring + mutual-exclusion accuracy.

    ``predictions`` items must have:
        - ``response``: free-text model output
        - ``gold_labels``: [single label]
    """
    norm_classes = [normalise(c) for c in class_list]
    n = len(predictions)
    correct = 0
    for p in predictions:
        resp = normalise(p["response"])
        gold_norm = normalise(p["gold_labels"][0])
        if gold_norm in resp and all(
            other not in resp for other in norm_classes if other != gold_norm
        ):
            correct += 1
    return {
        "n_predictions": n,
        "accuracy": _safe_div(correct, n),
        "n_correct": correct,
    }


# -------------------- multi-label (MTG) -------------------- #

def predict_labels_substring(response: str, class_list: list[str]) -> list[str]:
    """Multi-label hard-match: every class whose normalised form appears
    as a substring of the (normalised) response is treated as a positive
    prediction.

    Note: this is a *substring* match against a single normalised string.
    It can over-count when one label is a substring of another (e.g.
    ``bass`` ⊂ ``acousticbassguitar``). We sort classes by length descending
    and remove the longer-class span from the response before searching for
    shorter classes, so an occurrence of ``acousticbassguitar`` does not
    also count as ``bass`` / ``guitar``.
    """
    resp = normalise(response)
    found: list[str] = []
    pairs = sorted(
        ((c, normalise(c)) for c in class_list),
        key=lambda x: -len(x[1]),
    )
    consumed = resp
    for orig, norm in pairs:
        if norm and norm in consumed:
            found.append(orig)
            consumed = consumed.replace(norm, " ")
    return found


def compute_mtg_f1(
    predictions: list[dict],
    class_list: list[str],
) -> dict:
    """Multi-label micro/macro F1 over the 40 MTG instrument classes.

    ``predictions`` items must have:
        - ``pred_labels``: list[str] (already extracted)
        - ``gold_labels``: list[str]
    """
    per_class = {c: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for c in class_list}
    cset = set(class_list)
    for p in predictions:
        pred_set = set(p["pred_labels"]) & cset
        gold_set = set(p["gold_labels"]) & cset
        for c in class_list:
            in_gold = c in gold_set
            in_pred = c in pred_set
            if in_gold:
                per_class[c]["support"] += 1
            if in_gold and in_pred:
                per_class[c]["tp"] += 1
            elif in_gold and not in_pred:
                per_class[c]["fn"] += 1
            elif not in_gold and in_pred:
                per_class[c]["fp"] += 1

    micro_tp = sum(v["tp"] for v in per_class.values())
    micro_fp = sum(v["fp"] for v in per_class.values())
    micro_fn = sum(v["fn"] for v in per_class.values())
    micro_p = _safe_div(micro_tp, micro_tp + micro_fp)
    micro_r = _safe_div(micro_tp, micro_tp + micro_fn)
    micro_f1 = _safe_div(2 * micro_p * micro_r, micro_p + micro_r)

    f1_per: list[float] = []
    per_class_metrics: dict[str, dict] = {}
    for c, v in per_class.items():
        p = _safe_div(v["tp"], v["tp"] + v["fp"])
        r = _safe_div(v["tp"], v["tp"] + v["fn"])
        f1 = _safe_div(2 * p * r, p + r)
        per_class_metrics[c] = {
            "precision": p, "recall": r, "f1": f1,
            "tp": v["tp"], "fp": v["fp"], "fn": v["fn"],
            "support": v["support"],
        }
        f1_per.append(f1)
    macro_f1 = sum(f1_per) / len(f1_per) if f1_per else 0.0

    return {
        "n_predictions": len(predictions),
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "per_class": per_class_metrics,
    }
