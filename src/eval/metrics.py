"""Multi-label F1 over OpenMIC's *annotated* (sample, instrument) pairs.

OpenMIC labels are partial: only some (sample, instrument) pairs have a
ground-truth annotation. Pairs that are not annotated for a sample are
*unknown* — we ignore them entirely (neither TP/TN/FP/FN). Predicting
an unknown instrument is silently uncounted (matches OpenMIC + most
follow-up papers' protocol).
"""

from __future__ import annotations


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def compute_metrics(predictions: list[dict], class_list: list[str]) -> dict:
    per_class = {c: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for c in class_list}
    n_eval_pairs = 0

    for pred in predictions:
        annotated = pred["annotated_instruments"]
        pred_set = set(pred["pred_instruments"])
        for c in class_list:
            ann = annotated.get(c)
            if ann is None:
                continue
            n_eval_pairs += 1
            true_pos = bool(ann.get("positive", False))
            pred_pos = c in pred_set
            if true_pos:
                per_class[c]["support"] += 1
            if true_pos and pred_pos:
                per_class[c]["tp"] += 1
            elif true_pos and not pred_pos:
                per_class[c]["fn"] += 1
            elif not true_pos and pred_pos:
                per_class[c]["fp"] += 1

    micro_tp = sum(v["tp"] for v in per_class.values())
    micro_fp = sum(v["fp"] for v in per_class.values())
    micro_fn = sum(v["fn"] for v in per_class.values())
    micro_p = _safe_div(micro_tp, micro_tp + micro_fp)
    micro_r = _safe_div(micro_tp, micro_tp + micro_fn)
    micro_f1 = _safe_div(2 * micro_p * micro_r, micro_p + micro_r)

    f1_list: list[float] = []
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
        f1_list.append(f1)
    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0

    return {
        "n_predictions": len(predictions),
        "n_eval_pairs": n_eval_pairs,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "per_class": per_class_metrics,
    }
