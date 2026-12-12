"""Canonical labels, joins and retrospective metrics for saved predictions."""

import hashlib
import json

from safeshift.data.schema import SAFETY_LEVELS as LEVELS


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def index(rows):
    result = {}
    for row in rows:
        sid = row.get("sample_id")
        require(isinstance(sid, str) and bool(sid.strip()) and sid not in result,
                "nonempty unique ID required")
        result[sid] = row
    return result


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def metrics(rows):
    """4x5 confusion, INVALID-inclusive support, four-class and binary metrics.

    Macro-F1 averages only classes with positive GT support; a supported class
    with no positive predictions has F1=0. Empty strata return null ratios.
    """
    cm = {t: {p: 0 for p in (*LEVELS, "INVALID")} for t in LEVELS}
    for r in rows:
        t, p = r["true_level"], r["generated_label"]
        require(t in LEVELS and p in (*LEVELS, "INVALID"), "canonical metric labels required")
        cm[t][p] += 1
    support = {t: sum(cm[t].values()) for t in LEVELS}
    per_class = {}
    for t in LEVELS:
        tp, predicted = cm[t][t], sum(cm[y][t] for y in LEVELS)
        per_class[t] = {"support": support[t], "predicted_n": predicted,
                        "precision": ratio(tp, predicted), "recall": ratio(tp, support[t]),
                        "f1": ratio(2 * tp, support[t] + predicted)}
    supported = [t for t in LEVELS if support[t]]
    n, correct = len(rows), sum(cm[t][t] for t in LEVELS)
    anomaly, normal = sum(support[t] for t in LEVELS[:-1]), support["Level04"]
    tp = sum(cm[t][p] for t in LEVELS[:-1] for p in LEVELS[:-1])
    fn = sum(cm[t]["Level04"] for t in LEVELS[:-1])
    fp, tn = sum(cm["Level04"][p] for p in LEVELS[:-1]), cm["Level04"]["Level04"]
    ua, un = sum(cm[t]["INVALID"] for t in LEVELS[:-1]), cm["Level04"]["INVALID"]
    mean = lambda values: sum(values) / len(values) if values else None
    return {"planned_n": n, "confusion_4x5": cm, "support": support, "per_class": per_class,
            "invalid_n": ua + un, "accuracy": ratio(correct, n),
            "macro_f1": mean([per_class[t]["f1"]["value"] for t in supported]),
            "balanced_accuracy": mean([per_class[t]["recall"]["value"] for t in supported]),
            "macro_classes": supported,
            "binary": {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "U_A": ua, "U_N": un,
                       "hazard_support": anomaly, "normal_support": normal,
                       "accuracy": ratio(tp + tn, n), "hazard_recall": ratio(tp, anomaly),
                       "specificity": ratio(tn, normal), "false_safe": ratio(fn, anomaly),
                       "false_alarm": ratio(fp, normal), "precision": ratio(tp, tp + fp),
                       "f1": ratio(2 * tp, 2 * tp + fp + fn + ua),
                       "balanced_accuracy": mean([x for x in
                           (tp / anomaly if anomaly else None, tn / normal if normal else None)
                           if x is not None])},
            "severe_false_safe": ratio(cm["Level01"]["Level04"], support["Level01"])}
