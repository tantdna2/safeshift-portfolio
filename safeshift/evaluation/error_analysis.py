"""Error-analysis utilities for classified inputs and externally supplied scores."""

from collections import Counter
from itertools import combinations
from math import fsum, log

from safeshift.data.schema import SAFETY_LEVELS
from safeshift.evaluation.sensitivity import weighted_auc

NORMAL = "Level04"


def ratio(numerator, denominator, reason="ZERO_SUPPORT"):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None,
            "status": "DEFINED" if denominator else "UNDEFINED",
            "reason": None if denominator else reason}


def auc(labels, scores, weights=None):
    weights = [1.0] * len(labels) if weights is None else weights
    value = weighted_auc(labels, scores, weights)
    pos = fsum(w for b, w in zip(labels, weights) if b)
    neg = fsum(w for b, w in zip(labels, weights) if not b)
    return {"value": value, "numerator": None if value is None else value * pos * neg,
            "denominator": pos * neg, "positive_n": sum(labels), "negative_n": len(labels) - sum(labels),
            "positive_mass": pos, "negative_mass": neg, "eligible_n": len(labels),
            "status": "DEFINED" if value is not None else "UNDEFINED",
            "reason": None if value is not None else ("EMPTY" if not labels else "ONE_CLASS")}


def kappa(left, right, binary=False):
    if len(left) != len(right) or any(x not in SAFETY_LEVELS for x in left + right):
        raise ValueError("equal canonical vote vectors required")
    labels = [False, True] if binary else list(SAFETY_LEVELS)
    if binary:
        left, right = [x != NORMAL for x in left], [x != NORMAL for x in right]
    n = len(left)
    agreement = ratio(sum(a == b for a, b in zip(left, right)), n, "EMPTY")
    expected = sum(left.count(l) * right.count(l) for l in labels) / n**2 if n else None
    value = None if expected is None or expected == 1 else (agreement["value"] - expected) / (1 - expected)
    return {"value": value, "observed_agreement": agreement, "expected_agreement": expected,
            "matrix": [[sum(a == x and b == y for a, b in zip(left, right)) for y in labels] for x in labels],
            "status": "DEFINED" if value is not None else "UNDEFINED",
            "reason": "EMPTY" if not n else "EXPECTED_AGREEMENT_ONE" if expected == 1 else None,
            "numerator": None if expected is None else agreement["value"] - expected,
            "denominator": None if expected is None else 1 - expected}


def vote_signals(votes):
    if len(votes) < 2 or any(v not in SAFETY_LEVELS for v in votes):
        raise ValueError("at least two canonical votes required")
    def entropy(values, k):
        return -fsum((c / len(values)) * log(c / len(values)) for c in Counter(values).values()) / log(k)
    pairs = list(combinations(votes, 2))
    return {"H4": entropy(votes, 4), "H2": entropy([v != NORMAL for v in votes], 2),
            "D": fsum(abs(SAFETY_LEVELS.index(a) - SAFETY_LEVELS.index(b)) / 3 for a, b in pairs) / len(pairs)}


def risk_coverage(scores, errors, false_safe, anomalies):
    if not len(scores) == len(errors) == len(false_safe) == len(anomalies):
        raise ValueError("equal curve vector lengths required")
    # Reuse strict numeric/boolean validation, without selecting any threshold.
    weighted_auc(errors, scores)
    if any(type(b) is not bool for b in false_safe + anomalies):
        raise ValueError("boolean curve targets required")
    n, support = len(scores), sum(anomalies)
    out = [{"threshold": None, "retained_n": 0, "coverage": 0.0 if n else None,
            "risk4": ratio(0, 0, "EMPTY_RETAINED"), "residual_FS": ratio(0, support),
            "reason": None if n else "EMPTY_PANEL"}]
    ordered = sorted(zip(scores, errors, false_safe))
    k = e = fs = 0
    from itertools import groupby
    for threshold, group in groupby(ordered, key=lambda item: item[0]):
        block = list(group)
        k += len(block)
        e += sum(x[1] for x in block)
        fs += sum(x[2] for x in block)
        out.append({"threshold": threshold, "retained_n": k, "coverage": k / n,
                    "risk4": ratio(e, k), "residual_FS": ratio(fs, support), "reason": None})
    return out
