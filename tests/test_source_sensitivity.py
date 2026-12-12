"""Synthetic weighted AUROC and grouped sensitivity tests."""

import copy
import itertools
import json
import unittest
from collections import Counter

from safeshift.evaluation.sensitivity import (
    components, evaluate, join_reports, summarize_groups, weighted_auc,
)

def fixture():
    meta, reports = [], {"a": [], "b": []}
    for i, label in enumerate(("Level01", "Level01", "Level04", "Level04")):
        sid = f"synthetic-{i}"
        meta.append({"sample_id": sid, "safety_level": label, "split": "train",
                     "folder_domain": "synthetic-domain", "byte_sha256": str(i // 2),
                     "pixel_sha256": str(i // 2), "point_id": str(i), "source_family": str(i // 2)})
        for model, score in (("a", (4, 1, 2, 0)[i]), ("b", (2, 1, 3, 0)[i])):
            reports[model].append({"sample_id": sid, "true_level": label,
                                   "domain": "synthetic-domain", "status": "SUCCESS",
                                   "generated_label": "Level01", "pa3_score": str(score)})
    audit = {"audit_complete": True, "exit_code": 0, "max_hamming": 8,
             "samples": meta, "near_pair_evidence": []}
    return audit, reports


class AucTests(unittest.TestCase):
    def test_weighted_rank_matches_independent_pairwise_oracle(self):
        labels = [True, False, True, False]
        weights = [0.5, 1, 0.25, 0.5]
        for scores in itertools.product((0, 1, 2), repeat=4):
            numerator = denominator = 0
            for i in (0, 2):
                for j in (1, 3):
                    mass = weights[i] * weights[j]
                    denominator += mass
                    numerator += mass * ((scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j]))
            self.assertAlmostEqual(weighted_auc(labels, scores, weights), numerator / denominator)

    def test_ties_direction_undefined_and_extreme_finite_scores(self):
        self.assertEqual(weighted_auc([True, False], [1, 1]), 0.5)
        self.assertEqual(weighted_auc([True, False], [-1e300, 1e300]), 0)
        self.assertEqual(weighted_auc([True, False], [1e300, -1e300]), 1)
        for labels, scores in (([], []), ([True], [1]), ([False, False], [1, 2])):
            self.assertIsNone(weighted_auc(labels, scores))

    def test_invalid_vectors_fail(self):
        cases = [([True], [], None), ([1, 0], [1, 2], None),
                 ([True, False], [float("nan"), 1], None),
                 ([True, False], [float("inf"), 1], None),
                 ([True, False], [1, 2], [1, 0]),
                 ([True, False], [1, 2], [1, -1]),
                 ([True, False], [1, 2], [1, float("inf")]),
                 ([True, False], [True, 2], None)]
        for labels, scores, weights in cases:
            with self.subTest(labels=labels, scores=scores, weights=weights), self.assertRaises(ValueError):
                weighted_auc(labels, scores, weights)


class CohortTests(unittest.TestCase):
    def test_reordered_exact_join(self):
        audit, reports = fixture()
        reports["a"].reverse()
        meta, models = join_reports(audit["samples"], reports)
        self.assertEqual(set(meta), set(models["a"]))
        self.assertEqual(len(meta), 4)

    def test_rejects_duplicate_missing_extra_labels_domains_status_and_nonfinite(self):
        audit, original = fixture()
        mutations = [lambda r: r.append(r[0]), lambda r: r.pop(),
                     lambda r: r[0].update(sample_id="wrong-id"),
                     lambda r: r[0].update(true_level="Level04"),
                     lambda r: r[0].update(domain="wrong-domain"),
                     lambda r: r[0].update(status="NOT_ATTEMPTED"),
                     lambda r: r[0].update(generated_label="INVALID"),
                     lambda r: r[0].update(pa3_score="nan"),
                     lambda r: r[0].update(pa3_score="inf"),
                     lambda r: r[0].update(true_binary_label="Normal"),
                     lambda r: r[0].update(persisted="False"),
                     lambda r: r[0].update(pa3_score=True)]
        for mutate in mutations:
            reports = copy.deepcopy(original)
            mutate(reports["a"])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                join_reports(audit["samples"], reports)
        for change in ("duplicate", "test", "bad-label", "empty"):
            samples = copy.deepcopy(audit["samples"])
            if change == "duplicate":
                samples.append(samples[0])
            elif change == "test":
                samples[0]["split"] = "test"
            elif change == "bad-label":
                samples[0]["safety_level"] = "unknown"
            else:
                samples = []
            with self.subTest(change=change), self.assertRaises(ValueError):
                join_reports(samples, original)

    def test_transitive_components_order_and_edge_validation(self):
        ids, edges = ["d", "b", "a", "c"], [("a", "b"), ("b", "c")]
        expected = {"a": "a", "b": "a", "c": "a", "d": "d"}
        self.assertEqual(components(ids, edges), expected)
        self.assertEqual(components(reversed(ids), reversed(edges)), expected)
        for invalid in ([("a", "missing")], [("a", "a")]):
            with self.assertRaises(ValueError):
                components(ids, invalid)
        with self.assertRaises(ValueError):
            components(["a", "a"], [])

    def test_single_class_groups_do_not_make_global_auc_undefined(self):
        audit, reports = fixture()
        meta, models = join_reports(audit["samples"], reports)
        mapping = components(meta, [("synthetic-0", "synthetic-1"), ("synthetic-2", "synthetic-3")])
        result = evaluate(meta, models, mapping)
        self.assertEqual(result["group_summary"]["within_group_auc_undefined_n"], 2)
        self.assertEqual(result["strata"]["ALL"]["auroc"]["a"], 0.75)
        self.assertEqual(result["strata"]["ALL"]["anomaly_mass"], 1)
        self.assertEqual(result["strata"]["ALL"]["normal_mass"], 1)
        self.assertEqual(result["strata"]["ALL"]["gaps"]["b_minus_a"], -0.25)

    def test_mixed_group_retains_labels_and_weights_change_estimand(self):
        audit, reports = fixture()
        meta, models = join_reports(audit["samples"], reports)
        mapping = components(meta, [("synthetic-0", "synthetic-2"), ("synthetic-2", "synthetic-3")])
        result = evaluate(meta, models, mapping)
        self.assertEqual(result["group_summary"]["mixed"], 1)
        self.assertAlmostEqual(result["strata"]["ALL"]["anomaly_mass"], 4 / 3)
        self.assertEqual(result["strata"]["ALL"]["anomaly_n"], 2)
        self.assertAlmostEqual(result["strata"]["ALL"]["auroc"]["a"], 0.625)
        with self.assertRaises(ValueError):
            summarize_groups(meta, {})

    def test_representatives_do_not_optimize_scores_or_labels(self):
        audit, reports = fixture()
        meta, models = join_reports(audit["samples"], reports)
        mapping = components(meta, [("synthetic-0", "synthetic-1")])
        first, last = [evaluate(meta, models, mapping, p)["strata"]["ALL"] for p in ("first", "last")]
        self.assertEqual(first["n_images"], 3)
        self.assertEqual(first["auroc"]["a"], 1)
        self.assertEqual(last["auroc"]["a"], 0.5)

    def test_domain_weights_preserved_and_single_class_domain_is_null(self):
        audit, reports = fixture()
        for r in audit["samples"]:
            r["folder_domain"] = "positive" if r["safety_level"] != "Level04" else "negative"
        for rows in reports.values():
            for r in rows:
                r["domain"] = "positive" if r["true_level"] != "Level04" else "negative"
        meta, models = join_reports(audit["samples"], reports)
        result = evaluate(meta, models, components(meta, [("synthetic-0", "synthetic-2")]))
        self.assertEqual(result["strata"]["positive"]["anomaly_mass"], 1.5)
        self.assertIsNone(result["strata"]["positive"]["auroc"]["a"])
        self.assertIsNone(result["strata"]["positive"]["gaps"]["b_minus_a"])
        json.dumps(result, allow_nan=False)
