"""Synthetic oracles for the extension. No real records or labels are loaded."""

import unittest

from safeshift.evaluation.full_train_benchmark import PRODUCTS, SCHEMA, compare


from scripts.demo_benchmark_cpu import benchmark_fixture as fixture


class BenchmarkTest(unittest.TestCase):
    def test_hand_counts_pairing_and_invalid(self):
        cohort, products, config = fixture()
        p = compare(cohort, products, config, mini_conversion_n=1)
        self.assertEqual((p["planned_n"], p["distinct_image_sha256_n"], p["duplicate_content_groups"]), (5, 4, 1))
        qwen = p["models"]["qwen3"]["overall"]
        self.assertEqual(qwen["accuracy"]["value"], 2 / 5)
        self.assertAlmostEqual(qwen["macro_f1"], (0 + 2 / 3 + 0 + 1 / 2) / 4)
        self.assertEqual(qwen["balanced_accuracy"], (0 + 1 + 0 + 1 / 2) / 4)
        self.assertEqual(qwen["binary"]["hazard_recall"]["value"], 2 / 3)
        self.assertEqual(qwen["binary"]["precision"]["value"], 2 / 3)
        self.assertEqual(qwen["binary"]["f1"]["value"], 2 / 3)
        self.assertEqual(qwen["binary"]["fnr"]["value"], 1 / 3)
        self.assertEqual(qwen["binary"]["fpr"]["value"], 1 / 2)
        strict = p["models"]["minicpm_c1"]["overall"]
        normalized = p["models"]["minicpm"]["overall"]
        self.assertEqual((strict["binary"]["U_A"], strict["valid_label_rate"]["value"]), (1, .8))
        self.assertEqual(strict["severe_false_safe"]["value"], 0)
        self.assertEqual(normalized["severe_false_safe"]["value"], 1)
        self.assertEqual(strict["binary"]["hazard_recall"], normalized["binary"]["hazard_recall"])
        self.assertIsNone(p["models"]["qwen3"]["by_domain"]["west"]["binary"]["fnr"]["value"])
        self.assertEqual(p["models"]["qwen3"]["worst_domain"]["false_safe"]["domains"], ["east"])
        pair = p["paired"]["qwen3|internvl35"]["four_level"]
        self.assertEqual([pair[x] for x in ("both_correct", "both_wrong", "left_only_correct",
                                           "right_only_correct")], [0, 0, 2, 3])
        self.assertEqual(pair["label_disagreement"]["value"], 1)
        self.assertEqual(p["paired"]["qwen3|internvl35"]["binary"]["both_correct"], 1)
        safety = p["paired"]["qwen3|internvl35"]["hazard_false_safe"]
        self.assertEqual(safety["support_n"], 3)
        self.assertEqual([safety[key]["numerator"] for key in
                          ("both_false_safe", "left_only_false_safe",
                           "right_only_false_safe", "neither_false_safe")], [0, 1, 1, 1])
        severe = p["paired"]["qwen3|internvl35"]["level01_false_safe"]
        self.assertEqual(severe["neither_false_safe"]["value"], 1)
        west = p["paired"]["qwen3|internvl35"]["by_domain"]["west"]["hazard_false_safe"]
        self.assertIsNone(west["both_false_safe"]["value"])
        self.assertEqual(p["paired"]["minicpm_c1|minicpm"]["four_level"]["label_disagreement"]["denominator"], 4)
        self.assertNotIn("hazard_false_safe", p["paired"]["minicpm_c1|minicpm"])
        self.assertEqual(sum(r["n"] for r in p["four_level_error_patterns"]), 5)
        self.assertTrue(all(r["AUROC"] is None for r in p["scores"].values()))

    def test_keeps_locked_gt_in_duplicate_images(self):
        cohort, products, config = fixture()
        cohort["samples"][-1]["true_level"] = "Level02"
        for product in products.values():
            product["samples"][0]["true_level"] = "Level02"
        result = compare(cohort, products, config, mini_conversion_n=1)
        self.assertEqual(result["duplicate_groups_with_conflicting_gt"], 1)
        self.assertEqual(result["models"]["qwen3"]["overall"]["support"]["Level02"], 2)

    def test_normalization_transitions_use_fixed_support(self):
        cohort, products, config = fixture()
        normal = products["minicpm"]["samples"][0]
        normal.update(original_status="INVALID", original_label=None)
        impact = compare(cohort, products, config, mini_conversion_n=2)["minicpm_normalization_impact"]
        overall = impact["overall"]
        self.assertEqual(overall["converted_by_true_level"],
                         {"Level01": 1, "Level02": 0, "Level03": 0, "Level04": 1})
        self.assertEqual((overall["strict_c1_invalid_n"], overall["normalized_invalid_n"]), (2, 0))
        self.assertEqual(overall["normal_invalid_to_true_negative_n"], 1)
        self.assertEqual(overall["hazard_invalid_to_false_safe_n"], 1)
        endpoints = overall["endpoints"]
        for metric, numerator, denominator in (("accuracy", 1, 5), ("valid_label_rate", 2, 5),
                                               ("hazard_false_safe", 1, 3), ("level01_false_safe", 1, 1),
                                               ("hazard_missed_or_invalid", 0, 3)):
            self.assertEqual(endpoints[metric]["change"],
                             {"numerator": numerator, "denominator": denominator,
                              "value": numerator / denominator})
        empty = impact["by_domain"]["west"]["endpoints"]["hazard_false_safe"]["change"]
        self.assertEqual(empty, {"numerator": 0, "denominator": 0, "value": None})

    def test_rejects_mismatched_identity_provenance_and_lineage(self):
        for field, value in (("sample_id", "unexpected"), ("split", "TEST"), ("image_sha256", "f" * 64),
                             ("true_level", "Level01"), ("domain", "other"),
                             ("source_id", "missing"), ("generated_label", "INVALID"),
                             ("status", "NOT_ATTEMPTED")):
            with self.subTest(field=field):
                c, p, config = fixture()
                p["qwen3"]["samples"][0][field] = value
                with self.assertRaises(ValueError):
                    compare(c, p, config, mini_conversion_n=1)
        for field, value in (("config_sha256", "invalid"), ("revision", ""), ("artifact_sha256", None)):
            c, p, config = fixture()
            p["internvl35"]["sources"]["run-1"][field] = value
            with self.assertRaises(ValueError):
                compare(c, p, config, mini_conversion_n=1)
        c, p, config = fixture()
        with self.assertRaisesRegex(ValueError, "conversion count"):
            compare(c, p, config, mini_conversion_n=2)
        p["minicpm"]["samples"][0]["original_label"] = "Level02"
        with self.assertRaisesRegex(ValueError, "mapping"):
            compare(c, p, config, mini_conversion_n=1)
