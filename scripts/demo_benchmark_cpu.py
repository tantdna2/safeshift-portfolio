"""Run paired error analysis and budgeted screening on invented saved labels."""

from importlib.resources import files
import json

from safeshift.evaluation.ct2_screening import screen
from safeshift.evaluation.full_train_benchmark import PRODUCTS, SCHEMA, compare


def benchmark_fixture():
    truth = ("Level01", "Level02", "Level03", "Level04", "Level04")
    rows = [{"sample_id": f"fixture-{i}", "split": "TRAIN", "image_sha256": f"{min(i, 4):064x}",
             "true_level": level, "domain": "east" if i < 4 else "west"}
            for i, level in enumerate(truth, 1)]
    predictions = {
        "qwen3": ("Level02", "Level02", "Level04", "Level01", "Level04"),
        "internvl35": ("Level01", "Level04", "Level03", "Level04", "Level02"),
        "minicpm": ("Level04", "Level02", "Level04", "Level04", "Level04"),
    }
    config = {"schema": SCHEMA, "planned_n": 5, "release": {"result_status": "SYNTHETIC_ONLY"}, "products": {}}
    products = {}
    for i, key in enumerate(PRODUCTS, 1):
        seal = f"{i:064x}"
        config["products"][key] = {"id": key, "source_seal_sha256": seal, "score_limit": "FIXTURE"}
        samples = []
        for j, (row, prediction) in enumerate(zip(rows, predictions[key], strict=True)):
            sample = {**row, "source_id": "run-1", "status": "SUCCESS", "generated_label": prediction}
            if key == "minicpm":
                sample["original_status"] = "INVALID" if j == 0 else "SUCCESS"
                sample["original_label"] = None if j == 0 else prediction
            samples.append(sample)
        products[key] = {"schema": f"{SCHEMA}-product", "product_id": key, "source_seal_sha256": seal,
                         "sources": {"run-1": {"run_id": "fixture-run", "attempt_id": "fixture-attempt",
                                               "model_id": key, "revision": "fixture-revision",
                                               "config_sha256": "a" * 64, "artifact_sha256": "b" * 64}},
                         "samples": samples[::-1]}
    return {"schema": f"{SCHEMA}-cohort", "samples": rows}, products, config


def build_report():
    cohort, products, config = benchmark_fixture()
    settings = files("safeshift").joinpath("example_configs", "synthetic_benchmark.json")
    options = json.loads(settings.read_text(encoding="utf-8"))
    benchmark = compare(cohort, products, config, mini_conversion_n=options["mini_conversion_n"])
    screening = screen(cohort, products, config, **options)
    benchmark["cohort_role"] = "SYNTHETIC_ONLY"
    screening["result_status"] = "SYNTHETIC_ONLY"
    return {"data_scope": "SYNTHETIC_ONLY", "benchmark": benchmark, "screening": screening}


def main():
    print(json.dumps(build_report(), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
