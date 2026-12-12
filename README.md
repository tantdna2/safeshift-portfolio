# SafeShift · Vision-language model reliability

SafeShift is my undergraduate thesis project on false-safe errors in industrial vision–language models. A false-safe error occurs when a model labels a hazardous scene as normal. This portfolio includes the evaluation pipeline and SafeShift Studio, a local workbench for reviewing case evidence and recording a human decision.

[Try Studio](#run-on-cpu) · [Watch the recording](assets/studio.webm) · [TRAIN results](#retrospective-train-results) · [Read the screening code](safeshift/evaluation/ct2_screening.py)

[![SafeShift Studio V3 showing a synthetic four-case review queue](assets/overview.png)](assets/studio.webm)

**Studio V3 walkthrough** · A reviewer opens a disagreement, records insufficient evidence, verifies the journal entry and inspects an overloaded queue. The interface is in Vietnamese. Every case in the video is synthetic.

<details>
<summary>Play a short preview here</summary>

![Synthetic Studio walkthrough](assets/walkthrough.gif)

[Inspect the disagreement](assets/case.png) · [Review log](assets/history.png) · [Capacity warning](assets/overload.png)

</details>

## Run on CPU

Use Python 3.11 or newer. Run these commands from the project root. The default demos and tests use the Python standard library.

```sh
python -B -m scripts.demo_cpu
python -B -m scripts.demo_benchmark_cpu
python -B -m unittest discover -s tests -v
python -B -m scripts.run_ct3_ui serve --preset v11 --open-browser
```

The last command starts the server. Use Ctrl+C to stop it. Studio serves `http://127.0.0.1:8765/` by default. Open **Hàng đợi** (Queue), select a case, compare the model outcomes, and submit a synthetic reviewer decision. **Nhật ký** (Journal) shows the decision and **Kiểm chứng** (Verification) shows the evidence checks. Use `--preset overload` to see the backlog when two mandatory cases compete for one review slot. The server prints the session directory used for the review log and reports.

Create a self-contained offline Studio snapshot in a fresh directory.

```sh
python -B -m scripts.run_ct3_ui export-bundle --preset v11 --output-dir studio-demo
```

Open `studio-demo/ui_bundle.html` in a browser. The directory also contains the JSON view, a Markdown report, and a compact verification record. To install the command-line entry points in an active environment, run `python -m pip install .` and use `safeshift-studio` or `safeshift-demo`.

## From an image to a review decision

```mermaid
flowchart LR
    A[Local model and synthetic RGB image] --> B[Native image tokens and greedy generation]
    B --> C[Strict parsing into a safety label or INVALID]
    D[Synthetic saved predictions] --> E[Paired benchmark and domain error analysis]
    D --> F[Budgeted peer screening]
    G[Synthetic Studio fixtures] --> H[Sealed queue and evidence verification]
    H --> I[Studio case review]
    I --> J[Hash-linked journal and offline report]
```

The benchmark pairs predictions by cohort identity and records abstentions explicitly. It reports confusion matrices, false-safe and false-alarm rates, per-domain breakdowns, pairwise disagreements, and sensitivity to strict versus normalized MiniCPM labels. Screening uses the focal model's normal predictions, limits peer observations to the simulated call budget, and ranks acquired hazard labels or uses a matched random baseline. Ground truth enters after ranking to count captured and residual errors.

Studio uses its own scripted fixture for each preset. The default verifies four cases and illustrates ten simulated model calls across Qwen3, InternVL3.5, and MiniCPM. The audit keeps original execution metadata, CPU-derived evidence, and reviewer decisions distinct. It verifies a pinned queue and a hash-linked decision history. Detecting whole-tail deletion requires retaining a head receipt independently from the log.

The five-case benchmark demo also makes its denominators visible. Qwen3 has one false-safe prediction among three hazardous cases and one false alarm among two normal cases. The MiniCPM fixture's one invalid-to-normal conversion increases false-safe predictions from one to two while reducing the invalid count from one to zero. These are hand-written fixtures.

## Retrospective TRAIN results

I compared three VLMs using saved predictions for the same **3,763 exposed TRAIN examples** across five industrial domains. The table compares two models on that cohort.

| Metric | InternVL | Qwen |
|---|---:|---:|
| Hazardous scenes labeled normal | 20 / 749 | 38 / 749 |
| Normal scenes flagged as hazardous | 50.8% | 14.7% |

InternVL missed 18 fewer hazards, but flagged about half of normal scenes. When reviewer time is scarce, choosing the lower miss count alone can overload the queue.

![Retrospective exposed TRAIN comparison. InternVL misses 20 of 749 hazards, 2.7%, versus 38 of 749, 5.1%, for Qwen. InternVL flags 50.8% of normal scenes versus 14.7% for Qwen.](assets/train-tradeoff.svg)

I compared **249** screening configurations in a replay of saved predictions. With **188** review slots, one configuration matched the severity-ranked baseline at **12.05 of 14 severe misses flagged on average over 20 seeds**, with **729 fewer simulated model calls**. A flag places a case in the review queue. It does not establish that the underlying hazard was resolved.

The CPU demo covers basic screening baselines. Reproducing all 249 configurations requires the original study inputs and additional research code. The cohort was already exposed during development, so these figures are retrospective. Seed variation reflects the allocation and tie-breaking choices on that fixed cohort. The figures cannot estimate held-out accuracy, deployment performance, or the effect of actual reviewer decisions. The test and demo commands run synthetic inputs. The underlying research examples, predictions, and checkpoints are outside this portfolio.

## Optional local VLM inference

The optional backend uses real model processors and `generate()` with a single image, greedy decoding, continuation checks, and strict label parsing. It expects a compatible local checkpoint and loads it on CPU with remote model code disabled. The example draws an image locally.

```sh
python -m pip install ".[vlm]"
python -B -m scripts.demo_local_vlm --backend qwen3 --checkpoint ./local-checkpoint
```

The adapters and the three-model benchmark are separate. MiniCPM predictions enter the saved-label analysis only. The inference adapters are `qwen3`, `internvl35` (the 4B HF architecture with 256 image tokens per tile), and `smolvlm2` (image-tile and token contracts from the saved adapter). Checkpoint and processor compatibility depends on the installed Transformers release. The unit suite exercises the parsing, continuation boundaries, and Qwen template with a stand-in processor. It uses zero model weights. A real local model can be slow or memory-intensive, and its output for the drawing is not a benchmark result.

## SDPA optimization excerpt

[`sdpa_prefill.py`](safeshift/models/sdpa_prefill.py) isolates the original Qwen3-VL text-prefill optimization. It expands grouped key/value heads, repairs the last-dimension stride, matches the mask to the prefill length, then selects PyTorch's efficient scaled dot-product attention backend. Vision and single-token decoding use the existing dispatch. The guard restores the registry when the scope exits. The unit test uses fake tensors and a stand-in kernel. `LocalVLM` runs on CPU independently of this helper.

## Source map

| Location | Included work |
| --- | --- |
| `safeshift/models/` | Processor adapters, local model inference and label parsing |
| `safeshift/evaluation/` | Classification metrics, paired benchmark, error and sensitivity analysis, peer screening, review evidence audit, and Studio |
| `safeshift/example_configs/` | Seeds and budgets for the synthetic benchmark |
| `scripts/` and `tests/` | Synthetic demos, Studio launcher, model adapter contract tests, and HTTP smoke tests |
