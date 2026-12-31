# Hand off a verified classifier to Imagine

For text-generation checkpoints, this repository verifies the GGUF export and supplies Imagine’s model and request contract. The Imagine repositories own deployment, traffic, rollback and browser release. The October 22 and 26 records show which evidence came from each stage. [Imagine rollout history](history/003-imagine-rollout.md)

The [K–12 release](history/artifacts/2026-12-13-k12-baseline.md) uses a language adapter and a classification head. Use [multilabel predict](commands.md#multilabel-prediction-and-diagnostics) to check the native pair. The [matched comparison](history/artifacts/2026-12-13-k12-gguf-validation.md) and [head-aware release guide](huggingface-gguf-release.md#k12-classifier-with-a-separate-head) cover K–12. The October text-generation workflow remains available for earlier models.

## Serve K–12 to Imagine

Start with Python 3.12, a complete copy of the K–12 Hub revision and llama.cpp at `0faee5004297c3bcfa40b7bf11750127b8c1fd7d`. Follow the [container instructions](../containers/gcp-gguf-inference/k12.md) to verify a curated directory or build the L4 image. For local inference, use the same release files and point the wrapper at the matching binary.

```sh
uv sync --locked --group training --group inference-benchmark --group serving
uv run --no-sync hf download christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF \
  --revision 279e5f24ec21065a4fbbba9605bd339c0029062e --local-dir ./edugraph-gguf
uv run --no-sync python -m edugraph_classify.imagine_predictor \
  --model-directory ./edugraph-gguf --binary ./llama.cpp/build/bin/llama-server --port 18623
```

The [wrapper](../src/edugraph_classify/imagine_predictor.py) listens on loopback by default. It owns one persistent llama.cpp process with a 4,096-token context, microbatch 512 and one slot. `GET /health` checks that process. The Imagine server profile `qwen38_gguf_k12_v1` sends one bounded RGB PNG, the pinned user prompt and closed schema to `POST /v1/chat/completions`. The classifier renders the JPEG once. A successful response has one assistant message, `finish_reason=stop`, zero completion tokens and a JSON string with `areas`, `scopes` and `abilities` arrays. Concurrent inference receives HTTP 503 for retry.

Imagine keeps every label at or above the pinned threshold (0.5 for K–12). If `areas` or `abilities` is empty, the wrapper adds the highest-scoring eligible label in that dimension, even at zero. It checks each dimension independently and breaks ties by taking the first label in the pinned head order. Scopes may stay empty. The wrapper logs the affected dimensions at INFO level without exposing scores or fallback flags in the API.

The fallback uses the scores from the same inference pass. `predict_record` retains the full probabilities and original thresholded text. Use those records for model comparisons. When evaluating Imagine responses, keep the served labels separately and check examples with empty areas and empty abilities alongside the release smoke images.

Point the local Imagine backend at `http://127.0.0.1:18623/v1/chat/completions`, select `edugraph_v040` and start it on port 18624. Use the public `example.json` to verify the Grade 7 image hash. Run the K–12 web smoke against that backend and check all returned URIs in the matching ontology.

On the target GPU, compare the raw outputs for both the Grade 7 question and worked geometry solution with the pinned references. Investigate any differences by label and report their effect under the [evaluation rules](evaluation.md). Keep the original predictions alongside the assessed sets. Record cold startup, sampled GPU memory and a bounded pair of overlapping uploads. The [December release](history/artifacts/2026-12-28-imagine-k12-rollout.md) illustrates the difference between concurrent client requests and a single inference slot.

## Local K–12 GGUF comparison

Start with a clean copy of the native release. Verify every file against the [publication receipt](../experiments/hf-multilabel-publication-qwen38-27b-k12-v1.json). Cache the exact BF16 base revision from `manifest.json` in advance. Use the training and inference-benchmark dependency groups and the [pinned llama.cpp build](../containers/runpod-inference-benchmark/Dockerfile) with a converter, quantizer and server. Allow space for the base, merged shards, BF16 GGUF, Q4_K_M GGUF and vision projector together.

```python
import json
from pathlib import Path
from edugraph_classify.gguf_export import export_multilabel_gguf, file_sha256
from edugraph_classify.multilabel_gguf import gguf_predictor

source = Path("artifacts/hf-k12-multilabel-v1")
receipt = json.loads(Path("experiments/hf-multilabel-publication-qwen38-27b-k12-v1.json").read_bytes())
for name, entry in receipt["files"].items():
    path = source / name
    if path.stat().st_size != entry["size"] or file_sha256(path) != entry["sha256"]:
        raise ValueError(f"Release file differs: {name}")

llama = Path("/opt/llama.cpp")
candidate = Path("artifacts/k12-gguf-candidate")
export_multilabel_gguf(source, candidate, llama_dir=llama)
for precision in ("BF16", "Q4_K_M"):
    with gguf_predictor(candidate, precision=precision, binary=llama / "build/bin/llama-server",
                        log_path=Path(f"reports/k12-{precision}.log")) as model:
        record = model.predict_record(Path("task.png").read_bytes())
        print(precision, record["text"])
```

The export merges LoRA once and keeps the FP32 head, label order, native processor and policy under `source/`. The comparison verifies the chosen weights and controls against `export.json`, starts a loopback-only server, and requests an unnormalized final prompt-token vector. The native renderer supplies the prompt and JPEG. The client decodes and resizes the JPEG with the pinned processor, then sends those RGB pixels losslessly. The head applies the original bias, sigmoid and threshold across the entire vocabulary. Save each full prediction record with its validation ID and image digest for [paired evaluation](evaluation.md). Keep the export marked unvalidated until that comparison and the application smoke test have been reviewed.

The following steps describe the text-generation release workflow used for K–6.

## 1. Select and verify the training export

Start from a completed Runpod training model bundle and its original prepared manifest. Verify the bundle SHA-256, byte length, selected epoch, base-model revision, dataset release and revision, ontology snapshot, code commit, prompt, schema, processor, and `uv.lock`. The selected NF4-plus-adapter result is a **training configuration**, not the score of a merged or GGUF export. The [A40 run record](history/artifacts/2026-10-03-runpod-a40-training.md) identifies the selected epoch and its original validation and separate final-assessment reports.

Preserve the atomic-task split. Use the same held-out validation image IDs, bytes, gold labels, rendering, prompt, schema, and ontology for each later diagnostic. Do not use the final-assessment cohort to tune export or serving choices. The evaluation contract is `edugraph_classify.evaluation.evaluate`: exact-set match is primary, with explicit and canonicalized precision/recall/F1, dimensions, views, training-frequency slices, invalid outputs, latency and token use. It does not score ontology-derived closure as an explicit prediction.

## 2. Benchmark material changes on the same cohort

Use the optional [Runpod inference benchmark](runpod-inference-benchmark.md) when the selected adapter, base revision, prompt/schema, export recipe, serving runtime, or target GPU changes substantially. `inference-benchmark prepare` copies the original validation cohort and training-frequency reference into one hash-pinned input bundle. The route selects only the model and serving stage:

| Stage | Route and output | What the comparison can establish |
|---|---|---|
| Selected raw training checkpoint | NF4 plus adapter; saved `epoch-<selected>-predictions.json` and metrics in the verified model bundle | Original validation baseline for this model and contract |
| Merged checkpoint | `merged_bf16_hf`; BF16 Transformers report, merged-shard hashes, no candidate model upload | Quality after BF16 base loading and adapter merge; precision changed too |
| Quantized serving candidate | `gguf_q4_k_m`; Q4_K_M language GGUF, BF16 projector, llama.cpp report and model hashes | End-to-end candidate quality, GPU fit and runtime on its tested hardware |

All three stages use the same evaluator. The offline `inference-benchmark compare` command additionally replays saved raw predictions; checks the source bundle's training manifest, selected result, reports and copied prompt/schema/template/processor against the original training manifest; and requires each inference manifest to retain those same control-file and validation-image hashes. It also requires identical validation rows and training-frequency references, checks reported metrics and prediction image hashes, and pairs exact-set outcomes by task ID at concurrency one. Supply at most one BF16 report and one GGUF report per invocation; duplicate routes are rejected. When both are present, it verifies identical merged-checkpoint file hashes and reports **every BF16-repeat × GGUF-repeat pairing**, with the repeat numbers. In that cross-route section, `regressed` means BF16-correct/GGUF-wrong and `recovered` means BF16-wrong/GGUF-correct. These paired counts describe end-to-end route differences, not isolated quantization loss. Verify the selected source bundle hash against the immutable training receipt, and each downloaded benchmark report archive against its completion-marker SHA-256, before running this command; the comparator's local cross-checks do not replace either external pin.

```powershell
uv run --no-sync edugraph-classify inference-benchmark compare `
  --training-manifest runs/<training-run>/manifest.json `
  --source-model-bundle artifacts/<verified-selected-model>.tar `
  --selected-epoch <epoch> `
  --training-predictions reports/<selected-export>/reports/epoch-<epoch>-predictions.json `
  --training-metrics reports/<selected-export>/reports/epoch-<epoch>-metrics.json `
  --benchmark-manifest runs/<gguf-run>/manifest.json `
  --benchmark-result reports/<gguf-run>/result.json `
  --benchmark-manifest runs/<bf16-run>/manifest.json `
  --benchmark-result reports/<bf16-run>/result.json `
  --output reports/<comparison>/paired-validation.json
```

Manifest/result options are paired in order; one benchmark pair is sufficient when only one route was run. The command is local and makes no provider call. For the October 22 model, the paired original-validation results are **43/64 NF4**, **40/64 merged BF16**, and **37/64 corrected GGUF**. Both BF16 and GGUF have two concurrency-one repeats, so the cross-route section contains four pairings; the first has 35 cases correct in both, five BF16-only, two GGUF-only and 22 wrong in both. These differences cannot be attributed to quantization alone because precision, conversion, runtime, and JSON constraint mechanics also change. The [GGUF](history/artifacts/2026-10-04-gguf-benchmark.md) and [BF16](history/artifacts/2026-10-05-bf16-benchmark.md) records preserve the original evidence. Runpod speed and fit are not Cloud Run speed or fit.

## 3. Verify and publish the serving artifact

Choose a GGUF candidate using its matched benchmark and raw predictions. Check the candidate archive digest and verify the language model, projector, chat template, prompt and closed schema against the release recipe. Verify the exact upstream weight license, attribution and model card. Stage the curated files locally, then obtain explicit authorization before publication. Read back the immutable Hub revision and each published file’s size and hash. Record these with the benchmark and source model identities. [Hub release guide](huggingface-gguf-release.md) · [Example publication receipt](../experiments/hf-gguf-publication-qwen38-27b-v1.json) · [Authorization rules](../AGENTS.md)

## 4. Hand off the verified release

Give the Imagine owners enough information to reproduce the measured request and identify it in their release receipt.

| Supply | What the recipient can verify |
| --- | --- |
| Hub revision, publication receipt and file hashes | The language model, projector, chat template, prompt and schema all belong to the measured release. |
| Dataset and ontology pins, eligible labels and dimensions | The backend can resolve each explicit prediction to the intended ontology URI. |
| Pinned llama.cpp revision, image rendering and encoding, context and batch limits, generation settings and schema property order | The runtime and request match the benchmark, including its image limits and trained dimension order. |
| Paired validation report and a hash-pinned smoke image with expected explicit labels | The report gives model quality on its named cohort. The smoke checks one request through the application. |

Use the corresponding release checkout of each Imagine repository. The [Imagine server runbook](https://github.com/christian-bick/imagine-server/blob/5406925448b10497e6767644f14b91fa2194be3e/docs/BLUE-GREEN-RELEASE.md) covers predictor and backend deployment, compatibility, traffic ordering and rollback. The [Imagine web runbook](https://github.com/christian-bick/imagine-web/blob/be3bc9b2da5fb16baf05a22a32d87494f03edfba/docs/WEB-RELEASE.md) covers the browser build, preview verification and promotion of the tested Hosting version. Record the three deployed identities together in a [release receipt](../experiments/imagine-k12-promotion-20261228.json).
