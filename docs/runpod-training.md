# Runpod Secure training with W&B

The [CCSS and KMK template](../experiments/qwen38-27b-ccss-kmk-4xa40.template.json) targets dataset `v0.43.0-01` and ontology 0.43.0. Train a fresh LoRA adapter and classification head and keep them together. The K–12 and October text-generation recipes describe earlier runs. [K–12 recipe](../experiments/edugraph-20261211-qwen38-27b-ccss-k12-epoch2-v1.json) · [December checkpoint](history/artifacts/2026-12-05-lens-aware-checkpoint.md) · [K–12 release record](history/artifacts/2026-12-13-k12-baseline.md)

## Pinned training policy

The baseline recipe specifies `masked_multilabel_v1`, the released label-lens catalog, the fixed image prompt, and a 0.5 sigmoid threshold. The trainer uses the last prompt-token representation of Qwen3.8-27B, language LoRA adapters and a trainable linear head. New preparations require the [schema 2 catalog and per-image supervision pins](upstream-dataset.md#per-image-lens-supervision). Every active family receives feedback even when empty. Every unlensed label receives feedback. Binary cross-entropy is averaged over observed labels across the effective batch. Inactive label logits receive zero data-loss gradient. [December recipe](../experiments/edugraph-20261205-qwen38-27b-multilabel-fraction-epoch4-v1.json) · [Training implementation](../src/edugraph_classify/multilabel_training.py)

The worker selects the adapter and head by lens-aware validation exact match, then micro-F1. It restores the winner and scores a separately reserved cohort when the recipe includes one. Each image produces probabilities for the full ordered vocabulary. The dataset supplies the mask used in training and scoring. At prediction time the threshold applies to every column. Use the dedicated predictor for this model format. [Evaluation contract](evaluation.md) · [Prediction and diagnostics](commands.md#multilabel-prediction-and-diagnostics)

### Four-A40 training

Request one on-demand Secure Pod with four NVIDIA A40s. The request asks for 48 GB RAM and 8 vCPUs per GPU, a 30 GB container disk and a shared 140 GB volume. The launcher and worker check the allocated GPU count and the **whole Pod** compute rate. The worker checks visible devices and each process checks its assigned A40 and usable memory. Each GPU must fit its own full NF4 replica and training state.

| Setting | CCSS and KMK plan |
|---|---|
| Supervision | All official images, one released mask per rendering, 1,355 output columns |
| Training | NF4 QLoRA with BF16 compute, rank 8, alpha 16, dropout 0, constant AdamW learning rate 0.0001 |
| Update | One image per GPU, four images per optimizer step, one gradient synchronization per step |
| Selection | [First two epochs](../experiments/edugraph-20270101-qwen38-27b-ccss-kmk-4xa40-epoch2-v2.json) with baseline and full validation after each epoch, patience one, no independent final cohort |
| Checkpoints | Baseline, every 200 global optimizer steps, each epoch and cooperative pause. The last epoch snapshot doubles as the continuation. |
| Planning estimate | Allow 6.5 hours for two epochs including startup and baseline validation. At $2.36/hour compute and $0.024/hour running disk this gives $15.50. Check actual throughput after startup. |
| Guards | $2.40/hour maximum compute rate, 8.5-hour worker deadline and $22 estimated cost limit. These checks do not cap provider billing. |

Stop after the second epoch (3,706 optimizer steps on 7,412 training images). For the first assessment compare each epoch's full validation report (1,650 images) with the K–12 epoch 4 report (1,362 images). The older release had different supervision and no active-empty decisions. Inspect each report's lens audit for false positives per expected label, active-empty predictions and recall, especially for Dividend Digits and Divisor Digits. The historical audit covers only 1,082 images. Read unlinked volume alongside rule-linked counts. The unscored ratio alone cannot establish an error. Use the [paired lens comparison](evaluation.md#comparing-a-training-run-with-the-k12-checkpoint) for follow-up.

The four-A40 request sets [NCCL_P2P_DISABLE](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-p2p-disable) to 1 after the original host timed out during initial parameter broadcasts. This allows communication through host memory. The timeout alone does not establish a hardware fault. Before loading the model the worker tests a broadcast and reduction on all four devices. A single-GPU run skips this test and keeps its default transport.

PyTorch DistributedDataParallel synchronizes gradients for the language adapters and head. All ranks use the same seeded global batch order and normalize by its total number of supervised label decisions. Ranks without a real example in the last step use an empty mask so that partial batches keep their true weight. Validation partitions the official order without padding and gathers results in that order. Only rank zero writes reports, publishes GCS snapshots and logs to W&B. [Trainer](../src/edugraph_classify/multilabel_training.py) · [Coordination](../src/edugraph_classify/training_group.py)

The longer checkpoint interval reduces uploads and can require replaying up to 200 updates after an interruption. Every rank runs a forward and backward probe on the longest training prompt before the baseline. Check all four entries in `reports/gpu-preflight.json` and the first real optimizer update. A successful CPU test or probe alone leaves CUDA memory for optimizer state and actual throughput unverified.

### Historical text-generation recipe

| Setting | Full candidate |
|---|---|
| Recipe | `experiments/edugraph-20261002-qwen38-27b-runpod-full-a40-v1.json` |
| Model | Qwen/Qwen3.8-27B, revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| Dataset / ontology | v0.30.0-03 / 0.30.0, same immutable pins as the compact Fireworks recipe |
| Executor | One on-demand Runpod Secure Pod, NVIDIA A40 48 GB |
| Host allowance | At least 48 GB RAM and 8 vCPUs; 30 GB container disk and 140 GB `/workspace` volume |
| Training | NF4 QLoRA, double quantization, BF16 compute, rank 8 / alpha 16, dropout 0 |
| Trainable modules | Audited language attention and MLP adapters; vision tower, multimodal bridge, embeddings and output head frozen |
| Batch / optimizer | Microbatch 1, effective batch 4; token-weighted assistant-only loss; constant AdamW LR 1e-4, gradient norm limit 1 |
| Context / response | 2,048 expanded tokens / at most 512 generated tokens; no truncation |
| Epochs | Two total, patience-one early stopping based on exact-set match then label F1 |
| Checkpoints | Every 50 optimizer steps and each epoch, plus before final assessment |
| W&B | Entity `edugraph-io`, project `edugraph-classify` |
| Durable artifacts | `gs://edugraph-classify/runpod` |

The separate `edugraph-20261002-qwen38-27b-runpod-smoke-v2.json` recipe uses 160 train images, 64 validation images, 16 train diagnostics, one epoch, and checkpoints every 10 steps. It leaves the final assessment cohort unused. On 2026-10-02 the live Secure inventory had no A6000 allocation, but offered an **A40 with 48 GB VRAM, 50 GB host RAM and 9 vCPUs at $0.49/hour**. The smoke and authorized full run explicitly select A40 and request at least 48 GB host RAM / 8 vCPUs. Transformers loads quantized shards directly to the GPU; this does not require a full BF16 CPU model copy. The smoke measured **29.122 GiB peak PyTorch device allocation**; the later L40S benchmark passed the longest training inputs. The [full A40 recipe](../experiments/edugraph-20261002-qwen38-27b-runpod-full-a40-v1.json) records the configuration used for the completed run. The legacy recipe key `minimum_ram_gib` is passed to Runpod's GB-based `minRAMPerGPU` filter.

**Secure Cloud is mandatory**, with no Community or ALL fallback. Both the launcher and worker require `machine.secureCloud == true` from the live Pod response. A missing or conflicting flag stops the Pod. This is the selected provider trust boundary, not confidential computing against the operator. The user explicitly authorized the full two-epoch A40 run and overnight monitoring on October 2 after the smoke and hardware benchmarks.

The A40 recipe sets `minimum_vram_gib: 45` for usable device memory, with the loader's existing 1 GiB tolerance. This still selects the same nominal 48 GB A40. Advertised capacity includes driver/ECC reservations, so the original nearly-48-GiB check could reject some intended allocations. No device ECC setting, example or training policy was changed. This specific Pod subsequently reported **47.404 GiB usable**, which also exceeds the original threshold. See [NVIDIA's memory-capacity note](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a40/NVIDIA%20A40%20Product%20Brief.pdf). The actual launch used this recipe from an ignored operational file to preserve its clean image/code pin; the manifest and staged bundle record the complete configuration.

The same compact v3 **system message** and user message feed training and validation. Ontology vocabulary is supplied through `closed_schema.json`, rather than added to the prompt. `chat_template.jinja` embeds the system message for later inference integration. Every validation phase generates predictions; loss is diagnostic only. Label ordering does not affect exact-set match or F1; targets retain deterministic alphabetical serialization. Explicit and canonicalized scores, invalid outputs, per-view/per-dimension/frequency slices, raw responses, latency and token usage remain in GCS reports.

The self-hosted baseline is the frozen **NF4-quantized** model; it is not assumed identical to Fireworks' managed precision. The Fireworks adapter/state is not imported into QLoRA. This candidate starts from the pinned public base model.

## Credentials and tracking

The screenshots identify W&B organization `edugraph-io-org`, team/entity `edugraph-io`, service account `edugraph-classify`, and service-account key named `edugraph-classify-runpod`. The user's Runpod Secret is named `WANDB_API_KEY`. The request maps:

```text
WANDB_API_KEY = {{ RUNPOD_SECRET_WANDB_API_KEY }}
EDUGRAPH_GCS_CREDENTIALS_JSON = {{ RUNPOD_SECRET_edugraph-gcs }}
```

The W&B **key value**, rather than its displayed key ID, belongs in the secret. The SDK in the Pod authenticates independently of MCP. No W&B MCP tools were exposed to this session; MCP is optional for querying runs and is not needed to train or log metrics. The v2 Secure smoke successfully authenticated and created its W&B run on 2026-10-02. Its GCS credential also downloaded the prepared bundle and wrote the worker startup marker.

The GCS secret `edugraph-gcs` is configured for `edugraph-runpod-training@edugraph-438718.iam.gserviceaccount.com`. It has conditional `roles/storage.objectViewer` and `roles/storage.objectCreator` bindings restricted to `gs://edugraph-classify/runpod/`. The existing bucket uses a hierarchical namespace, so the condition covers both `objects/runpod/` and `folders/runpod/`; the latter permits creating the training subfolders. It grants no object deletion, project administration, compute, or production-serving access. A live read/create probe passed and a read outside the prefix returned 403. The JSON key was transferred directly from Google to Runpod Secrets in memory, without writing its value to disk or logs. Failed setup keys were revoked. Do not copy personal ADC into a Pod. `GcsBundles` also supports standard ADC when the secret is absent, for example a separately configured workload identity mounted into the container; provisioning federation is outside this recipe.

The workstation uses its account key with REST v2 to list, create, read and stop Pods. It uses local Google ADC to stage inputs. Keep the account key in ignored `.env` or the environment. The worker uses Runpod’s Pod-scoped key and Pod ID over GraphQL to inspect, stop and terminate its own Pod. [Provider adapter](../src/edugraph_classify/providers/runpod.py) · [Runpod secrets](https://docs.runpod.io/pods/templates/secrets)

W&B receives pinned configuration, losses, gradient norms, generated-validation metrics, GPU memory, timings and session cost estimates. Adapter weights and optimizer states stay in **GCS**; each W&B artifact contains a small downloadable `gcs-reference.json` with its `gs://` URI, SHA-256, run ID and size. This file can be passed directly to `--resume-reference`. The pinned W&B SDK initializes Google ADC even for native GCS references with `checksum=False`; using reference JSON avoids a second Google credential path. A real-SDK offline test verifies that no ADC is requested. No `wandb.watch`, automatic code upload, console capture or duplicate tensor uploads are enabled. Session cost starts at the trainer and excludes earlier provisioning/input staging, stopped storage, GCS charges and unsaved work lost to an outage; it is not an invoice.

## Local preparation and explicit launch

For an automatic [lens rule audit](evaluation.md#lens-rule-audit), export the dataset owner's evidence once per release before preparing the run. To include [changes from K–12](evaluation.md#comparing-a-training-run-with-the-k12-checkpoint), also build the matched reference before preparation. The report can still show supervised and unassessed counts without that evidence.

Resolve the exact tag in the template. The command uses only public metadata and the paired supervision files. It writes the recipe once, after [release validation](upstream-dataset.md#per-image-lens-supervision). If publication is incomplete, wait for that tag and retry. The command never falls back to another release.

```powershell
$runId = 'edugraph-20270101-qwen38-27b-ccss-kmk-4xa40-v1'
$recipe = "experiments/$runId.json"
uv sync --locked --group training
uv run --no-sync edugraph-classify runpod pin-dataset --template experiments/qwen38-27b-ccss-kmk-4xa40.template.json --output $recipe
uv run --no-sync edugraph-classify runpod check-config --config $recipe
```

Review the resolved source and dataset commits, checksums, split counts and budget. Commit the recipe and any code and lockfile changes together. Prepare from that clean checkout. Use a fresh run ID for subsequent experiments. Preparation enumerates both official splits in filename order and verifies the IDs against metadata. Older numeric recipes retain their seeded, view-balanced selection. [Full-split reference](history/005-full-split-k12.md)

```powershell
New-Item -ItemType Directory -Force temp | Out-Null
uv run --no-sync pytest --cov=edugraph_classify --cov-report=term-missing
uv run --no-sync edugraph-classify runpod prepare --config $recipe
```

Preparation downloads public inputs and writes the completed run to `runs/<run-id>/`. Select the trainer image built from that same commit, or publish it through the [GHCR workflow](container-images.md) when authorized. Before staging or launching, compare the **full source SHA** in the image build summary with the prepared manifest, and take the **digest** from that same summary.

```powershell
$manifest = "runs/$runId/manifest.json"
$preparedCommit = (Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json).code_commit
$imageCommit = '<full source SHA from the image build>'
if ($preparedCommit -ne $imageCommit) { throw 'Trainer image and manifest have different source commits' }
$image = 'ghcr.io/christian-bick/edugraph-classify-trainer@sha256:<published-digest>'
```

The following operations are separate and require explicit user authorization. `stage` uploads to GCS; `launch` creates a paid Pod. Both require exact run-ID confirmation. The completed A40 run and its reviewed request are recorded in [the full-run log](history/artifacts/2026-10-03-runpod-a40-training.md).

```powershell
uv run --no-sync edugraph-classify runpod stage --manifest $manifest --confirm-run-id $runId
uv run --no-sync edugraph-classify runpod render --manifest $manifest --image $image
uv run --no-sync edugraph-classify runpod launch --manifest $manifest --image $image --confirm-run-id $runId
uv run --no-sync edugraph-classify runpod status --launch-record "runs/$runId/pod-launch.json"
```

`pod-request.json` is reviewable and contains secret references only. An exclusive launch journal is written **before** calling Runpod. A temporary file lock retries only the local journal update. If the record cannot be saved after creation, the launcher requests a Pod stop. An ambiguous network error may mean a Pod exists. Inspect Runpod before retrying. Keep the journal intact. No inference endpoint, public ports or SSH service is provisioned.

The recipe specifies the hourly ceiling and worker deadline. December 5 used $0.60/hour and six hours. Both launcher and worker verify the allocated rate. The REST create request has no price-cap field, so a rejected allocation can incur brief rental time. The watchdog starts when the worker starts. Monitor startup and verify shutdown. [Runpod adapter](../src/edugraph_classify/providers/runpod.py)

Each completed training run includes [an interactive evaluation](evaluation.md#interactive-run-report) in `reports/run-report.html` inside the selected model archive. The primary worker renders it once after any reserved assessment. Intermediate checkpoints keep the underlying metrics and predictions.

Success publishes the selected model and completion marker, flushes W&B, then **terminates the Pod**, removing its volume. Failure or a cooperative pause stops the Pod while preserving its billable volume. An immediate `runpod stop --launch-record ... --confirm-run-id ...` releases compute. Recover from the last external checkpoint. Do not assume a Pod disk survives host loss or that a stopped Pod can reacquire its GPU.

## Recovery and one-epoch continuation

Resume four-GPU training with the same world size. The checkpoint stores per-rank Python, PyTorch and local CUDA random states in `rank-rng.pt`, alongside a single synchronized adapter, head and optimizer. A different GPU count changes the training identity.

The October A40 baseline's checkpoints are pinned to its original code and lockfile. This cleanup changed both, so the current checkout cannot resume that baseline without a designed checkpoint migration. Its completion marker also blocks another same-run launch. The commands below apply to compatible checkpoints created by a new run on the current code revision.

Checkpoints contain the current adapter, AdamW state, Python/Torch/CUDA RNG states, data position, global step, best adapter, selection history, reports and source manifest. The best adapter is separate from the current training adapter so optimizer state remains coherent. Constant LR needs no scheduler state. CPU tests compare uninterrupted and interrupted/resumed updates and image order; cross-GPU bitwise identity is not promised.

To recover on a fresh Pod, save the desired W&B/GCS checkpoint reference locally with `run_id`, `uri`, and `sha256`. The worker also writes `/workspace/training/latest-checkpoint.json`. Use the original prepared run and an unused attempt name:

```powershell
uv run --no-sync edugraph-classify runpod launch `
  --manifest $manifest --image $image --confirm-run-id $runId `
  --resume-reference reports/recovery-checkpoint.json --attempt recovery-1
```

Launch downloads and verifies compatibility **before** creating the replacement. Same-run recovery resumes its W&B ID and uses a separate `pod-launch-recovery-1.json` journal. A running/ambiguous Pod for the run blocks another allocation; stop and reconcile it first. Updates after the last checkpoint are replayed.

For **one epoch now and more later**, start with `training.epochs: 1`. Then create a new recipe with a new run ID and a larger **total** epoch target (2 means one additional epoch after epoch 1). Prepare, stage and launch it with the continuation reference. A run-specific recipe can live in ignored `temp/continuation.json`, preserving the original clean code commit. Resume rejects changes to code/lock/runtime, model, dataset/cohorts, prompt/schema/processor, optimizer or LoRA policy. Within training policy, only total epoch ceiling and patience may change; infrastructure/tracking can differ. Code changes require an explicitly designed checkpoint migration.

A failed final assessment can recover the same run from its `phase=final` checkpoint without repeating optimizer steps. The final export contains the selected adapter, processor, prompt, schema, template and reports. It does **not** merge, register or deploy a serving model. Completed-run markers are immutable; training continuation gets a new run ID.

## Validation and remaining acceptance

The first Secure smoke (`...runpod-smoke-v1`, Pod `yhbqhq55hz4qkx`, code `a69514d`) reached container startup but failed on the REST v1 Pod-key check, before GCS worker staging, W&B or model loading. The workstation stopped it, saved its failure record in GCS and terminated its empty volume. No optimizer steps ran. The v2 smoke completed with the corrected GraphQL worker adapter and verified automatic termination. Failure reporting preserves both the original exception and any shutdown failure as sanitized type/status/frame records.

Tests exercise provider-error sanitization, replay/price guards, secret references, immutable bundles/path safety, interrupted recovery, optimizer restoration, frozen-vision auditing, assistant masks, image expansion, constrained JSON and generated checkpoint selection. The actual cached Qwen tokenizer (248,077 tokens) accepted closed-schema JSON; the largest audited image expanded to 1,147 image tokens with matching multimodal type IDs. The meta-model audit found 496 selected language linear modules and zero vision/bridge targets. Local evidence is under ignored `reports/runpod-setup-20261002/`.

The worker also emits explicit progress events for loading, generated predictions, optimizer steps and durable checkpoints. Remote failure reports include exception types and frame locations, excluding exception values and local variables. No console output is forwarded automatically to W&B.

During evaluation, the worker streams each raw prediction to a local `reports/<phase>-predictions.partial.json`. After scoring every cohort in the phase, it publishes the complete JSON array as `<phase>-predictions.json` in a single rename. A prediction or scoring exception closes the partial array so the completed rows can be inspected. Recovery reruns an interrupted evaluation from its preceding checkpoint.

The packaged lm-format-enforcer Transformers integration imports a removed symbol. Our small adapter uses its core `TokenEnforcer` API and preserves the exact Qwen tokenizer. Constraints enforce syntax and vocabulary; output truncation or decoder failure can still produce invalid output, and semantics still require evaluation.

The smoke established enough learning evidence to stop after one epoch. The subsequent [Secure L40S benchmark](history/artifacts/2026-10-02-runpod-l40s-benchmark.md) restored its external checkpoint, verified all 992 optimizer states at step 40, executed the next real batch to step 41 and published coherent continuation state. The longest 1,281/1,302-token training inputs also passed; peak tensor allocation was 29.949 GiB, with 37.051 GiB device memory in use at probe completion. Retain a nominal 48 GB GPU. The longest-prompt generation ended after 30 tokens, so the full 512-token output ceiling was not forced.

The decoder left duplicate labels in 8/64 held-out smoke outputs; canonicalization repaired validity without changing their set-based scores. The full run subsequently reached 43/64 exact matches on checkpoint selection and 181/250 on final assessment. Its final outputs were all valid, although one epoch-2 selection output still needed deduplication; retain runtime validation. The completed A40 run used 5.31 hours / $2.73, within its 5–6-hour / $2.57–$3.08 forecast. L40S remains a 4–5-hour / $4.46–$5.57 extrapolation, including running disk. See [training costs](training-costs.md) for measured timing and the remaining comparison uncertainty, and the [full-run record](history/artifacts/2026-10-03-runpod-a40-training.md) for per-dimension/view/frequency diagnostics and limitations. Immutable checkpoints are retained; review retention after recovery validation rather than deleting recovery data automatically.
