# Second masked multilabel epoch: H100 continuation

**Launched on December 2, 2026 at 12:23 UTC / 13:23 Madrid time.** The user
authorized one additional epoch on **one Secure H100 NVL, 94GB**, with the
three-hour worker limit, followed by comparison against epoch one using the new
statistics. Runpod accepted the allocation at **$3.19/GPU-hour**. The user
subsequently authorized a bounded extension. **Completed at 15:44 UTC / 16:44 Madrid time and subsequently verified**; epoch 2 achieved **83/128 exact sets and 97.63% F1**.
Both Pods are absent. See the [completed comparison](RUNPOD-MULTILABEL-EPOCH2-20261202.md)
for results, recovery provenance, measured hardware performance and costs.

The purpose is to test whether another epoch improves learning before changing
the objective, weighting, adaptation rank or reasoning design. Dataset
**v0.37.0-02**, ontology **0.37.0**, masks, threshold **0.5**, prompt, model,
NF4/BF16, rank **8**, microbatch **1**, effective batch **4** and constant learning
rate **1e-4** stay fixed. Only the total epoch target and infrastructure controls
change. Cross-GPU execution is not promised to be bitwise identical.

## Hardware and cost basis

Runpod's authenticated read-only inventory was checked on December 2, 2026 at
**11:54 UTC / 12:54 Madrid time**, with one Secure GPU, at least 48GB host RAM,
eight vCPUs and 170GB total disk. These are quotes and stock indications, not a
reservation. The launched H100 request raises host requirements to 64GB and
12 vCPUs. The preparation-time offer provided 215GB and 18 vCPUs; the successful
launch preflight later reported 141GB and 18 vCPUs at the same $3.19/hour rate.
These offer values are not a measurement of the allocated worker's runtime.

| GPU | Quoted GPU/hour | Stock indication | Interpretation |
|---|---:|---|---|
| A40 48GB | $0.59 | Low | Prior epoch: about 4h52m allocation, approximately $2.99 including running disk. |
| L40S 48GB | $1.09 | Low | Earlier matched training benchmark measured only 1.317× A40 throughput. |
| A100 SXM 80GB | $2.19 | High | Lower-cost HBM option; current training throughput unmeasured. |
| H100 NVL 94GB | $3.19 | Low | Recommended faster candidate with a lower quote than H100 SXM. |
| H100 SXM 80GB | $4.39 | Medium | Higher hourly premium; current training throughput unmeasured. |
| H100 PCIe 80GB | $2.89 catalog price | No matching offer | Not currently allocatable under this query. |

The [historical L40S benchmark](RUNPOD-HARDWARE-BENCHMARK.md) used the same 27B
NF4 backbone and rank-eight adaptation, but a different dataset, generative
objective and shorter inputs. Its speed ratio is not a forecast for this run.
H100 NVL's [94GB and 3.9TB/s memory bandwidth](https://www.nvidia.com/en-us/data-center/h100/)
make it a strong hardware candidate; those specifications do not establish an
end-to-end training speedup. Current public [Runpod pricing](https://www.runpod.io/pricing)
agrees with the recorded quotes. The local inventory is preserved under ignored
`temp/multilabel-epoch2/hardware-inventory.json`, SHA-256
`736eeed03aa1cf05fc03e0237b7c750963d52b1fdbe03231e6f9a027b45732b0`.

The [recipe](../experiments/edugraph-20261202-qwen38-27b-multilabel-epoch2-v1.json)
uses a **three-hour planning allowance**, not a measured runtime forecast.
At $3.19 GPU plus $0.024 running disk per hour, two hours cost **$6.428** and
three hours **$9.642**. The GPU-rate ceiling is **$3.25/hour**; three hours at
that ceiling plus disk would cost **$9.822**. The preparation estimate guard is
$10. At preparation time, H100 runtime was unmeasured and completion within
three hours was unverified. The observed run required the bounded recovery
allowance described below.

The existing three-hour worker watchdog directly stops the Pod; it does not
guarantee a graceful final checkpoint. Checkpoints published every 50 updates
remain available, and later work may require replay. The timer begins at worker
startup, so earlier allocation/image-pull time, stopped-volume storage, GCS and
taxes are additional. **This is not a hard $10 total billing cap.** Completion
automatically terminates the Pod; an interruption requires storage/lifecycle
reconciliation under the existing workflow.

## Continuation and local verification

- New run ID: `edugraph-20261202-qwen38-27b-multilabel-epoch2-v1`.
- Epoch target **2** means **996 additional updates**, ending at global step
  **1992**. It does not mean two additional epochs.
- Resume restores adapter, classifier head, AdamW, RNG and epoch position from
  epoch one, step 996, offset zero. Constant LR does not restart a schedule.
- The saved epoch-one best model and score are retained. The existing selection
  rule remains exact-set match, then F1. A worse second epoch does not replace
  the better first checkpoint.
- All **3,982 training**, **128 selection** and **16 training-diagnostic** choices
  remain identical. The **774 final-assessment images are excluded**.

The original clean training source is
`191a1b2abf1f5d96f16a42bd92ce16d0ef497104`, and the original container remains
`ghcr.io/christian-bick/edugraph-classify-trainer@sha256:1fd84cde7f6072f32a9b8e55523f9c6606ca0074cf141114c7fdfb76f33aa75e`.
New offline diagnostics are intentionally separate from that training source.

Preparation temporarily selected the original clean source in the existing
worktree, then restored `codex/optional-label-lenses`. It consumed only cached,
hash-verified inputs: **4,110 unchanged examples** and **4,113 input resources**.
Every prepared file hash except `recipe.json` matches epoch one. Checkpoint
compatibility passed with resume identity
`f143e752932e071119b10e49b1ef2bdf79097ed678742069bce6804d6d61ce9e`.
No checkpoint migration or source-identity exception is needed.

| Local artifact | SHA-256 |
|---|---|
| Prepared manifest | `63bcbc525aa5eb97f801dafa93c2a3fe43bbdc81b80cfbbf0145447887e16378` |
| Prepared archive, 170,844,160 bytes | `2ccc766f2d27dc3ecf3eb7abd0e7558cd2eee6b8f7caf4506b6645d3aac616c0` |
| Epoch-one continuation archive | `4db2159f0dc5a483041969e39a9034c27a624faaa00d61f61d96f9f3b473ddbf` |

The manifest is under `runs/<new-run-id>/`. The ignored
`temp/multilabel-epoch2/` directory contains the preparation helper, operational
recipe, resume reference, preparation-time `plan.json`, local archive and
sanitized launch receipts. The staged archive and manifest hashes remain those
listed above.

## Authorized launch record

The normal `runpod stage`, `render` and `launch --resume-reference` workflow ran
from the original clean source; the feature branch was restored afterward.
`runs/<new-run-id>/staged.json` records the successful input upload. Runpod then
accepted Pod **`qysgtx2zyh7j1l`**, named
`edugraph-20261202-qwen38-27b-multilabel-epoch2-v1--capacity-1`, at
**12:23:23 UTC**. The successful receipt is
`runs/<new-run-id>/pod-launch-capacity-1.json`.

Capacity changed between availability checks and creation. The first create
request returned HTTP 400; subsequent read-only reconciliation found no Pod for
this run. Its `create_pending` journal was preserved. A fresh availability and
duplicate-run check preceded the successful retry. The retry reused the exact
hash-verified local epoch-one checkpoint archive as a download cache, retaining
the normal extraction and checkpoint-identity checks. It did not change the
checkpoint, worker code or training controls.

The launched request selects one Secure H100 NVL, a 140GB volume and 30GB
container disk, with no public ports or public IP. It carries the approved
three-hour worker limit and $3.25/GPU-hour ceiling. GPU capacity, BF16, rate
guards and checkpoint compatibility checks remain active. The fresh-run
longest-input preflight is not repeated on resume. Provider acceptance alone
does not establish completed training; monitoring and result verification remain
required.

## Authorized deadline extension

During training, the user authorized: “In case you can extend the deadline, feel
free to do so.” The observed pace projected completion about nine minutes beyond
the original limit. The worker's timer was fixed at startup; its stop was
confirmed at **15:25:56 UTC / 16:25:56 Madrid time**.

The latest durable checkpoint was **step 1950**, verified against the complete
run-specific GCS object listing and downloaded tensors. The same run resumed in
a fresh **`tail30`** attempt with a separately prepared **0.5-hour worker limit**.
Pod `68qx1hc8ykkehf` launched at 15:31:33 UTC on an H100 NVL at $3.19/hour,
completed at 15:44:15 UTC and terminated automatically. Its 42 updates included
12 known replays, followed by the same 128 selection and 16 diagnostic images.
The original prepared manifest remains preserved. Source, model, training
settings, masks and total target of **epoch 2 / step 1992** stayed unchanged.
The [run record](RUNPOD-MULTILABEL-EPOCH2-20261202.md) pins the recovery recipe,
manifest and final artifacts. Both Pods were independently confirmed absent.

The additional half-hour worker interval is estimated at **$1.607** using the
$3.19 GPU plus $0.024 running-disk hourly rates, or **$1.637** at the existing
$3.25 GPU-rate ceiling. Provisioning/startup, stopped storage, GCS and taxes remain
additional; these are estimates, not an invoice or a hard total billing cap.
This extension covers finishing the current epoch and its evaluation, without
additional epochs, deployment or final-assessment evaluation.

## Readout and subsequent optimization

Use the [offline diagnostics](LENS-DIAGNOSTICS.md) on the actual epoch-two
predictions, with epoch one passed as `--previous-predictions`. Compare:

1. Overall exact sets/F1 against **48/128** and **94.67%**, including regressions
   in previously reliable lenses and unlensed labels.
2. Range exactness against **70/111**, question **32/57**, solution **38/54**,
   lower-bound omissions, upper-bound mistakes and redundant predictions.
3. Recovery/regression of the **25 reviewed range-only failures**, using stable
   image IDs; distinguish deriving missing values from selecting relevant
   quantities and canonical precision through the existing example review.
4. Rare-label recall, supervised-positive/negative support and unscored emissions.
   A decline in unscored emission counts alone is not an accuracy improvement.
5. Warm optimizer-step timing, full epoch duration, memory, checkpoint overhead
   and actual allocation cost. Record H100 performance instead of assuming it.

If the extra epoch improves the desired slices without material regressions,
that supports further training on the existing objective. If omissions or rare
labels remain dominant, review sampling/loss balance as a separate experiment.
If missing-value-dependent errors persist, prioritize explicit numeric-quantity
or solution supervision in a separately designed change. Reviewed-empty lenses
remain a distinct dataset-contract task. Another controlled visibility test is
not a prerequisite for this sequence. This launch authorization does not cover
further epochs, automatic promotion or final-assessment evaluation.
