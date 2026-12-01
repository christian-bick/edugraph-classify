# First masked multilabel epoch

The user authorized one epoch of Runpod training on 2026-12-02. This run uses the
[single-pass masked multilabel design](OPTIONAL-LABEL-LENSES.md), dataset
v0.37.0-02 and ontology 0.37.0. It is a new trained head, not a continuation of
the previously deployed generative classifier.

The committed recipe is
[`edugraph-20261202-qwen38-27b-multilabel-epoch1-v1.json`](../experiments/edugraph-20261202-qwen38-27b-multilabel-epoch1-v1.json).
It uses all 3,982 training images, 128 validation images and 16 training
diagnostics. One epoch at batch size four is **996 optimizer steps**, including
a final batch of two images. The remaining **774 official-validation images
stay untouched**. Continuing training must retain this selection policy;
assessment on the reserved cohort will be a separate later action.

Live Secure A40 inventory on 2026-12-02 offered 48 GB VRAM, at least 50 GB host
RAM and nine vCPUs at **$0.59/hour**. The recipe retains a $0.60/hour GPU ceiling,
uses a provisional six-hour runtime estimate, and stops after twelve hours from
worker startup. Estimated running-disk cost is $0.024/hour. The six-hour estimate
is **$3.684**, excluding ancillary storage/egress; the recipe's estimate ceiling
is $10. These are configuration guards, not a guaranteed provider billing cap.

Before baseline evaluation, the fresh run checks forward/backward memory fit on
its longest training prompt without taking an optimizer step. Training then
uses the original deterministic order and RNG state. Checkpoints preserve both
the language adapters and classifier head, AdamW state and RNG state. The Pod
terminates after verified external publication; a failure stops it while
retaining its volume for recovery.

The previous local preparation was pinned to an earlier implementation commit
and two epochs. This run is prepared afresh from its exact clean image commit,
with image bytes reused only after checking their immutable release hashes.
The image, prepared bundle, launch record and observations are stored under the
run's ignored `runs/` and `reports/` directories. Runtime outcomes will be added
after observation; no model-quality result is implied by the recipe.
