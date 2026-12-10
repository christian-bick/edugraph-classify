# 001 · Establishing the first full training baseline

Landed 2026-10-03 with the [verified A40 training results](https://github.com/christian-bick/edugraph-classify/commit/f0b89836b2816f8b14ff0bc01554419957f6de6e).

The first Secure A40 smoke run that completed raised held-out label F1 from 3.18% to 61.25%. It still scored zero complete exact sets on the 64-image selection cohort. A matched L40S benchmark recovered the smoke checkpoint on a new GPU and measured how quickly each GPU ran the same batches. The team chose the A40 for the full run at the prices measured that October. [Smoke record](artifacts/2026-10-02-runpod-a40-smoke.md) · [Hardware and recovery benchmark](artifacts/2026-10-02-runpod-l40s-benchmark.md)

The full run retained language-only QLoRA, a frozen vision tower and bridge, and constrained decoding. Epoch 2 reached 43/64 generated exact-set matches on the selection cohort. On the separate final assessment, the selected adapter scored 181/250. The model bundle included the raw predictions needed to reproduce both scores and inspect the errors. [Full A40 record](artifacts/2026-10-03-runpod-a40-training.md)

The label audit found examples where two mathematically defensible bounds differed in specificity. It also found that pruning specialization ancestors would break eight previously exact answers. The team kept the released gold, sent annotation questions to the owning projects, and treated further use of the inspected images as regression evidence. [Archived label audit](https://github.com/christian-bick/edugraph-classify/blob/fead804398a5bc115631b5aa50f5350063e27a92/docs/LABEL-CONVENTION-AUDIT-20261003.md)
