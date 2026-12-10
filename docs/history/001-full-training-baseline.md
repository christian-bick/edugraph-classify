# 001 · Establishing the first full training baseline

Landed 2026-10-03 with the verified full A40 results (`f0b8983`).

The Secure A40 smoke run showed that the model learned labels on held-out images. It still scored zero complete exact sets on the 64-image selection cohort. The project needed a full training baseline to see which distinctions the model could make and where the annotations limited interpretation. [Smoke record](../RUNPOD-SMOKE-20261002.md)

The full run retained language-only QLoRA, a frozen vision tower and bridge, and constrained decoding. It used generated validation predictions to select epoch 2, then evaluated the adapter on 250 held-out images. The immutable model bundle preserved the predictions needed to reproduce the scores and audit individual errors. [Full A40 record](../RUNPOD-FULL-A40-20261002.md)

That audit found examples where two mathematically defensible bounds differed in specificity. It also found that pruning specialization ancestors would break eight previously exact answers. The team kept the released gold, sent annotation questions to the owning projects, and treated further use of the inspected images as regression evidence. The [dated label audit](../LABEL-CONVENTION-AUDIT-20261003.md) preserves the observations and their limits. The [open-work index](../plan/README.md) traces the research questions forward.
