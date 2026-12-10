# December 5 lens-aware K–6 checkpoint

This run trained a replacement fourth epoch on corrected fraction annotations in dataset `v0.37.0-03`. It restored epoch three at step 2,988, evaluated the restored weights on the corrected selection images, then trained one pass over 3,982 images to step 3,984. The parent and child used ontology `0.37.0` and the same 1,311 ordered label columns. The run reserved 774 validation images and assessed none of them. [Pinned recipe](../../../experiments/edugraph-20261205-qwen38-27b-multilabel-fraction-epoch4-v1.json) · [Worker completion receipt and artifact URIs](../../../experiments/edugraph-20261205-qwen38-27b-multilabel-fraction-epoch4-v1-completed.json)

| Corrected selection cohort | Restored epoch 3 | Selected epoch 4 |
| --- | ---: | ---: |
| Scored exact sets | 89/128 | 95/128 |
| Micro-F1 | 97.18% | 98.11% |
| Missing / extra labels | 52 / 33 | 32 / 25 |
| Question view exact | 42/64 | 41/64 |
| Solution view exact | 47/64 | 54/64 |
| Complete active number-kind set | 108/121 | 114/121 |

Both checkpoints scored 0/128 on unmasked whole-set exactness, with zero invalid outputs. Predictions in unannotated families account for the difference between the two scoring rules. The 95/128 measures agreement on the labels the release supervises for each image. [Evaluation contract](../../evaluation.md#eval-2--score-explicit-dimension-aware-sets)

Sixteen images became exactly correct and ten regressed. Seven of the eight named denominations on regenerated images were recovered. Against the previous fourth epoch on the 120 images with identical gold and bytes, exact sets went from 94 to 93. This limits the evidence for transfer beyond the corrected examples. The earlier 99/128 was measured on a different release, `v0.37.0-02`. The original comparison was recorded in Git commit `8e658584a9c4deb1581f61481a8c87b2c0857a5a`. [Upstream fraction repair](https://github.com/christian-bick/edugraph-dataset/pull/12)

| Reproduction input | Identity |
| --- | --- |
| Dataset revision / source | `09f592a3068b9ca3b086c260299d90e3abad1b12` / `29b7c13b057b85d503b6a0b54227d422dbd21409` |
| Prepared manifest SHA-256 | `eb78a973c4e4ce8b5a7738b59b9ea77205f6a17121d256fda7107e7347c459ab` |
| Trainer commit / image digest | `191a1b2abf1f5d96f16a42bd92ce16d0ef497104` / `sha256:1fd84cde7f6072f32a9b8e55523f9c6606ca0074cf141114c7fdfb76f33aa75e` |
| Original epoch-three continuation SHA-256 | `3174e8a7305a8fc99558cc76c02bee61e56f4832c657099498f84f627e9a52f7` |
| Epoch-three initializer for the corrected release | `d4def26d14d524d11105b96bde8f52764897520e491aefa5bdd956157b607efe` |
| Selected adapter and head archive SHA-256 | `be7e0cfff96a197ba68b301d2908df0664c0548b276a516e81851a8b77f7376f` |
| Epoch-four continuation SHA-256 | `01597a786eb2d64a7f6d4576c9393b1731067bbcb567b60a4277ce369156a38e` |
| Selection and training-probe prediction file SHA-256 | `c88f9fc5e91e5257864ce5c2374192a6790c44fa9c64e1ccdeaff7110af7cbc9` |

To replay selection, use the original prepared directory and the selected model archive’s `reports/epoch-4-predictions.json` with `multilabel diagnose`. Supply `reports/baseline-predictions.json` as the previous predictions for the paired comparison. The recipe pins the catalog, upstream policy, model revision, prompt and threshold. The completion receipt identifies the retained archives by size, digest and URI. [Command reference](../../commands.md#multilabel-prediction-and-diagnostics)
