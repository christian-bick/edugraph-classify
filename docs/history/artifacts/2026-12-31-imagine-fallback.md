# December 31, 2026 · Filling empty areas and abilities in Imagine

The [Imagine wrapper](../../model-to-production.md#serve-k12-to-imagine) now returns at least one Area and one Ability for each successful prediction. The [release receipt](../../../experiments/imagine-k12-fallback-20261231.json) pins the model, output policy, evaluation inputs, changed predictions, deployed revisions and rollback targets.

## Validation replay

At [classifier commit 5334bac](https://github.com/christian-bick/edugraph-classify/commit/5334bac014716e20646f953edd67cbd35764d52c), the replay verified the [saved H100 Q4_K_M predictions](2026-12-13-k12-gguf-validation.md) against the original validation IDs, image hashes, label order, scores and thresholded text. To reproduce it, pass each verified record and its pinned output policy to `imagine_predictor._serving_text`. Evaluate copies containing the served text alongside the untouched records with the [same evaluator](../../evaluation.md), gold-active families and 6,002 training images as the frequency reference.

| Output | Assessed exact sets | Questions | Solutions | Micro precision | Micro recall | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threshold 0.5 | 1,139/1,362 (83.63%) | 553/681 | 586/681 | 99.17% | 98.28% | 98.72% | 95.06% |
| Imagine fallback | 1,151/1,362 (84.51%) | 559/681 | 592/681 | 99.16% | 98.40% | 98.78% | 95.73% |

Twelve images became exact and none lost an exact match. Both outputs were valid on all 1,362 images. The wrapper preserved 1,346 responses byte for byte and left every scope unchanged. It added a gold label on 10 of 11 images with empty areas and all 5 with empty abilities. One Area fallback chose `Addition` where the gold specified `GeneralizedVariable`.

The same split guided model selection. Every image had gold in both dimensions, and none lacked both predictions. These 16 cases give limited evidence about real uploads. The replay used saved scores and required no new model run.

## Production and rollback

The new predictor image kept all 24 layers of the [December 28 deployment](2026-12-28-imagine-k12-rollout.md) and updated the Python wrapper. The backend image stayed the same. A new revision pointed to predictor tag `k12-5334bac`. Both revisions started at zero default traffic. The API switched at 05:12:25 UTC and the private predictor followed at 05:12:42 UTC. Both reached 100%. The live Hosting version and JavaScript digest stayed unchanged.

On the previous L4 pair, a geometry proof lacked an Area and an angle exercise lacked an Ability. Both the tagged and public APIs added only `ParallelogramDiagonalCriterion` and `ProcedureExecution` respectively. The angle exercise omitted the unassessed scope `PhysicalNumbers` on both L4 revisions. That difference from the H100 predated the patch. The Grade 7 question, worked geometry solution and built-in addition JPEG retained all previous L4 labels. All four validation images matched their assessed gold. The JPEG has no validation gold.

All ten serial classification requests across the tagged and public checks returned HTTP 200. Each pass logged one fallback per dimension. The disabled search routes returned the expected 503s. Cloud Run measured 110.08 seconds for predictor startup and a maximum of 16.97 GiB across three GPU memory samples. The public requests took 0.78 to 8.80 seconds end to end. These checks cover one request at a time. The invoice was not checked.

The [traffic guard](https://github.com/christian-bick/imagine-server/blob/5406925448b10497e6767644f14b91fa2194be3e/src/imagine/scripts/blue_green_traffic.py) verified read-only rollback plans for both services. The previous API revision `imagine-server-k12-613f7fa` still calls `edugraph-predict-k12-279e5f24` through its original tag. Either default can return to its previous revision while both tags remain available.
