# Serving the K–12 classifier head in Imagine

The [K–6 deployment](003-imagine-rollout.md) generated JSON from an earlier vocabulary. The [K–12 model](005-full-split-k12.md) scores all 1,340 eligible labels with a learned head. Serving it required moving that head, the processor and the label order with the quantized backbone. Imagine kept its public three-dimension response and moved to ontology 0.40.0.

On December 28, 2026, the new backend reached the L4 through a pinned predictor tag. That allowed the same browser build to be tested before and after the traffic switch. A separately pinned K–6 pair preserved rollback without reserving another GPU. [Release and rollback evidence](artifacts/2026-12-28-imagine-k12-rollout.md)

On the worked geometry solution, the L4, H100 and CPU agreed on every assessed label but returned different numbers of optional scopes. The Imagine API returned the full L4 prediction. The release retained the existing [evaluation rules](../evaluation.md) and left [inference masking](../plan/optional-label-inference-masking.md) for a separate decision.

On December 31, Imagine added a [fallback for empty areas and abilities](artifacts/2026-12-31-imagine-fallback.md). Applying the minimum in the HTTP wrapper kept the model's original thresholded output available for evaluation. The backend moved to a new predictor tag while the earlier pair remained available for rollback.
