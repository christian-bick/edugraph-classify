# A40 baseline error analysis, 2026-10-03

This dated record preserves the evidence and proposals from the first full [Secure A40 baseline](RUNPOD-FULL-A40-20261002.md). The reference configuration was direct Qwen3.8-27B classification with a compact shared prompt, constrained generation, language-only QLoRA and frozen vision and bridge. For ongoing work, use the [evaluation contract](evaluation.md) and [open-work index](plan/README.md).

The October review prioritized consistent annotations for realized-task numeric ranges and complete coverage of independently observable labels. The team proposed correcting the dataset before another model or inference-cleanup experiment. At the time, the quantity-domain rules, annotation interfaces and specific ambiguous cases still needed upstream decisions. The [annotation handoff](UPSTREAM-ANNOTATION-HANDOFF-20261003.md) retains the source evidence, two implementation analyses and proposed release acceptance checks.

The [label-convention audit](LABEL-CONVENTION-AUDIT-20261003.md) inspected 91 distinct images, including 53 of the 69 final errors. Numeric ranges and abilities account for 79/156 label events and combine supported model errors with annotation-policy issues. All findings below refer to the original released gold and saved outputs.

## 1. Evidence and its limits

The reference is `edugraph-20261002-qwen38-27b-runpod-full-a40-v1`: dataset v0.30.0-03, ontology 0.30.0, two epochs, 1,654 training images and 828 updates. Its selected epoch-2 adapter scored 181/250 exact matches (72.4%), 96.44% label micro-F1 and zero invalid outputs on the final cohort. The run record contains immutable source, model, prompt, code and artifact identities.

The following additional findings come from offline analysis of those same saved predictions, not another model run:

| Observation | Implication for research |
|---|---|
| Of 69 nonexact images, 54 fail in only one dimension; 35 fail only scopes. Forty-nine need at most two label additions/removals. | Prioritize specific distinctions and omissions; many failures retain the main task labels. |
| Numeric-range labels contribute 45 of 156 false-positive/false-negative label events, on 27 images; 14 images have only range errors. | Numerical specificity is the largest concrete audit target. One substitution counts as two label events. |
| All 250 final gold label sets already occur in training. Training covers 300/680 eligible labels; final gold covers 176/680. | The baseline tests familiar combinations on held-out images. It does not establish unseen-label or novel-combination generalization. Equal label sets do not prove duplicate tasks or leakage. |
| Epoch 2 corrects 15 selection images but regresses five; 28 remain exact and 16 remain wrong. | Additional training has tradeoffs; assess gains and regressions together. The 16-image training diagnostic cannot establish global overfitting. |
| The two epochs agree on 28/64 selection label sets, all correct; their 36 disagreements contain all 21 epoch-2 errors and 15 correct predictions. | Checkpoint disagreement is a candidate review signal, not calibrated confidence. It has not been validated on an independent cohort. |
| Recorded implication-aware contradiction checks find no conflicts in the final gold or predictions. | Recorded graph conflicts are not an observed leading source of recoverable errors. The ontology permits partial descriptor conflicts, so this diagnostic is not a general test of instance satisfiability or mathematical correctness. |

Exact-set match also reflects label cardinality: images with at most eight gold labels score 97/117 exact (82.9%), versus 84/133 (63.2%) with nine or more. Their label F1 remains similar, approximately 96.7% and 96.3%. Report cardinality slices alongside overall exact match rather than interpreting every failed set as wholesale task misunderstanding.

There is no demonstrated general question-versus-solution difficulty ordering: selection favors solutions, while the final cohort favors questions. These are different, unpaired image cohorts. Image-token slices likewise do not show a monotonic resolution-related failure pattern. Neither result establishes a need to increase image resolution or train vision layers.

All cluster comparisons are exploratory, may overlap and often have small denominators. Do not treat images as statistically independent task groups without supported grouping metadata, infer groups from filenames, or infer causes from correlations alone.

## 2. Label clusters and the evidence audit

| Cluster | Measured evidence | Question to resolve |
|---|---|---|
| Numerical specificity | All 12 missed `NumbersSmaller10` labels (16 gold occurrences) and four missed `NumbersSmaller5` labels (seven occurrences) coincide with extra `NumbersSmaller20`. `NumbersSmaller10` has 106 training occurrences. | Define the realized-task quantity domain and strongest supported bounds consistently; preserve broader generation constraints separately. |
| Required cognitive action | `ProcedureInversion` is missed in 5/13 occurrences; `ProcedureExecution` has seven extra predictions and no misses across 91 gold occurrences. | Does the visible task ask for execution, explanation, interpretation or working backward? |
| Operation versus strategy | All three missed `Subtraction` labels coincide with extra `SubtractionPlaceValuePartitioning`. | Is that particular strategy independently visible, or is only the operation supported? Their `expands` relation does not authorize substitution. |
| Fraction-related concepts | The ontology-defined fraction cohort has 14/24 complete exact matches, with mixed subtype, reference-frame and ability errors. | Which distinctions require better evidence, definitions or coverage? A single range correction cannot explain this entire cluster. |
| Operand detail | `SingleDigitSmallestOperand` is missed in all three final occurrences; `TwoDigitLargestOperand` in 2/7. | Correct independently verified annotation omissions across generators, then evaluate model omissions against complete targets; these small baseline supports alone do not measure completeness. |

Ontology-defined cohorts select images by gold membership in the pinned node or its `structures` descendants, for navigation only. They do not add closure to gold labels. Positive controls include metric-weight cohorts at 25/25 complete exact matches and metric-volume cohorts at 10/10. Individual labels with no false positives or omissions include `DecimalNumbers` (21 gold occurrences), `Division` (17) and `AreaCalculation` (15). Preserve these controls when testing targeted changes; these counts do not imply universal accuracy.

### Numerical-bound observability

The pinned definitions of `NumbersSmaller5`, `NumbersSmaller10` and `NumbersSmaller20` use inclusive absolute bounds on task inputs/results. The tighter bounds `imply` looser ones; they are not a `specializes` chain. A broader predicted bound cannot be refined by reversing implication without additional image evidence.

Targeted visual inspection found a training image showing `8 - 7 = 1` with gold `NumbersSmaller20`, and another showing `5 - [blank] = 2` with the same bound. A final image showing `6 + 2 = 8` instead has gold `NumbersSmaller10`, which the model replaces with `NumbersSmaller20`. The completed audit found that inspected release-source code assembles configured labels before sampling values, while its visual QA checks support without requiring a unique label set. This establishes a plausible implementation mechanism for broad-but-true labels; exact source-to-artifact build provenance remains unverified. It is not a proven dataset-wide defect or a license to relabel.

For reproducibility, the first training locator is `train/arithmetic-ops-pairs/1-OA-C-6-fluency-f50a9669_arithmetic-ops-pairs_operations-boxes-inversion_inst-0_mode-S.png`; the final locator is `validation/arithmetic-ops-pairs/1-OA-C-6-fluency-7ca8ac54_arithmetic-ops-pairs_operations-boxes_inst-0_mode-S.png`, both at the pinned dataset revision in the run record. These strings identify files; they are not supported grouping metadata.

Reviewers should first inspect the image without the model answer, then compare its defensible labels with the pinned definitions and released gold. Record clear model errors, ambiguous evidence, serialization-policy disagreements and suspected upstream defects separately. Resolve the intended numerical convention upstream before reweighting these examples or generating more of them. Do not silently relabel historical data or weaken its primary metric.

### Graph validation and explicit serialization

Eight final gold sets contain both `LiquidVolumes` and its specialization ancestor `VolumeMeasurement`; all eight predictions match their gold exactly. A ninth prediction has a `CommonDenominator`/`FractionNumbers` ancestor pair on an already incorrect image. Blanket ancestor pruning would break eight exact answers. Flag such cases for upstream policy review and retain raw predictions; do not assume a generic graph cleanup improves the released task.

Eligibility, schema validity, logical consistency and visible evidence are different checks. The current zero invalid-output count measures the implemented structural/vocabulary checks. The separate graph audit uses recorded implication/contradiction facts and pure specialization paths, not a general mathematical solver. The pinned ontology's `contradicts` can express partial conflict: inclusive upper/lower bounds share endpoints even when the client reports an exclusion. The [handoff](UPSTREAM-ANNOTATION-HANDOFF-20261003.md#42-recorded-contradictions-are-not-always-impossible-conjunctions) explains the required distinction before hard correction. Progression relations, including `integrates`, remain contextual evidence and never automatic add/drop rules.

## 3. Ordered research plan

The October proposal ordered the studies as follows.

1. Work with the upstream owners on realized-task numeric ranges and observable label coverage. The proposed acceptance checks covered shared quantity/applicability rules, independent fact coverage, separate generation claims and realized annotations, boundary cases, replay, caching and release validation.
2. Build independent, controlled contrasts after clarifying the relevant convention.
3. Establish fresh development and confirmation cohorts with supported task identities. The team proposed preparing development data alongside the audit and making it available before model selection.
4. Compare direct prediction with targeted definitions or verifiable evidence.
5. Study one training factor at a time, including another epoch, learning rate, or sampling. The proposal also called for testing checkpoint disagreement as a way to prioritize review.

The [open-work index](plan/README.md) records the study questions, evidence required and later work to consult before taking them up.

## 4. Evaluation rules for follow-up work

The 250 images were excluded from the original checkpoint selection. Their later inspection informed annotation and modeling decisions. Preserve the historical result and identify later reuse as exploratory or regression evidence. The [evaluation contract](evaluation.md) owns the rules for fresh confirmation, exact-set scoring, paired comparisons, and reporting.

## 5. Methods deferred by the current evidence

| Method | October 2026 decision and condition to revisit |
|---|---|
| Additional Markdown/format repair | Retain constrained decoding and validation; zero final structural errors make further repair a low priority. |
| Hard graph correction or automatic ancestor pruning | Audit conventions first. No recorded final contradictions were found, and pruning conflicts with some released gold. Soft ontology neighborhoods remain a candidate for retrieval or reranking. |
| Full ontology vocabulary in every prompt or blanket reasoning | Keep the compact baseline; test only relevant definitions or verifiable evidence on a specific confusion. Extra reasoning may also add unsupported labels. |
| Larger models, blanket resolution increases or vision unfreezing | No established causal evidence for these changes. Frozen vision/bridge is the current training requirement; keep it throughout this plan. |
| RL, preference learning or set-reward optimization | Defer until preferences and evidence conventions are reliable and simpler controlled studies identify a remaining objective mismatch. |
| Discriminative multilabel heads or graph-aware decoders | Revisit for serving latency, calibrated per-label scores or a demonstrated generative-model limitation. Include calibration, imbalance and ontology-migration costs; these are not yet required for accuracy. |

## 6. Evidence locations

The [full-run record](RUNPOD-FULL-A40-20261002.md) identifies the checksummed GCS model bundle containing the baseline, epoch and final predictions. Prepared examples retain original image locators and hashes. The derived local analysis is under ignored `reports/runpod-full-a40-20261002/edugraph-20261002-qwen38-27b-runpod-full-a40-v1/`:

- `analysis-clusters/summary.json`, `errors.json`, `ontology-cohorts.json` and `graph-audit.json`;
- `analysis-dynamics/results.json`;
- `analysis-manual-spotcheck.json` with inspected image identities and observations.

These local analysis files are not checked into Git or newly published GCS artifacts. The numerical findings above are the versioned design summary; the underlying baseline predictions remain in the immutable model bundle. No new training, label mutation or inference deployment was performed for this analysis.
