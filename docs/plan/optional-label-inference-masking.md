# Optional-label masking at inference

The December classifier scores every ontology-eligible label in one pass and retains the complete prediction. Gold annotations determine which lens families provide training and evaluation feedback. A caller classifying a new image supplies only the image. [K–12 reference](../history/artifacts/2026-12-13-k12-baseline.md) · [Evaluation contract](../evaluation.md)

The classifier project will design any future inference mask from scratch. Start with a use case that would benefit from restricting optional labels. Establish what information is available at prediction time, who decides when a restriction applies, and how to measure its effect. Preserve the full raw prediction for comparison.

The design is ready for review when it shows ordinary and restricted output on the same examples, defines a comparison, and identifies who owns the resulting inference contract. That review will determine whether to implement a mask.
