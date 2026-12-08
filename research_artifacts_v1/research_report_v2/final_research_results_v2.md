# Uncertainty-Aware and Connectivity-Preserving AI-Based Road Network Extraction from Satellite Imagery under Geographical Domain Shift

## Consolidated research report — Version 2

Generated: 2026-12-06T09:39:25.192240+00:00

## Overall status

Implementation and experiments consolidated; research limitations remain and website work is not included.

## 1. Dataset and evaluation protocol

- Paris image/mask pairs: 198
- Split: 70 training, 52 validation, 66 held-out test images
- Patch inventory: 6,768 patches of 256 × 256
- Normalization: training-only per-band 1st/99th percentile values
- Vegas was kept separate from all model development and calibration.

## 2. Training status

- Best checkpoint epoch: 2 of 10 planned epochs
- Run ID: `unet_balanced_run_20261129_01`
- Validation Dice: 0.163114
- Validation IoU: 0.088799
- **Training completion is unverified.** The epoch-10 final checkpoint and training history were not found. The report does not claim that all 10 epochs completed.
- No retraining was performed.

## 3. Segmentation results

Validation-selected threshold: 0.30.

Paris held-out test at threshold 0.30:
- Precision: 0.101281
- Recall: 0.101426
- Dice/F1: 0.101353
- IoU: 0.053382

At threshold 0.40, test Dice was 0.09747 and IoU was 0.05123.

The threshold change produces only a modest improvement. Segmentation performance remains weak.

## 4. Pixel calibration

Validation temperature: 1.358656.

On the sampled validation pixels:
- Brier: 0.011326 before, 0.010676 after
- NLL: 0.045607 before, 0.040868 after
- ECE: 0.010842 before, 0.010968 after

The same sampled validation pixels were used for fitting and reporting these exploratory before/after values. They are not an independent calibration assessment.

On the independent Paris test sample, validation-fitted temperature scaling modestly improved Brier (0.002322 to 0.002234), NLL (0.012223 to 0.011175), and ECE15 (0.002109 to 0.001788). AUROC and AUPRC were unchanged (0.884942 and 0.048924).

## 5. Edge reliability

Validation graph:
- 5,636 edges
- 2,046 correct and 3,590 incorrect under the spatial ground-truth-support proxy
- Image-grouped OOF AUROC: 0.594615
- OOF AUPRC: 0.465753
- OOF Brier: 0.224396

At a 0.50 review threshold, 5,123 edges (about 90.9%) were flagged. This is too many for an efficient selective review system.

The expanded five-feature model did not materially improve discrimination over the two-feature baseline. Test AUROC remained close to random (0.532695 for the expanded feature set).

The edge correctness label is a spatial support proxy, not a complete measure of road-network topology.

## 6. Connectivity evaluation

- 52 validation images
- 5,636 unique graph links
- 4,831 bridges
- 5,123 uncertain edges flagged
- 4,406 uncertain bridges prioritized for review
- 0 edges removed
- 4,438 total components before and after the review-only policy

The count discrepancy was reconciled: across all 52 images, unique endpoint-pair counts, node counts, component counts, and bridge counts match the saved connectivity summary. There are 21 duplicate endpoint-pair action records; they do not represent additional unique graph links.

The policy retains every edge and flags uncertain ones for review. This prevents the policy itself from deleting links, but it does not prove that the extracted graph matches the true road topology.

## 7. Independent Paris test

- 2,376 test patches
- 66 held-out images
- Test Dice at threshold 0.40: 0.09747
- Test IoU at threshold 0.40: 0.05123

The independent test predictions were generated using the frozen epoch-2 checkpoint and Paris training-only normalization. No test labels were used for model fitting or threshold tuning.

## 8. Vegas zero-shot domain-shift pilot

A 10-image Vegas pilot was evaluated using the frozen Paris model, Paris normalization, and threshold 0.50:
- TP: 0
- FP: 0
- FN: 92,294
- Dice and IoU: 0
- Maximum predicted probability: 0.09013

This indicates severe failure under the tested cross-region/product-domain shift. It is only a 10-image pilot, not a comprehensive geographical generalization evaluation. The Vegas dataset is not attached to the current Kaggle notebook, so no larger evaluation was performed.

## 9. Preservation and limitations

- No retraining performed.
- No original dataset or checkpoint modified.
- Existing report v1 preserved.
- Source-code preservation copy retained.
- Training completion remains unverified.
- Segmentation and edge reliability remain weak.
- Vegas evaluation remains a pilot.
- Connectivity policy is review-only, not evidence of true-topology preservation.

## 10. Remaining research work

1. Recover verifiable training history if available; do not infer epoch completion.
2. Attach the existing Vegas sample dataset before attempting a larger frozen zero-shot evaluation.
3. Treat segmentation and edge reliability limitations as findings, not successful results.
4. Keep connectivity claims limited to the verified review-only policy and count reconciliation.
5. Complete research implementation and verification before starting website work.
