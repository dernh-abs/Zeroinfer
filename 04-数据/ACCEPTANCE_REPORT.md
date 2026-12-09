# Acceptance of class-specific thresholds and Path C

Date: 2026-12-09

## Dataset and split policy

- ChnSentiCorp hotel reviews, binary positive/negative sentiment; source file had 7,766 rows.
- After normalized exact deduplication: 7,764 rows.
- Splits: 4,658 train / 776 dev_tune / 777 dev_compare / 1,553 blind_test.
- Thresholds were selected only on `dev_tune`; variant comparison was only on `dev_compare`.
- The blind test was not opened because neither candidate met the dev acceptance gates. Preserve it for a future candidate that passes development comparison.
- Source repository does not provide clear license metadata; this was an internal technical experiment. Do not redistribute the raw reviews.

## Feasibility check

- Local Qwen 2.5 7B accuracy on 200 training rows: 84.5%.
- TF-IDF/logistic-regression cross-validation accuracy: 87.8%.
- This is a harder task than the previous Weibo subset and the check recommended reduced targets.

## Path C on/off

Both variants were fitted on the same train split and same deterministic internal split. Path C generated zero accepted candidates.

- With Path C: internal test 64.9% coverage / 82.0% direct accuracy; mining stage 15.9 s.
- Without Path C: identical 64.9% / 82.0%; mining stage 6.9 s.
- On `dev_compare` at the fitted global threshold: both variants predicted 773/777 rows, with 589 correct: 63.7% coverage / 76.2% direct accuracy.

**Decision:** Path C has no observed benefit on this dataset and increases training time. It is not accepted as part of the default path for this task.

## Per-class threshold option

Per-class thresholds were chosen on `dev_tune` only, requiring the calibration Wilson lower bound for each predicted class to reach 95%.

- Neither class had a threshold that met this requirement.
- The conservative policy therefore abstained on every `dev_compare` row (0% coverage).
- Using the single global threshold instead gave 63.7% coverage but only 76.2% direct accuracy; the per-class direct confusion was highly asymmetric.

**Decision:** the proposed per-class-threshold method is not accepted in its current form. It does not provide a usable high-precision operating point on this independent sentiment source. The blind set remains unopened.

## What this tells us

The earlier Weibo result does not transfer to these hotel reviews. The current substring-pattern miner can cover many reviews here, but it makes too many errors; conservative abstention protects precision only by returning no direct predictions. This points to rule expressiveness / label-boundary difficulty, not a threshold-only problem. A new algorithm candidate should first improve direct accuracy on development data; only then should the blind set be used.
