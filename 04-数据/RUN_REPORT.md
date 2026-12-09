# ZeroInfer algorithm validation: Weibo sentiment

Date: 2026-12-09

## Scope and acceptance

This is a technical validation on one binary Chinese sentiment task, not a cross-domain product certification. The stage gate agreed for this run was 50% total direct coverage and at least 95% direct accuracy. The original product P0 goal of 70% coverage was also tracked separately.

## Data preparation and leakage controls

- Source file: `weibo_senti_100k.csv` (119,988 rows; near-balanced labels).
- The earlier 6,000-row sample had already been used. The fresh pool excluded its normalized text matches, exact/normalized duplicates within the remaining CSV, and conflicting duplicate groups.
- Excluded: 6,705 rows matching the previous sample, 2,112 duplicate rows, and 1,436 conflicting duplicate groups.
- Remaining unique records: 109,735. A fixed-seed stratified split created 87,788 development rows and a 21,947-row blind test.
- The blind test was not used for feasibility, cross-validation, threshold choice, or fitting. The final model was frozen before blind evaluation.
- Deduplication used normalized exact matching, not semantic near-duplicate detection; some near duplicates may remain.

## Feasibility on development data

- Teacher: local Ollama `qwen2.5:7b`.
- Random 200-row teacher sample: 90.0% accuracy; normalized entropy 0.06.
- TF-IDF/logistic-regression five-fold accuracy on development data: 91.7%.

## Five-fold outer cross-validation

Each outer evaluation fold was held out from that fold's fit; fit then divided its training portion into mining, calibration, and internal test. The P0 operating target (70% coverage / 95% accuracy) was fixed for this development CV.

| Fold | Outer coverage | Direct accuracy |
|---|---:|---:|
| 1 | 59.29% | 99.54% |
| 2 | 57.57% | 99.55% |
| 3 | 57.95% | 99.53% |
| 4 | 56.15% | 99.57% |
| 5 | 57.64% | 99.42% |

Pooled out-of-fold results across all 87,788 development rows: coverage **57.72%** (95% Wilson interval 57.39–58.05%); direct accuracy **99.52%** (95% Wilson interval 99.46–99.58%). The algorithm consistently missed the 70% coverage P0 target while maintaining high precision.

## Final fit and blind test

After CV, the agreed phase gate was fixed at 50% coverage / 95% direct accuracy. The final fit used all development data, with its own internal 60/20/20 split; the selected confidence threshold was `DELTA = 0.80`, with 50 rules (49 pattern, 1 tree, 0 LLM rules). Its internal test reported 52.4% coverage and 100% direct accuracy.

The frozen model was then evaluated on the 21,947-row blind test:

- Direct coverage: **51.57%** (11,317/21,947; 95% Wilson interval 50.90–52.23%).
- Direct accuracy: **99.96%** (11,312/11,317; 95% Wilson interval 99.90–99.98%).
- By class, positive coverage was **36.13%** (3,958/10,956) and negative coverage was **66.95%** (7,359/10,991). Direct accuracy was 99.97% for positive and 99.95% for negative.
- On a preselected stratified sample of 1,200 blind rows, Qwen accuracy was 84.08%; rules covered 52.5% of that sample at 100% accuracy. Qwen accuracy was 88.25% on the same direct subset and 79.47% on fallback rows; rules plus Qwen fallback reached 90.25% on that sample.

The overall 50% stage gate passed, including its coverage confidence lower bound. The per-class coverage imbalance is substantial and needs a product decision before deployment. The 70% P0 coverage target did not pass in any outer fold.

## Ablation: LLM explanation path

Across the five full-pipeline CV fits, path C proposed 0–3 candidates per fold, but none were retained in the generated rule sets. In fold 4, full path C and `--no-llm-rules` produced identical outer metrics: 56.2% coverage and 99.6% direct accuracy. The fold-4 candidate-mining stage took 143.6 seconds with path C and 56.1 seconds without it. On this task, path C added training time without measurable benefit.

## Limits and interpretation

- The algorithm is validated for high-precision selective routing on this Weibo sentiment task at roughly 52% blind coverage. That is useful evidence, but it does not validate generalization to other tasks or customer-service intent classification.
- Class coverage is imbalanced: positive sentiment is routed to rules much less often than negative sentiment.
- The source dataset's license and provenance remain unclear. Keep this as internal technical evidence unless rights are confirmed; do not redistribute raw text.
- The latency figure is an in-process rule micro-timing, not end-to-end service latency. Cost savings were not measured.
- No rule or threshold was changed after the blind test was opened.
