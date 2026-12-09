# ZeroInfer run: ModelScope Chinese customer intent

Run date: 2026-12-09

## Dataset and split handling

- Source: `baseAi/BERT-Customer-Service-Intent-Classification-Dataset` on ModelScope.
- Upstream card declares Apache License 2.0 and six labels: 商品咨询、团购核销、退款售后、配送查询、转人工、账号问题.
- The source repository has `train_intent.jsonl` (1,500 rows; exactly 250 per label) and `eval_intent.jsonl` (338 rows).
- The card does not document sample provenance or annotation methodology. Treat this as a public benchmark exercise, not proof on a real business workload.
- `convert_modelscope_intent.py train` created the train JSONL first. The test file was converted only after training and feasibility diagnostics, immediately before evaluation. The test split was never passed to `check`, `fit`, internal threshold selection, or rule generation. Its text was not included in this report.
- The frozen rules were evaluated twice on the same official test split: first without a teacher baseline, then unchanged with the local teacher baseline enabled. No rules, thresholds, or parameters were altered between those runs. The comparative run below is the final report.

## Feasibility on training data only

- Local teacher: Ollama `qwen2.5:7b`.
- Random 200-row teacher check: normalized entropy 0.05; teacher accuracy 84.0%.
- TF-IDF/logistic-regression cross-validation accuracy: 77.1%.
- ZeroInfer verdict: feasible with reduced targets; the prototype recommended 90% accuracy and 50% direct coverage.

## Fit

- Input: the 1,500-row upstream train split only.
- Internal split: 900 mining / 300 calibration / 300 internal test.
- Rules: 9 retained; `DELTA = 0.75`.
- Internal test: 55.0% direct coverage and 93.9% direct accuracy. The requested default gates (70% coverage and 95% direct accuracy) were not met; `fit` returned exit code 4 but wrote the artifact for inspection.

## Frozen external test evaluation

- Input: the separate 338-row upstream test split.
- Rules: 79.9% direct coverage (270/338), 99.3% direct accuracy (268/270).
- Local Qwen accuracy on all test rows: 90.5%.
- On the same 270 rows handled directly by rules, Qwen accuracy: 95.6%; the rules' direct accuracy was 99.3% (103.9% relative to Qwen on that subset).
- On 68 abstained rows, Qwen accuracy: 70.6%.
- Rules plus Qwen fallback overall accuracy: 93.5%, compared with Qwen alone at 90.5%.

## Interpretation and limits

The frozen rules beat the 70% coverage and 95% direct-accuracy gates on this external split, but the internal fit holdout missed both. Do not tune against the external split; investigate the discrepancy with a new untouched dataset or a fresh split before claiming the result is stable. The single benchmark is small and its provenance is undocumented. The reported rule latency is only an in-process micro-timing and is not a valid end-to-end comparison. No cost-reduction claim was measured.

The ModelScope data card identifies Apache 2.0 but does not explain the source of the utterances or how labels were assigned. Confirm provenance with the publisher before redistribution or using this dataset as a competition-grade real-world case.
