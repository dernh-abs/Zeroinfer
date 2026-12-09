# Human-reviewed labeling workflow

ZeroInfer learns from labeled examples. A model's own predictions are suggestions, not ground truth; feeding them straight into `fit` would measure how well rules imitate generated labels rather than how well they match the intended task.

## Flow

1. Prepare unlabeled JSONL with a `text` field.
2. Run `zeroinfer annotate` with an explicit label set and teacher model.
3. Review every proposed `label`, correct it where needed, and set `review_status` to `approved` only after review.
4. Run `zeroinfer check` and `fit` against the approved labels.
5. Keep a separate, representative held-out set for final evaluation.

Example:

```powershell
python -m zeroinfer.cli annotate inbox.jsonl --labels "退款,物流,故障,其他" --teacher qwen2.5:7b --out reviewed.jsonl
```

The generated rows contain `label`, `teacher_label`, `label_source`, and `review_status=pending`. `fit` and labeled `check` reject pending rows. Review is currently a manual JSONL edit; a sampling/review UI, per-row confidence, and resume support are future work.

Never evaluate against `teacher_label` as though it were a human ground-truth label. If users cannot review every proposed label, prioritize stratified sampling with expert correction before using those labels for acceptance claims.

## Public Chinese data candidates

- [ModelScope Chinese customer-service intent dataset](https://www.modelscope.cn/datasets/baseAi/BERT-Customer-Service-Intent-Classification-Dataset): the card reports about 1,800 rows, six categories, an Apache 2.0 license, and a 338-row test split. The card does not explain the source of the utterances or how labels were assigned. Treat it as a smoke-test candidate only until provenance is confirmed.
- [Hugging Face `hzqaq6/intent-dataset`](https://huggingface.co/datasets/hzqaq6/intent-dataset): the card reports 120 rows in four categories, below ZeroInfer's sample floor, and the page does not show a clear license. Do not redistribute or use it for product acceptance without permission and a larger sample.

Neither candidate currently establishes performance on a real business workload. For acceptance, prioritize an authorized partner dataset with documented label definitions and human-reviewed ground truth.
