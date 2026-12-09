# Banking77 public benchmark

This benchmark provides 10,003 training and 3,080 test banking queries across 77 intent labels. It is English-language data and is useful as a narrow-domain classification benchmark; it is not evidence of performance on Chinese customer support or on a real business workload.

## Source and attribution

- Data source: [PolyAI task-specific-datasets / Banking](https://github.com/PolyAI-LDN/task-specific-datasets)
- Download revision: [`57ec275d8078af65b7731c2a98be812d844a6d6b`](https://github.com/PolyAI-LDN/task-specific-datasets/commit/57ec275d8078af65b7731c2a98be812d844a6d6b), pinned in the downloader for reproducibility.
- Upstream README describes the train/test counts and asks users to cite Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders* (ACL 2020): <https://arxiv.org/abs/2003.04807>
- The upstream repository states its datasets use the repository LICENSE. That LICENSE is Creative Commons Attribution 4.0 International (CC BY 4.0). Retain attribution and identify changes when redistributing adapted data.

## Download and convert

Run from this directory:

```powershell
python .\download_banking77.py
```

The script writes `banking77/train.jsonl` and `banking77/test.jsonl`, preserving the upstream split. Install ZeroInfer's dependencies, then fit only on the training file and evaluate on the held-out upstream test file. Do not merge the two splits before evaluation.

```powershell
python -m zeroinfer.cli fit .\banking77\train.jsonl --label-field label --out .\banking77\rules.py --save-split .\banking77\fit-splits
python -m zeroinfer.cli eval .\banking77\rules.py --test .\banking77\test.jsonl --label-field label --min-precision 0.95 --target-coverage 0.70
```
