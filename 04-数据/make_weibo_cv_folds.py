"""Make 5 stratified outer folds from development data only."""

import json
from pathlib import Path

from sklearn.model_selection import StratifiedKFold


def main() -> None:
    root = Path(__file__).resolve().parent / "weibo_senti_validation"
    rows = [json.loads(line) for line in (root / "dev.jsonl").open(encoding="utf-8") if line.strip()]
    labels = [row["label"] for row in rows]
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261210)
    cv_root = root / "cross_validation"
    cv_root.mkdir(parents=True, exist_ok=True)
    seen_eval_ids = []
    for fold, (train_idx, eval_idx) in enumerate(splitter.split([0] * len(rows), labels), 1):
        fold_root = cv_root / f"fold_{fold}"
        fold_root.mkdir(parents=True, exist_ok=True)
        train = [rows[i] for i in train_idx]
        evaluation = [rows[i] for i in eval_idx]
        for filename, records in (("train.jsonl", train), ("eval.jsonl", evaluation)):
            with (fold_root / filename).open("w", encoding="utf-8", newline="\n") as f:
                for row in records:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        seen_eval_ids.extend(row["id"] for row in evaluation)
        print(f"fold_{fold}: train={len(train)} eval={len(evaluation)}")
    assert len(seen_eval_ids) == len(rows) == len(set(seen_eval_ids))
    print(f"development rows covered once by outer eval folds: {len(seen_eval_ids)}")


if __name__ == "__main__":
    main()
