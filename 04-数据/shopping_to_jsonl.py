"""把 online_shopping_10_cats.csv 转成 ZeroInfer 的 JSONL。

任务：用评论内容判断商品类目（10 类）——与情感分类完全不同的领域。
数据集给的是「类目 + 情感」双标签，这里取类目作 label。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def convert(src: str, per_class: int, out: str) -> None:
    buckets: dict[str, list[str]] = {}
    with open(src, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cat = (row.get("cat") or "").strip()
            text = (row.get("review") or "").strip()
            if not cat or not text:
                continue
            bucket = buckets.setdefault(cat, [])
            if len(bucket) < per_class:
                bucket.append(text)

    rows = [
        {"id": f"{cat}-{i}", "text": t, "label": cat}
        for cat, texts in sorted(buckets.items())
        for i, t in enumerate(texts, 1)
    ]
    dist = Counter(r["label"] for r in rows)

    p = Path(out)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"  {len(rows)} 条 · {len(dist)} 类 → {p}")
    print("  分布：" + " / ".join(f"{k} {v}" for k, v in dist.most_common()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--per-class", type=int, default=1500)
    ap.add_argument("--out", default="shopping_10cats.jsonl")
    a = ap.parse_args()
    convert(a.src, a.per_class, a.out)
