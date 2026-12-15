"""把微博情感数据集转成 ZeroInfer 的 JSONL 格式。

来源：HuggingFace dirtycomputer/weibo_senti_100k（10 万条真实微博 + 人工标注）
任务：二分类情感（正面 / 负面）—— 判别依据是情感词，可枚举，属于典型窄任务。

用法：
    python weibo_to_jsonl.py weibo_senti_100k.csv [--limit 5000]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

LABEL_MAP = {"1": "正面", "0": "负面"}


def convert(src: str, limit: int | None, out: str) -> None:
    rows: list[dict] = []
    # utf-8-sig：源文件带 BOM，直接按 utf-8 读会让首列名变成「﻿label」
    # 源文件按标签排序（先正面后负面），抽样前必须读全文件，否则只拿到一类
    with open(src, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = LABEL_MAP.get(str(row.get("label", "")).strip())
            text = (row.get("review") or "").strip()
            if not label or not text:
                continue
            rows.append({"text": text, "label": label})

    if not rows:
        raise SystemExit("没有读到任何有效样本，检查列名是否为 label / review")

    # 二分类必须均衡：否则逻辑回归基线会被多数类带偏，直出率也会虚高
    if limit:
        by_label: dict[str, list[dict]] = {}
        for r in rows:
            by_label.setdefault(r["label"], []).append(r)

        if len(by_label) < 2:
            raise SystemExit(f"只读到一类：{list(by_label)}。源文件可能是排序的，增大 --limit 重试")

        target = limit // len(by_label)
        picked: list[dict] = []
        for lb in sorted(by_label):
            picked.extend(by_label[lb][:target])
        rows = picked

    rng = random.Random(42)
    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = str(i)

    p = Path(out)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dist = Counter(r["label"] for r in rows)
    print(f"  {len(rows)} 条 · {len(dist)} 类 → {p}")
    print("  分布：" + " / ".join(f"{k} {v}" for k, v in sorted(dist.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--limit", type=int, default=None, help="取多少条（会自动均衡类别）")
    ap.add_argument("--out", default="weibo_senti.jsonl")
    a = ap.parse_args()
    convert(a.src, a.limit, a.out)
