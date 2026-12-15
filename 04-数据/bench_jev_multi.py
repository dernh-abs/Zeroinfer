"""多数据集对照：生成式标注 vs Jev 模式（读下一个 token 的概率）。

对每个数据集做同样的事（同一批样本、同一个老师 qwen2.5:7b）：
  A. 生成式：让模型输出类别名（1 次调用）
  B. Jev 模式：max_tokens=1 + logprobs，取候选标签首字 token 的概率再归一化（1 次调用）

比较五项：
  1. 准确率（对人工标签）
  2. 输出越界 / 解析失败次数（生成式会编造不存在的类别；Jev 模式只读候选 token）
  3. 耗时
  4. 概率熵：判对样本 vs 判错样本
  5. 每类样本在准确率上的稳定性（可选）

结果写到同目录 jev_results.json，供画图脚本使用。

用法：
    python bench_jev_multi.py            # 默认每个数据集 150 条分层样本
    python bench_jev_multi.py --n 80
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "02-项目原型"))

from zeroinfer import dataset as ds  # noqa: E402
from zeroinfer.teacher import build_teacher  # noqa: E402

TEACHER = ("qwen2.5:7b", "http://localhost:11434/v1", "ollama", 4)
DATASETS = ["weibo_senti", "shopping_senti", "hotel_senti", "shopping_10cats", "tnews_dev"]
OUT_JSON = Path(__file__).resolve().parent / "jev_results.json"


def entropy(p: dict[str, float]) -> float:
    return -sum(v * math.log(v + 1e-12) for v in p.values() if v > 0)


def stratified_sample(samples, n: int, seed: int = 42):
    """按标签分层抽样，保证每个类别都有样本。"""
    rng = random.Random(seed)
    by: dict[str, list] = {}
    for s in samples:
        by.setdefault(s.label, []).append(s)
    labels = sorted(by)
    per = max(8, n // len(labels))
    picked = []
    for lb in labels:
        rows = by[lb][:]
        rng.shuffle(rows)
        picked += rows[:per]
    rng.shuffle(picked)
    return picked


def run_one(name: str, t, n: int) -> dict:
    path = Path(__file__).parent / f"{name}.jsonl"
    samples = ds.load_jsonl(path, "text", "label")
    samples = stratified_sample(samples, n)
    labels = sorted({s.label for s in samples})
    texts = [s.text for s in samples]
    golds = [s.label for s in samples]

    print(f"\n=== {name} · {len(samples)} 条 · {len(labels)} 类 ===", flush=True)

    # ── A. 生成式 ──────────────────────────────────────────────
    t.parse_failures = []  # type: ignore[attr-defined]
    t0 = time.perf_counter()
    gen = t.label(texts, labels)
    gen_sec = time.perf_counter() - t0
    gen_acc = sum(p == g for p, g in zip(gen, golds)) / len(golds)
    gen_fail = len(getattr(t, "parse_failures", []) or [])

    # ── B. Jev 概率模式 ────────────────────────────────────────
    t0 = time.perf_counter()
    dists = t.label_probs(texts, labels)
    jev_sec = time.perf_counter() - t0

    jev_labels, maxes, ents = [], [], []
    empty = 0
    for d in dists:
        if not d:
            empty += 1
            jev_labels.append(None)
            ents.append(None)
            continue
        best = max(d.items(), key=lambda kv: kv[1])
        jev_labels.append(best[0])
        maxes.append(best[1])
        ents.append(entropy(d))
    valid = [(p, g, e) for p, g, e in zip(jev_labels, golds, ents) if p is not None]
    jev_acc = sum(p == g for p, g, _ in valid) / len(golds) if valid else 0.0
    right_ent = [e for p, g, e in valid if p == g]
    wrong_ent = [e for p, g, e in valid if p != g]

    r = {
        "dataset": name,
        "n": len(samples),
        "labels": labels,
        "gen": {
            "acc": round(gen_acc, 4),
            "sec": round(gen_sec, 2),
            "fail": gen_fail,
            "calls": len(samples),
        },
        "jev": {
            "acc": round(jev_acc, 4),
            "sec": round(jev_sec, 2),
            "empty": empty,
            "calls": len(samples),
            "ent_right": round(statistics.mean(right_ent), 4) if right_ent else None,
            "ent_wrong": round(statistics.mean(wrong_ent), 4) if wrong_ent else None,
            "n_right": len(right_ent),
            "n_wrong": len(wrong_ent),
            "avg_max_prob": round(statistics.mean(maxes), 3) if maxes else None,
        },
    }
    print(f"  生成式  准确率 {gen_acc:.1%}  失败 {gen_fail}  耗时 {gen_sec:.1f}s", flush=True)
    print(f"  Jev     准确率 {jev_acc:.1%}  空分布 {empty}  耗时 {jev_sec:.1f}s", flush=True)
    if right_ent and wrong_ent:
        print(
            f"  熵      判对 {statistics.mean(right_ent):.3f} / 判错 "
            f"{statistics.mean(wrong_ent):.3f}（差 {statistics.mean(wrong_ent) - statistics.mean(right_ent):+.3f}）",
            flush=True,
        )
    return r


def main() -> int:
    n = 150
    if "--n" in sys.argv:
        n = int(sys.argv[sys.argv.index("--n") + 1])

    name, base, key, conc = TEACHER
    t = build_teacher(name, base, key, conc)
    print(f"老师 {name} · 并发 {conc} · 每数据集 {n} 条")

    results = []
    for dsname in DATASETS:
        try:
            results.append(run_one(dsname, t, n))
        except Exception as e:  # noqa: BLE001
            print(f"  × {dsname} 失败：{e}", flush=True)

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果写入 {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
