"""对照实验：生成式标注 vs Jev 模式（读 logits 概率）。

比四件事：
  1. 准确率（对人工标签）
  2. 会不会编造不存在的类别
  3. 耗时
  4. 概率能不能识别边界样本

用法：
    python bench_jev.py
"""

from __future__ import annotations

import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "02-项目原型"))

from zeroinfer import dataset as ds
from zeroinfer.teacher import build_teacher

TEACHER = ("qwen2.5:7b", "http://localhost:11434/v1", "ollama", 4)


def entropy(p: dict[str, float]) -> float:
    return -sum(v * math.log(v + 1e-12) for v in p.values() if v > 0)


def main() -> int:
    data = Path(__file__).parent / "weibo_senti.jsonl"
    if not data.exists():
        print(f"缺少数据：{data}")
        return 1

    samples = ds.load_jsonl(data, "text", "label")[:150]
    labels = sorted({s.label for s in samples})
    texts = [s.text for s in samples]
    golds = [s.label for s in samples]

    name, base, key, conc = TEACHER
    t = build_teacher(name, base, key, conc)

    print(f"\n  样本 {len(samples)} 条 · {len(labels)} 类：{' / '.join(labels)}\n")

    # ── 生成式 ────────────────────────────────────────────────
    t0 = time.perf_counter()
    gen_labels = t.label(texts, labels)
    gen_sec = time.perf_counter() - t0
    gen_acc = sum(p == g for p, g in zip(gen_labels, golds)) / len(golds)
    gen_fail = len(getattr(t, "parse_failures", []))

    # ── Jev 模式 ──────────────────────────────────────────────
    t0 = time.perf_counter()
    dists = t.label_probs(texts, labels)
    jev_sec = time.perf_counter() - t0

    jev_labels = []
    maxes = []
    ents = []
    empty = 0
    for d in dists:
        if not d:
            empty += 1
            jev_labels.append(None)
            continue
        best = max(d.items(), key=lambda kv: kv[1])
        jev_labels.append(best[0])
        maxes.append(best[1])
        ents.append(entropy(d))

    labeled = [(p, g) for p, g in zip(jev_labels, golds) if p is not None]
    jev_acc = sum(p == g for p, g in labeled) / len(golds) if labeled else 0.0

    # ── 对比 ──────────────────────────────────────────────────
    print(f"  {'指标':<22}{'生成式':<18}{'Jev 模式':<18}")
    print("  " + "-" * 56)
    print(f"  {'准确率':<22}{gen_acc:<18.1%}{jev_acc:<18.1%}")
    print(f"  {'耗时':<22}{f'{gen_sec:.1f}s':<18}{f'{jev_sec:.1f}s':<18}")
    print(f"  {'编造类别 / 解析失败':<22}{gen_fail:<18}{0:<18}")
    print(f"  {'返回空分布':<22}{'-':<18}{empty:<18}")

    if maxes:
        print(f"\n  Jev 概率分布")
        print(f"    平均最大概率   {statistics.mean(maxes):.3f}")
        print(f"    平均熵         {statistics.mean(ents):.3f}")

        # 概率能不能区分对错？
        right = [m for p, g, m in zip(jev_labels, golds, _pad(maxes, jev_labels)) if p == g]
        wrong = [m for p, g, m in zip(jev_labels, golds, _pad(maxes, jev_labels)) if p and p != g]
        if right and wrong:
            print(f"    判对时平均概率 {statistics.mean(right):.3f}（{len(right)} 条）")
            print(f"    判错时平均概率 {statistics.mean(wrong):.3f}（{len(wrong)} 条）")
            gap = statistics.mean(right) - statistics.mean(wrong)
            print(f"    差距           {gap:+.3f}  " + ("（概率有区分力）" if gap > 0.05 else "（概率缺乏区分力）"))

        # 边界样本：最大概率低于 0.7 的
        border = [(t_, d) for t_, d in zip(texts, dists) if d and max(d.values()) < 0.7]
        print(f"\n  边界样本（最大概率 < 0.7）：{len(border)} 条")
        for txt, d in border[:5]:
            parts = " / ".join(f"{k} {v:.2f}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))
            print(f"    {txt[:26]:<28} {parts}")

    # ── 两者一致性 ────────────────────────────────────────────
    both = [(g, j) for g, j in zip(gen_labels, jev_labels) if j is not None]
    agree = sum(g == j for g, j in both) / len(both) if both else 0.0
    print(f"\n  两种方式互相一致率：{agree:.1%}（{len(both)} 条可比）")

    print()
    return 0


def _pad(values: list[float], labels: list[str | None]) -> list[float]:
    """把 maxes 对齐回全量长度，空分布处补 0，便于与 labels/golds 同步 zip。"""
    out = []
    it = iter(values)
    for lb in labels:
        out.append(next(it) if lb is not None else 0.0)
    return out


if __name__ == "__main__":
    sys.exit(main())
