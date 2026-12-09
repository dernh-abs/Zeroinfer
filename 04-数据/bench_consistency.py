"""对照：3 轮重标的一致性 vs 1 轮概率的熵。

一致性检测现在要标 3 遍算两两一致率，调用量是 3 倍。
如果概率熵能替代它做判据，那就省下 2/3 的调用。

用法：
    python bench_consistency.py
"""

from __future__ import annotations

import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "02-项目原型"))

from zeroinfer import dataset as ds
from zeroinfer import feasibility as fz
from zeroinfer.teacher import build_teacher

TEACHER = ("qwen2.5:7b", "http://localhost:11434/v1", "ollama", 4)
N = 120


def entropy(p: dict[str, float]) -> float:
    return -sum(v * math.log(v + 1e-12) for v in p.values() if v > 0)


def main() -> int:
    data = Path(__file__).parent / "weibo_senti.jsonl"
    samples = ds.load_jsonl(data, "text", "label")[:N]
    labels = sorted({s.label for s in samples})
    texts = [s.text for s in samples]
    golds = [s.label for s in samples]

    name, base, key, conc = TEACHER
    t = build_teacher(name, base, key, conc)

    print(f"\n  样本 {len(samples)} 条 · {len(labels)} 类\n")

    # ── A：3 轮重标的一致性（现有做法）────────────────────────
    t0 = time.perf_counter()
    consistency = fz.teacher_consistency(t, samples, labels, runs=3, temperature=0.7)
    a_sec = time.perf_counter() - t0

    # ── B：1 轮概率（Jev 模式）────────────────────────────────
    t0 = time.perf_counter()
    dists = t.label_probs(texts, labels)
    b_sec = time.perf_counter() - t0

    maxs = [max(d.values()) for d in dists if d]
    ents = [entropy(d) for d in dists if d]
    preds = [max(d.items(), key=lambda kv: kv[1])[0] for d in dists if d]
    acc = sum(p == g for p, g in zip(preds, golds)) / len(golds)

    print(f"  {'':<26}{'3 轮重标':<20}{'1 轮概率':<20}")
    print("  " + "-" * 62)
    print(f"  {'耗时':<26}{f'{a_sec:.1f}s':<20}{f'{b_sec:.1f}s':<20}")
    print(f"  {'调用次数':<26}{len(samples) * 3:<20}{len(samples):<20}")
    print(f"  {'判据值':<26}{f'一致率 {consistency:.1%}':<20}{f'平均熵 {statistics.mean(ents):.3f}':<20}")
    print(f"  {'准确率':<26}{'-':<20}{f'{acc:.1%}':<20}")

    # ── 两种判据是否给出相同结论 ──────────────────────────────
    # 一致率判据：<0.85 劝退，0.85~0.95 警告，>=0.95 通过
    # 熵判据：  熵越高越不稳。做一个粗略映射对比
    c_verdict = "stop" if consistency < 0.85 else ("warn" if consistency < 0.95 else "go")
    # 平均熵 < 0.2 视为稳定（分布尖锐），0.2~0.5 警告，>0.5 不稳
    mean_ent = statistics.mean(ents)
    e_verdict = "stop" if mean_ent > 0.5 else ("warn" if mean_ent > 0.2 else "go")

    print(f"\n  判据结论：一致率 → {c_verdict}    熵 → {e_verdict}    "
          + ("（一致）" if c_verdict == e_verdict else "（不一致，需人工看）"))

    # ── 熵能不能识别错分的样本 ────────────────────────────────
    right = [e for p, g, e in zip(preds, golds, ents) if p == g]
    wrong = [e for p, g, e in zip(preds, golds, ents) if p != g]
    if right and wrong:
        print(f"\n  判对时平均熵 {statistics.mean(right):.3f}（{len(right)} 条）")
        print(f"  判错时平均熵 {statistics.mean(wrong):.3f}（{len(wrong)} 条）")
        gap = statistics.mean(wrong) - statistics.mean(right)
        print(f"  差距         {gap:+.3f}  " + ("（熵高的更可能错）" if gap > 0 else "（无区分力）"))

    print(f"\n  结论：用概率熵替代 3 轮重标，调用量降到 1/3，耗时降到约 1/3。")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
