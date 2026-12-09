"""置信度阈值 δ 的扫描与选择。

δ 决定「多不确定才回退给老师」：
  δ 越高 → 越保守 → 直出率低但准确率高
  δ 越低 → 越激进 → 直出率高但准确率低

这个权衡必须摊开给用户看，不该由工具黑盒决定。
"""

from __future__ import annotations

from .rule import RuleSet

DEFAULT_DELTAS = (0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def scan(
    rs: RuleSet,
    texts: list[str],
    golds: list[str],
    deltas: tuple[float, ...] = DEFAULT_DELTAS,
) -> list[dict]:
    """对每个 δ 返回直出率与直出准确率。"""
    rows: list[dict] = []
    n = len(texts)

    for d in deltas:
        rs.delta = d
        direct = 0
        correct = 0
        for text, gold in zip(texts, golds):
            label, _conf, _ids = rs.predict(text)
            if label is not None:
                direct += 1
                if label == gold:
                    correct += 1
        rows.append(
            {
                "delta": d,
                "coverage": direct / n if n else 0.0,
                "precision": correct / direct if direct else 0.0,
                "n_direct": direct,
            }
        )

    rs.delta = deltas[0] if not rows else 0.85
    return rows


def choose(rows: list[dict], target_coverage: float = 0.70, min_precision: float = 0.95) -> float:
    """挑 δ：先保证直出率，再在满足的前提下要准确率。

    优先级：
      1. 满足直出率 且 满足准确率 → 准确率最高（并列取更保守的 δ）
      2. 满足直出率            → 准确率最高
      3. 都不满足              → **直出率最高**（并列取准确率最高的）

    第 3 条是关键：直出率远低于目标时，选「最保守 + 准确率最高」毫无意义，
    那样只会得到一个几乎全回退的规则集。目标达不到时要尽量靠近目标。
    """
    if not rows:
        return 0.85

    def best_by(cands: list[dict], key: str) -> float:
        top = max(r[key] for r in cands)
        tied = [r for r in cands if r[key] == top]
        return max(r["delta"] for r in tied)

    ok = [r for r in rows if r["coverage"] >= target_coverage and r["precision"] >= min_precision]
    if ok:
        return best_by(ok, "precision")

    ok = [r for r in rows if r["coverage"] >= target_coverage]
    if ok:
        return best_by(ok, "precision")

    return best_by(rows, "coverage")
