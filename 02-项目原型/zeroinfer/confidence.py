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


def scan_margin(
    rs, texts: list[str], golds: list[str], points: int = 12
) -> list[dict]:
    """加权模式：扫 margin 阈值，返回「覆盖率 - 准确率」曲线。

    margin = top1 得分 - top2 得分。阈值越高，越只在高把握时直出。
    这就是 Anchors 的核心做法——不报单点，报整条曲线。
    """
    ranked: list[tuple[str, float]] = []
    for text in texts:
        s = rs.score(text)
        order = sorted(s.items(), key=lambda kv: -kv[1])
        if not order:
            ranked.append(("", 0.0))
            continue
        top_label, top = order[0]
        second = order[1][1] if len(order) > 1 else 0.0
        ranked.append((top_label, top - second))

    margins = sorted(m for _, m in ranked)
    if not margins:
        return []
    # 阈值取 margin 分布的分位点，保证每个点都有样本
    grid = sorted({0.0} | {
        round(margins[min(len(margins) - 1, int(q * len(margins)))], 3)
        for q in [i / points for i in range(1, points)]
    })

    rows: list[dict] = []
    n = len(texts)
    for tau in grid:
        sel = [i for i, (_, m) in enumerate(ranked) if m >= tau]
        if not sel:
            rows.append({"tau": tau, "coverage": 0.0, "precision": 0.0, "n": 0})
            continue
        correct = sum(1 for i in sel if ranked[i][0] == golds[i])
        rows.append(
            {"tau": tau, "coverage": len(sel) / n, "precision": correct / len(sel), "n": len(sel)}
        )
    return rows


def choose_margin(
    rows: list[dict], target_coverage: float = 0.70, min_precision: float = 0.95
) -> float:
    """在满足准确率门槛的阈值里选覆盖率最大的；都不满足就选最准的那个。

    比固定阈值更合理：不同数据集的 margin 尺度不一样，硬编码 0.85 毫无意义。
    """
    if not rows:
        return 0.0
    # margin=0 意味着两类得分完全并列，那是彻底不确定，不能当成「可以直出」
    rows = [r for r in rows if r["tau"] > 0] or rows

    def best_of(cands: list[dict]) -> float:
        top = max(r["precision"] for r in cands)
        # 精度并列时取最低阈值 = 覆盖率最大。
        # 硬投票那边是反过来的（取高 δ 更保守），但 margin 的语义不同：
        # 一旦精度已经达标，多覆盖就是纯收益，没有理由再往保守调。
        return min(r["tau"] for r in cands if r["precision"] == top)

    # 策略：准确率优先。
    # 「宁可回退也不猜」——达不到准确率门槛时，砍覆盖率保精度，
    # 而不是为了凑覆盖率放一批没把握的判定出去。
    ok = [r for r in rows if r["precision"] >= min_precision]
    if ok:
        top = max(r["precision"] for r in ok)
        return min(r["tau"] for r in ok if r["precision"] == top)

    # 一个达标点都没有：取全场最准的那个（覆盖可能很低，但至少不错）
    top = max(r["precision"] for r in rows)
    return min(r["tau"] for r in rows if r["precision"] == top)
