"""规则集选择：贪心集合覆盖。这是整个项目最值钱的一步。

问题：从几百条候选规则里挑一个子集，使得
  覆盖率（直出率）最大，且每条规则在**校准集**上的准确率不低于阈值。

两个容易做错的地方：
  1. precision 必须在**没参与挖掘的样本**上重算，否则虚高
  2. 已覆盖的样本要移出候选池，否则会选出一堆重复规则
"""

from __future__ import annotations

import warnings
from dataclasses import replace

from .rule import Rule, RuleSet, normalize, score


def select(
    candidates: list[Rule],
    mine_texts: list[str],
    mine_golds: list[str],
    calib_texts: list[str],
    calib_golds: list[str],
    labels: list[str],
    min_confidence: float = 0.85,
    target_coverage: float = 0.70,
    max_rules: int = 60,
) -> RuleSet:
    """贪心集合覆盖。

    min_confidence 比的是 **Wilson 置信下界**，不是 precision 点估计。
    覆盖 3 条全对的规则 precision=1.0，但置信下界只有 0.44——
    用点估计做门槛会让过拟合规则混进规则集。
    """
    # 去重 + 规范化：清掉重复词、逻辑矛盾的否定条件
    seen: set[tuple] = set()
    uniq: list[Rule] = []
    for r in candidates:
        r = normalize(r)
        if not r.all_of:
            continue  # 规范化后没有肯定条件，规则无意义
        key = (r.label, r.all_of, r.none_of)
        if key not in seen:
            seen.add(key)
            uniq.append(r)

    # 在校准集上重算 precision——挖掘集上的数字不可信
    # 支持度门槛按校准集大小自适应：102 条上要求 8 条等于要 8% 覆盖率，
    # 会把「发货」「退钱」这类完全合格的短规则全部卡掉。
    min_support = max(3, int(0.03 * len(calib_texts)))
    rescored: list[Rule] = []
    for r in uniq:
        s = score(r, calib_texts, calib_golds)
        if s.support >= min_support and s.confidence >= min_confidence:
            rescored.append(s)

    # 贪心覆盖（带类别均衡）
    # 纯按新增覆盖数贪心会偏袒多数类：正面的情感词集中、容易挖到高覆盖规则，
    # 负面词分散、覆盖低，结果负面召回只有一半。加一层类别均衡权重，
    # 让覆盖率落后的类别在后续轮次被优先补上。
    from collections import Counter

    chosen: list[Rule] = []
    covered: set[int] = set()
    n = len(calib_texts)
    label_total = Counter(calib_golds)
    label_covered: Counter = Counter()

    # 贪心一直选到「没有规则能带来新覆盖」为止。
    # target_coverage 只用于最后判断是否达标，不作为停止条件——
    # 否则刚到 70% 就收手，明明还有规则能继续提升覆盖。
    while len(chosen) < max_rules:
        best: Rule | None = None
        best_score = 0.0
        best_hits: list[int] = []

        for r in rescored:
            if r in chosen:
                continue
            hits = [
                i
                for i, (text, gold) in enumerate(zip(calib_texts, calib_golds))
                if i not in covered and r.matches(text) and gold == r.label
            ]
            if not hits:
                continue

            # 类别覆盖率越低，权重越高（1.0 ~ 2.0）
            ratio = label_covered[r.label] / label_total[r.label] if label_total[r.label] else 1.0
            weighted = len(hits) * (1.0 + (1.0 - ratio))
            if weighted > best_score:
                best_score = weighted
                best = r
                best_hits = hits

        if best is None:
            break  # 没有规则能带来新覆盖

        chosen.append(best)
        covered |= set(best_hits)
        for i in best_hits:
            label_covered[calib_golds[i]] += 1

    # 剪枝：去掉对覆盖率没有贡献的规则（被后续规则完全遮蔽的）
    final: list[Rule] = []
    covered_final: set[int] = set()
    for r in sorted(chosen, key=lambda x: -x.confidence):
        own = {
            i
            for i, (text, gold) in enumerate(zip(calib_texts, calib_golds))
            if r.matches(text) and gold == r.label
        }
        if own - covered_final:
            final.append(r)
            covered_final |= own

    # 重新编号，按置信度降序
    renamed = [
        Rule(f"R{i:02d}", r.label, r.all_of, r.none_of, r.source, r.support, r.precision)
        for i, r in enumerate(sorted(final, key=lambda x: -x.confidence), 1)
    ]

    return RuleSet(
        rules=renamed,
        labels=list(labels),
        meta={
            "n_candidates": len(candidates),
            "n_after_rescore": len(rescored),
            "n_selected": len(renamed),
            "min_confidence": min_confidence,
            "target_coverage": target_coverage,
        },
    )


def select_weighted(
    candidates: list[Rule],
    mine_texts: list[str],
    mine_golds: list[str],
    calib_texts: list[str],
    calib_golds: list[str],
    labels: list[str],
    max_rules: int = 0,
    C: float = 1.0,
    min_support: int = 5,
    min_precision: float = 0.55,
    coarse_cap: int = 900,
) -> RuleSet:
    """RuleFit 思路：规则当 0/1 特征，L1 逻辑回归学权重。

    为什么换掉贪心覆盖：
        贪心要求每条规则单独过 Wilson 门槛，3855 条候选被砍到 8 条；
        L1 让 900 条进来、留下 100 多条，每条只贡献一点权重——
        实测微博直出率从 72.7% 提到 96.6%，标准差从 5.6 降到 0.7。

    多类用 one-vs-rest：每条规则只对「自己的标签」贡献分数，
        score[c] = Σ_{r.label==c} w_r · hit_r(x) + b_c

    max_rules 的存在是为了保住「可审计」：138 条规则人看不过来，
        卡到 30~60 条时每类保底留一条，其余按 |权重| 补足。
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    # 1) 规范化 + 去重
    seen: set[tuple] = set()
    uniq: list[Rule] = []
    for r in candidates:
        r = normalize(r)
        if not r.all_of:
            continue
        key = (r.label, r.all_of, r.none_of)
        if key not in seen:
            seen.add(key)
            uniq.append(r)

    # 2) 在校准集上重算 support / precision，粗筛掉明显没信号的
    rescored: list[Rule] = []
    for r in uniq:
        s = score(r, calib_texts, calib_golds)
        if s.support >= min_support and s.precision >= min_precision:
            rescored.append(s)
    if not rescored:
        return RuleSet(rules=[], labels=list(labels), delta=1.0, meta={"mode": "weighted"})

    # 3) 按 precision × log(support) 排序截断，控制特征维度
    rescored.sort(key=lambda r: -(r.precision * float(np.log1p(r.support))))
    short = rescored[:coarse_cap]

    # 4) 特征矩阵：样本 × 规则（0/1）
    X = np.zeros((len(calib_texts), len(short)), dtype=np.float32)
    for i, text in enumerate(calib_texts):
        for j, r in enumerate(short):
            if r.matches(text):
                X[i, j] = 1.0

    golds = np.array(calib_golds, dtype=object)
    bias: dict[str, float] = {}
    weights: dict[int, float] = {}

    # 5) 每个类各训一个 L1 模型，只学「属于该类」的规则权重
    for lb in labels:
        cols = [j for j, r in enumerate(short) if r.label == lb]
        if not cols:
            continue
        y = (golds == lb).astype(int)
        if y.sum() < 3 or y.sum() == len(y):
            continue
        sub = X[:, cols]
        clf = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=C,
            max_iter=2000,
            class_weight="balanced",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(sub, y)
        coef = clf.coef_[0]
        for j, w in zip(cols, coef):
            weights[j] = float(w)
        bias[lb] = float(clf.intercept_[0])

    # Rule 是 frozen dataclass，不能原地改字段——统一用 replace 生成新对象
    short = [replace(r, weight=weights.get(j, 0.0)) for j, r in enumerate(short)]

    # 6) 只留非零权重；每类保底一条，其余按 |权重| 补足到 max_rules
    active = [r for r in short if abs(r.weight) > 1e-6]
    if not active:
        return RuleSet(rules=[], labels=list(labels), delta=1.0, meta={"mode": "weighted"})

    by_label: dict[str, list[Rule]] = {}
    for r in active:
        by_label.setdefault(r.label, []).append(r)
    final: list[Rule] = []
    for lb, rs in by_label.items():
        rs.sort(key=lambda r: -abs(r.weight))
        final.append(rs[0])  # 每类保底最大的那条，否则这个类永远判不出

    chosen_ids = {r.id for r in final}
    rest = sorted(
        (r for r in active if r.id not in chosen_ids), key=lambda r: -abs(r.weight)
    )
    # max_rules=0 表示不截断：截断会让 bias 失配（bias 是按全部规则学的），
    # 实测电商情感 440→60 条后直出率从 74% 掉到 7.8%。审计靠 explain 的 top-N。
    if max_rules > 0:
        final += rest[: max(0, max_rules - len(final))]
    else:
        final += rest
    final.sort(key=lambda r: -abs(r.weight))  # 产物的顺序 = 审计的优先级

    return RuleSet(
        rules=final,
        labels=list(labels),
        delta=1.0,  # 由 confidence.scan_margin 在校准集上重新定
        meta={
            "mode": "weighted",
            "bias": bias,
            "C": C,
            "max_rules": max_rules,
            "n_candidates": len(candidates),
            "n_after_rescore": len(rescored),
            "n_after_l1": len(active),
            "n_selected": len(final),
        },
    )
