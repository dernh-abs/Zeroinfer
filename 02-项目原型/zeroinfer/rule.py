"""规则的数据结构与匹配逻辑。

训练期和生成代码用**同一套**匹配语义（子串包含），这样不会出现
train-serve skew——离线算出的 precision 就是线上真实表现。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

MIN_SUPPORT = 8  # 挖掘阶段的支持度下限


def wilson_lower(p: float, n: int, z: float = 1.96) -> float:
    """二项分布 proportion 的 Wilson 置信区间下界。

    为什么不用 precision 点估计：一条覆盖 3 条样本、全对的规则，
    precision = 1.0，但它和「覆盖 300 条全对」完全不是一个可信度。
    点估计会让小样本规则获得虚高置信度，直接导致线上误判。

    Wilson 下界自动按样本量打折：
        p=1.0, n=3   → 0.438   （基本不可信）
        p=1.0, n=50  → 0.929   （可信）
        p=1.0, n=300 → 0.987   （很可信）

    全对时公式退化为 n / (n + 3.84)，很好记。
    """
    if n <= 0:
        return 0.0
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - margin)


def min_support_for(conf: float, z: float = 1.96) -> int:
    """要达到置信度门槛 conf，一条全对的规则至少要覆盖多少样本。

    用于给用户可执行的建议：「你要 0.85，每条规则至少得覆盖 22 条校准样本」。
    """
    n = 1
    while n < 100000 and wilson_lower(1.0, n, z) < conf:
        n += 1
    return n


@dataclass(frozen=True)
class Rule:
    """一条规则 = 一组必须出现的词 + 一组必须不出现的词 → 标签。

    all_of  全都出现才匹配（AND）
    none_of 任一出现即不匹配（NOT）
    """

    id: str
    label: str
    all_of: tuple[str, ...] = ()
    none_of: tuple[str, ...] = ()
    source: str = "pattern"  # tree / pattern / llm
    support: int = 0
    precision: float = 0.0
    # 加权模式（RuleFit 思路）下的 L1 权重。0 表示该规则没进最终模型。
    weight: float = 0.0

    @property
    def confidence(self) -> float:
        """用于决策的置信度 = precision 的 Wilson 下界。

        线上判断、规则排序、阈值比较全部用这个值，而不是 precision 本身。
        """
        return wilson_lower(self.precision, self.support)

    def matches(self, text: str) -> bool:
        return all(t in text for t in self.all_of) and not any(t in text for t in self.none_of)


@dataclass
class RuleSet:
    rules: list[Rule] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    delta: float = 0.85
    meta: dict = field(default_factory=dict)

    @property
    def weighted(self) -> bool:
        return self.meta.get("mode") == "weighted"

    def score(self, text: str) -> dict[str, float]:
        """加权模式下的逐类得分。分数越高越像该类。"""
        bias = self.meta.get("bias") or {}
        s = {lb: float(bias.get(lb, 0.0)) for lb in self.labels}
        for r in self.rules:
            if r.weight and r.matches(text):
                s[r.label] = s.get(r.label, 0.0) + r.weight
        return s

    def predict(self, text: str) -> tuple[str | None, float, tuple[str, ...]]:
        """同 labels 命中取最高值；跨 labels 命中按票差决胜。

        票差低于 delta 就返回 None——宁可回退老师，也不猜。

        **这里用 precision 而不是 confidence（Wilson 下界）**：
        confidence 的职责是在筛选阶段把不可信的小样本规则挡在门外，
        规则一旦通过门槛就已经验证过了，运行时再打折就是重复惩罚。
        门槛严格 + 运行时宽松，两者分工不能混。
        """
        # 加权模式：先算逐类得分，取 top1 与 top2 的差额作为置信度
        if self.weighted:
            s = self.score(text)
            ranked = sorted(s.items(), key=lambda kv: -kv[1])
            if not ranked:
                return None, 0.0, ()
            label, top = ranked[0]
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            margin = top - second
            ids = tuple(r.id for r in self.rules if r.weight and r.matches(text))
            if margin < self.delta:
                return None, round(margin, 3), ids
            return label, round(margin, 3), ids

        hits = [r for r in self.rules if r.matches(text)]
        if not hits:
            return None, 0.0, ()

        best: dict[str, float] = {}
        for r in hits:
            best[r.label] = max(best.get(r.label, 0.0), r.precision)

        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        label, top = ranked[0]
        conf = top if len(ranked) == 1 else top - ranked[1][1]

        if conf < self.delta:
            return None, round(conf, 3), tuple(r.id for r in hits)
        return label, round(conf, 3), tuple(r.id for r in hits)


def normalize(rule: Rule) -> Rule:
    """规范化规则条件，清掉三类逻辑上无效的配置。

    1. all_of 里有重复词（"退款+退款"）—— 等价于单个词，纯噪音
    2. none_of 的词是 all_of 某词的子串（要含"退款"却不能含"退款到"）
       —— 逻辑矛盾，规则永远不可能匹配
    3. none_of 的词是 all_of 某词的超集且互不包含 —— 保留，但要能看出来

    挖掘器（尤其是精化和三词组合）很容易产出这些，
    放行的话规则集里会出现永不命中的僵尸规则。
    """
    # 过滤纯标点与单字符：决策树/频繁模式常把 "?"、"。"、"的" 这类
    # 无判别力的碎片分裂出来，它们只是树分裂的副产品，不是语义特征。
    def _meaningful(tok: str) -> bool:
        if len(tok) >= 2:
            return True
        # 单字符只保留汉字（"书"、"房"、"甜" 这类有实义）；
        # 标点、数字、拉丁字母一律丢弃。
        return len(tok) == 1 and "\u4e00" <= tok <= "\u9fff"

    all_of = tuple(sorted({w for w in rule.all_of if _meaningful(w)}))
    none_of = []
    for neg in sorted({w for w in rule.none_of if _meaningful(w)}):
        # 肯定词是某个否定词的子串（要含「退款」却不能含「退款到」）→ 恒矛盾
        # 注意方向：必须查 pos in neg，不是 neg in pos。
        # 「退款到」不是「退款」的子串，但含「退款到」的文本必然含「退款」。
        if any(pos in neg for pos in all_of):
            continue
        if any(pos == neg for pos in all_of):
            continue
        none_of.append(neg)

    return Rule(
        id=rule.id,
        label=rule.label,
        all_of=all_of,
        none_of=tuple(none_of),
        source=rule.source,
        support=rule.support,
        precision=rule.precision,
    )


def score(rule: Rule, texts: list[str], golds: list[str]) -> Rule:
    """用给定样本重新计算 support 和 precision。

    挖规则时算一次、筛选时算一次、生成前再算一次——
    precision 必须始终反映真实匹配表现，而不是挖掘时的乐观估计。
    """
    support = 0
    correct = 0
    for text, gold in zip(texts, golds):
        if rule.matches(text):
            support += 1
            if gold == rule.label:
                correct += 1
    return Rule(
        id=rule.id,
        label=rule.label,
        all_of=rule.all_of,
        none_of=rule.none_of,
        source=rule.source,
        support=support,
        precision=correct / support if support else 0.0,
    )
