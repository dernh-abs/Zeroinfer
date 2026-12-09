"""路径 B：判别式频繁模式挖掘。

决策树只能一次分裂一个词，拿不到「退款 + 没收到」这种组合条件。
这里直接枚举 1~2 词组合，用倒排索引做集合交集算置信度。

置信度 = P(标签 | 词组全部出现)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

from ..rule import MIN_SUPPORT, Rule
from .tree import tokenize


def mine(
    texts: list[str],
    golds: list[str],
    labels: list[str],
    min_precision: float = 0.6,
    max_terms: int = 3,
    top_words: int = 500,
) -> list[Rule]:
    """挖掘阶段的 min_precision 故意放宽到 0.6。

    候选阶段宁可多要：真正的把关在 selector 里，
    用没参与挖掘的校准集重算 precision 后再筛。
    在挖掘集上就卡 0.8，会把大量有潜力的组合直接扔掉。
    """
    doc_words = [set(tokenize(t)) for t in texts]

    # 倒排索引：词 → 出现该词的样本下标
    inverted: dict[str, set[int]] = defaultdict(set)
    for i, ws in enumerate(doc_words):
        for w in ws:
            inverted[w].add(i)

    doc_freq = Counter({w: len(ids) for w, ids in inverted.items()})
    candidates = [w for w, _ in doc_freq.most_common(top_words) if doc_freq[w] >= MIN_SUPPORT]

    rules: list[Rule] = []
    counter = 0

    for label in labels:
        label_docs = {i for i, g in enumerate(golds) if g == label}
        if len(label_docs) < MIN_SUPPORT:
            continue

        # 单个词
        for w in candidates:
            docs = inverted[w]
            if len(docs) < MIN_SUPPORT:
                continue
            prec = len(docs & label_docs) / len(docs)
            if prec >= min_precision:
                counter += 1
                rules.append(
                    Rule(f"P{counter:03d}", label, (w,), (), "pattern", len(docs), prec)
                )

        # 词组：只在「与该标签共现最多」的词里枚举，控制组合爆炸
        if max_terms < 2:
            continue
        co = Counter()
        for i in label_docs:
            co.update(doc_words[i] & set(candidates))
        seed = [w for w, _ in co.most_common(40) if doc_freq[w] >= MIN_SUPPORT]

        for w1, w2 in combinations(seed, 2):
            docs = inverted[w1] & inverted[w2]
            if len(docs) < MIN_SUPPORT:
                continue
            prec = len(docs & label_docs) / len(docs)
            if prec >= min_precision:
                counter += 1
                rules.append(
                    Rule(f"P{counter:03d}", label, (w1, w2), (), "pattern", len(docs), prec)
                )

        # 三词组合：种子收紧到 25 个，C(25,3)=2300，仍可接受
        if max_terms < 3:
            continue
        seed3 = seed[:25]
        for w1, w2, w3 in combinations(seed3, 3):
            docs = inverted[w1] & inverted[w2] & inverted[w3]
            if len(docs) < MIN_SUPPORT:
                continue
            prec = len(docs & label_docs) / len(docs)
            if prec >= min_precision:
                counter += 1
                rules.append(
                    Rule(f"P{counter:03d}", label, (w1, w2, w3), (), "pattern", len(docs), prec)
                )

    return rules


def refine(
    rules: list[Rule],
    texts: list[str],
    golds: list[str],
    labels: list[str],
    target: float = 0.95,
    top_neg: int = 30,
) -> list[Rule]:
    """规则精化：给高覆盖但准确率差一点点的规则补一个否定条件。

    典型场景：「退款」覆盖 34 条但准确率 0.941，卡在 0.95 门槛下。
    加上「AND NOT 快递」后准确率到 1.0，覆盖只掉一点——这类规则
    才是覆盖率的主力，纯肯定条件的模式挖掘永远生成不出来。

    否定词只从「其他标签的高频词」里挑，避免组合爆炸。
    """
    doc_words = [set(tokenize(t)) for t in texts]
    inverted: dict[str, set[int]] = defaultdict(set)
    for i, ws in enumerate(doc_words):
        for w in ws:
            inverted[w].add(i)

    all_docs = set(range(len(texts)))
    label_docs = {lb: {i for i, g in enumerate(golds) if g == lb} for lb in labels}

    out = list(rules)
    added = 0

    for r in rules:
        if r.precision >= target or not r.all_of:
            continue

        try:
            base = set.intersection(*(inverted[w] for w in r.all_of))
        except KeyError:
            continue
        if len(base) < MIN_SUPPORT:
            continue

        others = all_docs - label_docs[r.label]

        # 干扰词：在这条规则覆盖到、但标签不符的样本里出现最多的词
        interference = Counter()
        for i in others & base:
            interference.update(doc_words[i])

        for neg, _ in interference.most_common(top_neg):
            docs = base - inverted[neg]
            if len(docs) < MIN_SUPPORT:
                continue
            prec = len(docs & label_docs[r.label]) / len(docs)
            if prec >= target and prec > r.precision:
                added += 1
                out.append(
                    Rule(
                        id=f"{r.id}n",
                        label=r.label,
                        all_of=r.all_of,
                        none_of=(neg,),
                        source="pattern",
                        support=len(docs),
                        precision=prec,
                    )
                )
                break  # 一条基础规则只补一个否定词

    return out
