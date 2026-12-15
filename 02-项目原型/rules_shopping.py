"""rules.py —— 由 zeroinfer fit 生成

任务    电商商品类目10分类
老师    label
生成    2026-12-10
指标    直出准确率 97.6% / 直出率 40.4% / 规则 9 条
依赖    无。仅使用 Python 标准库。

这是「资产」本身：能读、能改、能 diff、能塞进任何项目、断网也能跑。
"""

from __future__ import annotations

import math

DELTA = 0.9
LABELS = ('书籍', '平板', '手机', '水果', '洗发水', '热水器', '蒙牛', '衣服', '计算机', '酒店')

# (id, 标签, 准确率, 覆盖样本数, 必须全部出现, 任一出现则不匹配, 来源)
RULES = (
    ('R01', '蒙牛', 1.000, 299, ('蒙牛',), (), 'tree'),
    ('R02', '酒店', 1.000, 191, ('酒店',), ('蒙牛',), 'tree'),
    ('R03', '衣服', 0.991, 107, ('裤子',), ('本书', '苹果', '蒙牛', '酒店'), 'tree'),
    ('R04', '书籍', 0.949, 257, ('书',), (), 'pattern'),
    ('R05', '酒店', 0.947, 209, ('房',), (), 'pattern'),
    ('R06', '水果', 0.955, 134, ('苹果',), ('华为', '本书', '蒙牛', '酒店'), 'tree'),
    ('R07', '酒店', 0.955, 88, ('不错', '住'), (), 'pattern'),
    ('R08', '水果', 0.931, 102, ('甜',), (), 'pattern'),
    ('R09', '衣服', 0.919, 148, ('穿',), (), 'pattern'),
)


def wilson_lower(p, n, z=1.96):
    """准确率的 Wilson 置信下界——按样本量打折，避免小样本规则虚高。

    覆盖 3 条全对 (p=1.0, n=3)  → 0.438，基本不可信
    覆盖 50 条全对 (p=1.0, n=50) → 0.929，可信
    """
    if n <= 0:
        return 0.0
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - margin)


# 预计算每条规则的置信度，避免每次推理重复计算
CONF = tuple(wilson_lower(r[2], r[3]) for r in RULES)


def predict(text: str):
    """返回 (标签, 置信度, 命中规则 id)。

    置信度低于 DELTA 时标签为 None，调用方应回退给老师模型。

    这里用 precision 点估计而非 CONF（Wilson 下界）：置信下界的职责是在
    生成阶段把不可信的小样本规则挡在门外，规则一旦被选中就已验证过，
    运行时再打折就是重复惩罚。CONF 仍保留供 explain() 审计。
    """
    hits = [i for i, r in enumerate(RULES)
            if all(t in text for t in r[4]) and not any(t in text for t in r[5])]
    if not hits:
        return None, 0.0, ()

    best = {}
    for i in hits:
        lb = RULES[i][1]
        best[lb] = max(best.get(lb, 0.0), RULES[i][2])

    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    label, top = ranked[0]
    conf = top if len(ranked) == 1 else top - ranked[1][1]

    if conf < DELTA:
        return None, round(conf, 3), tuple(RULES[i][0] for i in hits)
    return label, round(conf, 3), tuple(RULES[i][0] for i in hits)


def explain(text: str):
    """逐条列出命中的规则及其置信度来源，供人工审计。"""
    out = []
    for i, r in enumerate(RULES):
        if all(t in text for t in r[4]) and not any(t in text for t in r[5]):
            out.append({
                "id": r[0], "label": r[1],
                "precision": r[2], "support": r[3],
                "confidence": round(CONF[i], 3), "source": r[6],
            })
    return out


if __name__ == "__main__":
    samples = [
        "示例文本"
    ]

    def _pad(s, width):
        """按显示宽度补空格：中文占 2 列，Python 的 :<30 按字符数算会错位。"""
        shown = sum(2 if ord(c) > 127 else 1 for c in s)
        return s + " " * max(0, width - shown)

    print(_pad("输入", 32) + _pad("规则", 10) + _pad("置信度", 10) + "命中")
    print("-" * 72)
    for text in samples:
        label, conf, ids = predict(text)
        shown = label if label is not None else "→回退"
        print(_pad(text, 32) + _pad(shown, 10) + _pad(str(conf), 10) + (",".join(ids) or "-"))
