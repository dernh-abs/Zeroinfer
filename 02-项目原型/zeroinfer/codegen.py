"""生成零依赖的 rules.py。

产物要求：单文件、只用标准库、可读可改可 diff。
生成后用 ast.parse 校验语法——生成器自己都不能保证合法，产物就不可信。
"""

from __future__ import annotations

import ast
from datetime import date
from string import Template

from .rule import RuleSet

HEADER = '''"""rules.py —— 由 zeroinfer fit 生成

任务    {task}
老师    {teacher}
生成    {today}
指标    直出准确率 {retained:.1%} / 直出率 {coverage:.1%} / 规则 {n_rules} 条
依赖    无。仅使用 Python 标准库。

这是「资产」本身：能读、能改、能 diff、能塞进任何项目、断网也能跑。
"""

from __future__ import annotations

import math

DELTA = {delta}
LABELS = {labels}

# (id, 标签, 准确率, 覆盖样本数, 必须全部出现, 任一出现则不匹配, 来源)
RULES = (
{rules}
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

    best = {{}}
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
            out.append({{
                "id": r[0], "label": r[1],
                "precision": r[2], "support": r[3],
                "confidence": round(CONF[i], 3), "source": r[6],
            }})
    return out


if __name__ == "__main__":
    samples = [
{samples}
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
'''


WEIGHTED_HEADER = Template(r'''"""rules.py —— 由 zeroinfer fit 生成（加权规则模式）

任务    $task
老师    $teacher
生成    $today
指标    直出准确率 $precision / 直出率 $coverage / 规则 $n_rules 条
方法    RuleFit 思路：每条规则是一个 0/1 特征，权重由 L1 逻辑回归学得
依赖    无。仅使用 Python 标准库。

这是「资产」本身：能读、能改、能 diff、能塞进任何项目、断网也能跑。

怎么审计：RULES 按权重绝对值降序 —— 前几条决定大部分判定。
         想知道一条样本为什么被判成某类，调 explain(text)。
"""

from __future__ import annotations

DELTA = $delta          # margin 阈值：top1 与 top2 的差额低于它就让调用方回退
LABELS = $labels
BIAS = $bias

# (id, 权重, 标签, 必须全部出现, 任一出现则不匹配, 来源)
RULES = (
$rules
)


def score(text: str) -> dict:
    """逐类加分。分数越高越像该类。

    一条规则只给它自己的标签加分，所以「含泪」只推高负面分。
    """
    s = dict(BIAS)
    for r in RULES:
        if all(t in text for t in r[3]) and not any(t in text for t in r[4]):
            s[r[2]] = s.get(r[2], 0.0) + r[1]
    return s


def predict(text: str):
    """返回 (标签, margin, 命中规则 id)。

    margin = 第一名的分 - 第二名的分。低于 DELTA 时标签为 None，
    调用方应回退给老师模型——宁可回退，也不猜。
    """
    s = score(text)
    order = sorted(s.items(), key=lambda kv: -kv[1])
    if not order:
        return None, 0.0, ()

    label, top = order[0]
    second = order[1][1] if len(order) > 1 else 0.0
    margin = top - second

    ids = tuple(
        r[0] for r in RULES
        if all(t in text for t in r[3]) and not any(t in text for t in r[4])
    )
    if margin < DELTA:
        return None, round(margin, 3), ids
    return label, round(margin, 3), ids


def explain(text: str, top: int = 5) -> list:
    """列出对本次判定贡献最大的几条规则，供人工审计。

    为什么只给 top 5：一份规则集可能上百条，审计者关心的是
    「这条判定主要靠什么」，不是全部。完整清单直接读 RULES。
    """
    hits = []
    for r in RULES:
        if all(t in text for t in r[3]) and not any(t in text for t in r[4]):
            hits.append(
                {"id": r[0], "label": r[2], "weight": round(r[1], 3), "source": r[5]}
            )
    hits.sort(key=lambda h: -abs(h["weight"]))
    return hits[:top]


if __name__ == "__main__":
    samples = [
$samples
    ]

    def _pad(s, width):
        """按显示宽度补空格：中文占 2 列，:<n 按字符数算会错位。"""
        shown = sum(2 if ord(c) > 127 else 1 for c in s)
        return s + " " * max(0, width - shown)

    print(_pad("输入", 32) + _pad("判定", 10) + _pad("margin", 10) + "主要依据")
    print("-" * 78)
    for text in samples:
        label, margin, _ids = predict(text)
        shown = label if label is not None else "→回退"
        why = explain(text, top=2)
        brief = ",".join(f"{h['id']}({h['weight']:+.2f})" for h in why) or "-"
        print(_pad(text, 32) + _pad(shown, 10) + _pad(str(margin), 10) + brief)
''')


def generate(rs: RuleSet, meta: dict) -> str:
    if rs.weighted:
        return _generate_weighted(rs, meta)

    rule_lines = []
    for r in rs.rules:
        rule_lines.append(
            "    ({!r}, {!r}, {:.3f}, {}, {!r}, {!r}, {!r}),".format(
                r.id, r.label, r.precision, r.support, r.all_of, r.none_of, r.source
            )
        )

    samples = meta.get("samples") or []
    sample_lines = ["        {!r},".format(s) for s in samples[:8]]

    code = HEADER.format(
        task=meta.get("task", "未命名任务"),
        teacher=meta.get("teacher", "未知"),
        today=date.today().isoformat(),
        retained=meta.get("retained", 0.0),
        coverage=meta.get("coverage", 0.0),
        n_rules=len(rs.rules),
        delta=rs.delta,
        labels=tuple(rs.labels),
        rules="\n".join(rule_lines) or "    # 没有规则通过筛选",
        samples="\n".join(sample_lines) or '        "示例文本"',
    )

    ast.parse(code)  # 语法校验：生成器自己都不能保证合法，产物就不可信
    return code

def _generate_weighted(rs: RuleSet, meta: dict) -> str:
    """加权模式的产物：RULES 带权重，按 |权重| 降序（顺序即审计优先级）。"""
    rule_lines = []
    # 按 |权重| 降序：产物的顺序就是审计优先级，前几条决定大部分判定
    for r in sorted(rs.rules, key=lambda x: -abs(x.weight)):
        rule_lines.append(
            "    ({!r}, {:>7.3f}, {!r}, {!r}, {!r}, {!r}),".format(
                r.id, r.weight, r.label, r.all_of, r.none_of, r.source
            )
        )

    samples = meta.get("samples") or []
    sample_lines = ["        {!r},".format(s) for s in samples[:8]]

    bias = rs.meta.get("bias") or {lb: 0.0 for lb in rs.labels}
    bias_str = "{" + ", ".join("{!r}: {}".format(lb, round(float(v), 4)) for lb, v in bias.items()) + "}"

    code = WEIGHTED_HEADER.substitute(
        task=meta.get("task", "未命名任务"),
        teacher=meta.get("teacher", "未知"),
        today=date.today().isoformat(),
        precision="{:.1%}".format(meta.get("retained", 0.0)),
        coverage="{:.1%}".format(meta.get("coverage", 0.0)),
        n_rules=len(rs.rules),
        delta=round(float(rs.delta), 4),
        labels=tuple(rs.labels),
        bias=bias_str,
        rules="\n".join(rule_lines) or "    # 没有规则通过筛选",
        samples="\n".join(sample_lines) or '        "示例文本"',
    )

    ast.parse(code)
    return code
