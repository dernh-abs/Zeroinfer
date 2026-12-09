"""评估：规则集在独立测试集上的真实表现。

指标口径（比赛答辩时会被追问，必须说清）：
  直出率    = 规则给出结论的样本占比
  直出准确率 = 在给出结论的样本里判对的比例
  整体准确率 = (直出且正确 + 回退且老师正确) / 全部
  准确率保留 = 规则直出准确率 / 老师准确率
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .rule import RuleSet


@dataclass
class EvalResult:
    n: int
    n_direct: int
    coverage: float
    precision: float
    fallback_precision: float | None = None
    overall: float | None = None
    teacher_accuracy: float | None = None
    retained: float | None = None
    per_label: dict = field(default_factory=dict)
    confusion: dict = field(default_factory=dict)
    worst_rules: list = field(default_factory=list)


def evaluate(
    rs: RuleSet,
    texts: list[str],
    golds: list[str],
    teacher_preds: list[str] | None = None,
) -> EvalResult:
    n = len(texts)
    n_direct = 0
    n_direct_correct = 0
    confusion: dict[str, dict[str, int]] = {}
    per_label_hit: dict[str, list[int]] = {}

    for text, gold in zip(texts, golds):
        label, _conf, _ids = rs.predict(text)
        pred = label if label is not None else "→回退"
        confusion.setdefault(gold, {})
        confusion[gold][pred] = confusion[gold].get(pred, 0) + 1

        if label is not None:
            n_direct += 1
            hit = label == gold
            if hit:
                n_direct_correct += 1
            stat = per_label_hit.setdefault(gold, [0, 0])
            stat[1] += 1
            stat[0] += int(hit)

    result = EvalResult(
        n=n,
        n_direct=n_direct,
        coverage=n_direct / n if n else 0.0,
        precision=n_direct_correct / n_direct if n_direct else 0.0,
        per_label={
            lb: {
                "direct": s[1],
                "precision": s[0] / s[1] if s[1] else 0.0,
            }
            for lb, s in per_label_hit.items()
        },
        confusion=confusion,
    )

    if teacher_preds is not None:
        t_correct = sum(p == g for p, g in zip(teacher_preds, golds))
        result.teacher_accuracy = t_correct / n if n else 0.0

        # 回退样本里老师判对的比例
        fb = [(p, g, t) for p, g, t in zip([rs.predict(x)[0] for x in texts], golds, teacher_preds) if p is None]
        if fb:
            result.fallback_precision = sum(t == g for _, g, t in fb) / len(fb)
            result.overall = (n_direct_correct + sum(t == g for _, g, t in fb)) / n

        direct_teacher_correct = sum(
            teacher_preds[i] == golds[i]
            for i, text in enumerate(texts)
            if rs.predict(text)[0] is not None
        )
        direct_teacher_total = sum(rs.predict(text)[0] is not None for text in texts)
        if direct_teacher_total:
            teacher_direct_accuracy = direct_teacher_correct / direct_teacher_total
            if teacher_direct_accuracy:
                result.retained = result.precision / teacher_direct_accuracy

    result.worst_rules = sorted(rs.rules, key=lambda r: r.precision)[:5]
    return result
