"""加权规则模式的回归测试。

守三件事：
  1. L1 学出来的权重确实带给规则的分数，负权重也要保留（那是「反例规则」）
  2. margin 语义：top1−top2，低于阈值回退
  3. 生成的产物能脱离 zeroinfer 独立运行（零依赖卖点不能因为换算法丢掉）
"""

from __future__ import annotations

import types

from zeroinfer import codegen
from zeroinfer.rule import Rule, RuleSet


def _ruleset() -> RuleSet:
    """两个类、每条规则带明确权重，方便手算。"""
    rs = RuleSet(
        rules=[
            Rule(id="R1", label="负面", all_of=("泪",), weight=3.0),
            Rule(id="R2", label="负面", all_of=("抓狂",), weight=2.0),
            Rule(id="R3", label="正面", all_of=("嘻嘻",), weight=2.5),
            # 负权重：含「你+哈+爱」反而减正面分（反例规则，硬投票做不到）
            Rule(id="R4", label="正面", all_of=("你", "哈", "爱"), weight=-4.0),
        ],
        labels=["正面", "负面"],
        delta=1.0,
        meta={"mode": "weighted", "bias": {"正面": 0.0, "负面": 0.0}},
    )
    return rs


def test_weighted_score_sums_by_label():
    rs = _ruleset()
    s = rs.score("今天[泪]好难过")
    assert s["负面"] == 3.0
    assert s["正面"] == 0.0


def test_weighted_score_respects_negative_weight():
    rs = _ruleset()
    s = rs.score("嘻嘻 你哈爱")
    # 正面 2.5（嘻嘻） + (-4.0)（你哈爱）= -1.5
    assert s["正面"] == -1.5


def test_weighted_predict_returns_margin():
    rs = _ruleset()
    label, margin, ids = rs.predict("今天[泪]好难过")
    assert label == "负面"
    assert margin == 3.0  # 3.0 - 0.0
    assert "R1" in ids


def test_weighted_predict_abstains_on_tie_or_low_margin():
    rs = _ruleset()
    rs.delta = 5.0  # 抬高阈值，3.0 的 margin 就不够
    label, margin, _ = rs.predict("今天[泪]好难过")
    assert label is None
    assert margin == 3.0


def test_weighted_predict_no_hit_returns_zero():
    rs = _ruleset()
    label, margin, ids = rs.predict("完全不相干的一句话")
    assert label is None
    assert margin == 0.0
    assert ids == ()


def test_codegen_weighted_product_is_standalone():
    """生成的 rules.py 必须能脱离 zeroinfer 跑——这是核心卖点。

    用 exec 而不是 importlib：固定模块名会撞 sys.modules 缓存，
    导致第二次运行拿到上次的旧模块（曾因此偶发失败）。
    """
    rs = _ruleset()
    code = codegen.generate(
        rs, {"task": "测试", "teacher": "none", "coverage": 0.9, "retained": 0.98}
    )
    ns: dict = {}
    exec(compile(code, "<rules_test>", "exec"), ns)  # 产物在空命名空间里自证零依赖

    label, margin, _ = ns["predict"]("今天[泪]好难过")
    assert label == "负面"
    assert margin == 3.0

    detail = ns["explain"]("今天[泪]好难过")
    assert detail[0]["id"] == "R1"
    assert detail[0]["weight"] == 3.0


def test_codegen_weighted_sorts_by_abs_weight():
    """产物顺序 = 审计优先级：权重绝对值大的排前面。"""
    rs = _ruleset()
    code = codegen.generate(rs, {"task": "排序", "coverage": 0.9, "retained": 0.98})
    # R4 权重 -4.0 绝对值最大，应该出现在 R3(2.5) 之前
    assert code.index("'R4'") < code.index("'R3'")


def test_rule_default_weight_is_zero():
    """默认权重 0 —— 旧产物（硬投票）不受影响。"""
    r = Rule(id="R1", label="正面", all_of=("好",))
    assert r.weight == 0.0
