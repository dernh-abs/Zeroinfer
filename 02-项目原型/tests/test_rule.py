"""质量命脉的回归测试。

只测三样最容易悄悄坏掉的东西：
  1. Wilson 下界 —— 置信度体系的数学基础
  2. normalize   —— 僵尸规则的清理
  3. 投票与回退   —— 跨标签冲突时的决胜逻辑
"""

from __future__ import annotations

import pytest

from zeroinfer.rule import Rule, RuleSet, min_support_for, normalize, score, wilson_lower


# ── Wilson 下界 ────────────────────────────────────────────────
class TestWilson:
    def test_all_correct_matches_closed_form(self):
        """全对时下界退化为 n/(n+3.84)，这是文档里写的性质。"""
        for n in (3, 10, 22, 50, 300):
            assert wilson_lower(1.0, n) == pytest.approx(n / (n + 3.8416), abs=1e-4)

    def test_zero_support_is_zero(self):
        assert wilson_lower(1.0, 0) == 0.0
        assert wilson_lower(0.5, 0) == 0.0

    def test_small_sample_penalized(self):
        """同样全对，覆盖 3 条远不如覆盖 50 条可信。"""
        assert wilson_lower(1.0, 3) < 0.5
        assert wilson_lower(1.0, 50) > 0.9

    def test_monotonic_in_support(self):
        """样本越多，下界越高。"""
        vals = [wilson_lower(0.9, n) for n in (5, 20, 100, 500)]
        assert vals == sorted(vals)

    def test_min_support_for_is_consistent(self):
        """min_support_for 返回的 n 必须刚好跨过门槛。"""
        for conf in (0.6, 0.85, 0.9):
            n = min_support_for(conf)
            assert wilson_lower(1.0, n) >= conf
            assert wilson_lower(1.0, n - 1) < conf


# ── 规则规范化 ──────────────────────────────────────────────────
class TestNormalize:
    def test_removes_duplicate_all_of(self):
        """「退款+退款」等价于「退款」，重复词是噪音。"""
        r = normalize(Rule("X", "退款", ("退款", "退款"), ()))
        assert r.all_of == ("退款",)

    def test_drops_contradictory_none_of(self):
        """要含「退款」却不能含「退款到」—— 规则永不可能匹配。"""
        r = normalize(Rule("X", "退款", ("退款",), ("退款到",)))
        assert r.none_of == ()

    def test_keeps_valid_none_of(self):
        """「退货」AND NOT「到退款」逻辑成立，否定条件要保留。"""
        r = normalize(Rule("X", "退款", ("退货",), ("到退款",)))
        assert r.none_of == ("到退款",)
        assert r.all_of == ("退货",)

    def test_sorts_conditions(self):
        """条件排序后去重才能生效。"""
        a = normalize(Rule("X", "A", ("b", "a"), ()))
        b = normalize(Rule("Y", "A", ("a", "b"), ()))
        assert a.all_of == b.all_of


# ── 匹配与投票 ──────────────────────────────────────────────────
class TestMatching:
    def test_all_of_requires_every_word(self):
        r = Rule("X", "退款", ("退款", "没到"), ())
        assert r.matches("退款三天了没到账")
        assert not r.matches("退款已到账")

    def test_none_of_blocks(self):
        r = Rule("X", "退款", ("退款",), ("快递",))
        assert r.matches("我要退款")
        assert not r.matches("退款申请了但快递没收到")


class TestVoting:
    def _ruleset(self) -> RuleSet:
        return RuleSet(
            rules=[
                Rule("R1", "退款", ("退款",), (), support=50, precision=1.0),
                Rule("R2", "物流", ("快递",), (), support=40, precision=1.0),
            ],
            labels=["退款", "物流"],
            delta=0.85,
        )

    def test_single_hit_returns_label(self):
        label, conf, ids = self._ruleset().predict("我要退款")
        assert label == "退款"
        assert conf == 1.0
        assert ids == ("R1",)

    def test_no_hit_falls_back(self):
        label, conf, ids = self._ruleset().predict("今天天气不错")
        assert label is None
        assert conf == 0.0
        assert ids == ()

    def test_cross_label_conflict_falls_back(self):
        """两个标签都命中且票差为 0 —— 必须回退，不能瞎猜。"""
        label, conf, ids = self._ruleset().predict("退款和快递都有问题")
        assert label is None
        assert conf == 0.0
        assert set(ids) == {"R1", "R2"}

    def test_conflict_resolved_when_gap_exceeds_delta(self):
        """票差超过 δ 时可以决胜。"""
        rs = RuleSet(
            rules=[
                Rule("R1", "退款", ("退款",), (), support=50, precision=1.0),
                Rule("R2", "物流", ("快递",), (), support=40, precision=0.6),
            ],
            labels=["退款", "物流"],
            delta=0.2,
        )
        label, conf, _ = rs.predict("退款和快递都有问题")
        assert label == "退款"
        assert conf == pytest.approx(0.4)


# ── 打分 ────────────────────────────────────────────────────────
class TestScore:
    def test_precision_reflects_actual_matches(self):
        """precision 必须按真实匹配重算，不能沿用挖掘时的乐观值。"""
        r = Rule("X", "退款", ("退款",), ())
        texts = ["我要退款", "申请退款", "退款没到", "快递没收到"]
        golds = ["退款", "退款", "物流", "物流"]
        s = score(r, texts, golds)
        assert s.support == 3
        assert s.precision == pytest.approx(2 / 3)

    def test_unmatched_rule_has_zero_precision(self):
        s = score(Rule("X", "退款", ("不存在",), ()), ["abc"], ["退款"])
        assert s.support == 0
        assert s.precision == 0.0
