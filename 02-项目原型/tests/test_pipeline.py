"""生成产物与数据切分的测试。

产物必须零第三方依赖 —— 这不是洁癖，是「资产可带走」的技术前提。
所以这里直接扫描生成代码里的 import。
"""

from __future__ import annotations

import ast
import re

import pytest

from zeroinfer import codegen
from zeroinfer.dataset import Sample, stratified_split
from zeroinfer.rule import Rule, RuleSet

STDLIB_OK = {
    "__future__", "math", "json", "re", "sys", "os", "collections",
    "dataclasses", "itertools", "typing", "datetime", "pathlib",
}


def _make_ruleset() -> RuleSet:
    return RuleSet(
        rules=[
            Rule("R01", "退款", ("退款",), ("闪退",), "pattern", 17, 1.0),
            Rule("R02", "物流", ("快递",), (), "pattern", 16, 1.0),
        ],
        labels=["退款", "物流"],
        delta=0.85,
    )


class TestCodegen:
    def test_generated_code_parses(self):
        """生成器自己都不能保证语法合法，产物就不可信。"""
        code = codegen.generate(_make_ruleset(), {"task": "测试", "samples": ["退款"]})
        ast.parse(code)  # 语法错误会抛异常

    def test_only_stdlib_imports(self):
        """零第三方依赖是硬约束，出现 sklearn / jieba 就失败。"""
        code = codegen.generate(_make_ruleset(), {"task": "测试", "samples": []})
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root in STDLIB_OK, f"产物引入了非标准库：{root}"
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                assert root in STDLIB_OK, f"产物引入了非标准库：{root}"

    def test_generated_code_is_executable(self):
        """产物必须能真的跑起来，并给出正确结论。"""
        code = codegen.generate(_make_ruleset(), {"task": "测试", "samples": []})
        ns: dict = {}
        exec(compile(code, "rules.py", "exec"), ns)

        label, conf, ids = ns["predict"]("我要退款")
        assert label == "退款"
        assert ids == ("R01",)

        label, _conf, _ids = ns["predict"]("今天天气不错")
        assert label is None  # 无规则命中 → 回退

    def test_explain_audit_function_exists(self):
        """explain() 是人工审计的入口，不能丢。"""
        code = codegen.generate(_make_ruleset(), {"task": "测试", "samples": []})
        ns: dict = {}
        exec(compile(code, "rules.py", "exec"), ns)
        detail = ns["explain"]("我要退款")
        assert len(detail) == 1
        assert detail[0]["id"] == "R01"
        assert "confidence" in detail[0]

    def test_wilson_in_generated_code_matches_library(self):
        """产物里的 wilson_lower 必须和训练端一致，否则线上线下两套标准。"""
        from zeroinfer.rule import wilson_lower

        code = codegen.generate(_make_ruleset(), {"task": "测试", "samples": []})
        ns: dict = {}
        exec(compile(code, "rules.py", "exec"), ns)
        for p, n in ((1.0, 17), (0.895, 19), (0.5, 8)):
            assert ns["wilson_lower"](p, n) == pytest.approx(wilson_lower(p, n), abs=1e-9)


class TestStratifiedSplit:
    def _samples(self) -> list[Sample]:
        out = []
        for lb, n in (("A", 30), ("B", 20), ("C", 10)):
            for i in range(n):
                out.append(Sample(f"{lb}{i}", f"文本{lb}{i}", lb))
        return out

    def test_every_split_keeps_all_labels(self):
        """校准集和测试集缺类别的话，置信度阈值会在缺失类别上失效。"""
        mine, calib, test = stratified_split(self._samples())
        for part in (mine, calib, test):
            assert {s.label for s in part} == {"A", "B", "C"}

    def test_no_sample_duplicated(self):
        samples = self._samples()
        mine, calib, test = stratified_split(samples)
        ids = [s.id for s in mine + calib + test]
        assert len(ids) == len(set(ids)) == len(samples)

    def test_ratios_roughly_respected(self):
        mine, calib, test = stratified_split(self._samples(), ratios=(0.6, 0.2, 0.2))
        total = len(self._samples())
        assert abs(len(mine) / total - 0.6) < 0.15
        assert abs(len(test) / total - 0.2) < 0.15
