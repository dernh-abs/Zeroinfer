"""audit 模块的回归测试。

重点守住三件事：
  1. 重复检测不能把不同文本误判成重复（假阳性会让人删掉好数据）
  2. 噪声反查要能区分「真错标」和「语境盲区」
  3. 泄漏检测必须能检出重叠，且不把正常切分判成泄漏
"""

from __future__ import annotations

import types

from zeroinfer import audit as au
from zeroinfer.dataset import Sample


def _s(text: str, label: str = "正面", i: int = 0) -> Sample:
    return Sample(id=str(i), text=text, label=label)


# ── 画像 ────────────────────────────────────────────────────────


def test_profile_counts_dirty_rows():
    samples = [
        _s("正常文本一段"),
        _s(""),
        _s("   "),
        _s("！！！"),
        _s("短文"),  # 2 字，算超短
        _s("长" * 2500),
    ]
    _, dirty = au.profile(samples)
    assert dirty["empty"] == 2  # 空串 + 纯空格
    assert dirty["punct_only"] == 1
    assert dirty["too_short"] == 1
    assert dirty["too_long"] == 1


def test_profile_length_quantiles():
    samples = [_s("x" * n) for n in (1, 2, 3, 4, 100)]
    length, _ = au.profile(samples)
    assert length["min"] == 1
    assert length["max"] == 100
    assert 2 <= length["p50"] <= 4


# ── 完全重复 ────────────────────────────────────────────────────


def test_exact_duplicates_ignores_whitespace():
    samples = [_s("好 开心"), _s("好开心"), _s("好开心 "), _s("完全不同")]
    # 去空白后前三条相同 → 多出 2 条
    assert au.exact_duplicates(samples) == 2


def test_exact_duplicates_zero_when_all_unique():
    samples = [_s(f"独特文本{i}") for i in range(20)]
    assert au.exact_duplicates(samples) == 0


# ── 近似重复 ────────────────────────────────────────────────────


def test_near_duplicates_finds_near_copy():
    base = "这家店的牛肉面汤头很浓，面条劲道，分量也足，下次还会再来"
    texts = [base, base + "！", "完全不相干的一句话，讲的是天气和股票"]

    pairs = au.near_duplicate_pairs(texts)
    assert (0, 1) in pairs
    # 不相干的第三条不能和前两条配对
    assert not any(2 in pair for pair in pairs)


def test_near_duplicates_no_false_positive_on_short_texts():
    texts = ["好", "差", "一般", "还行"]
    assert au.near_duplicate_pairs(texts) == []


def test_near_duplicates_single_row():
    assert au.near_duplicate_pairs([]) == []
    assert au.near_duplicate_pairs(["只有一条"]) == []


# ── 噪声反查 ────────────────────────────────────────────────────


def _fake_rules(mapping: dict[str, tuple[str, float, tuple[str, ...]]], terms: dict[str, list[str]]):
    """构造一个假规则模块：文本 → (标签, 置信度, 规则id)。"""
    mod = types.ModuleType("fake_rules")
    # RULES 的 id 必须来自 terms 的 key，否则 _rule_terms 查不到关键词
    mod.RULES = tuple(
        (rid, "负面", 1.0, 10, tuple(words), (), "pattern")
        for rid, words in terms.items()
    )

    def predict(text: str):
        for key, (label, conf, ids) in mapping.items():
            if key in text:
                return label, conf, ids
        return None, 0.0, ()

    mod.predict = predict
    return mod


def test_noise_detects_label_mismatch():
    rules = _fake_rules({"泪": ("负面", 0.95, ("R01",))}, {"R01": ["泪"]})
    samples = [_s("今天好难过[泪]", "正面"), _s("很开心", "正面")]
    out = au.noise_via_rules(samples, rules)
    assert out["checked"] == 1
    assert out["conflicts"] == 1
    assert out["likely"] == 1


def test_noise_respects_confidence_floor():
    rules = _fake_rules({"泪": ("负面", 0.60, ("R01",))}, {"R01": ["泪"]})
    samples = [_s("今天好难过[泪]", "正面")]
    # 置信度 0.60 低于 0.90 门槛，不算冲突
    assert au.noise_via_rules(samples, rules)["conflicts"] == 0


def test_noise_marks_context_blind_forward():
    """关键词只在 //@ 之后 → 语境盲区，不该算真错标。"""
    rules = _fake_rules({"泪": ("负面", 0.96, ("R01",))}, {"R01": ["泪"]})
    samples = [
        _s("今天真开心[哈哈] //@某人: 好难过[泪]", "正面"),
        _s("[泪] 太难过了", "正面"),  # 关键词在正文 → 真错标
    ]
    out = au.noise_via_rules(samples, rules)
    assert out["conflicts"] == 2
    assert out["context_blind"] == 1
    assert out["likely"] == 1
    # 疑似真错标排在最前面
    assert out["samples"][0]["context_risk"] is False


def test_noise_ratio_uses_likely_not_raw():
    rules = _fake_rules({"泪": ("负面", 0.96, ("R01",))}, {"R01": ["泪"]})
    samples = [_s("好 //@某人: [泪]", "正面") for _ in range(10)]
    out = au.noise_via_rules(samples, rules)
    assert out["conflicts"] == 10
    assert out["ratio"] == 0.0  # 全是语境盲区
    assert out["raw_ratio"] == 1.0


# ── 泄漏 ────────────────────────────────────────────────────────


def test_leakage_detects_shared_row():
    text = "这家酒店的早餐很丰富，房间也干净，位置方便，值得推荐"
    train = [_s(text, i=0), _s("训练集独有内容甲", i=1), _s("训练集独有内容乙", i=2)]
    test = [_s(text, i=3), _s("测试集独有内容丙", i=4)]
    out = au.leakage(train, test)
    assert out["test_hit"] == 1
    assert out["ratio"] == 0.5


def test_leakage_clean_split():
    train = [_s("训练样本一", i=0), _s("训练样本二", i=1)]
    test = [_s("测试样本三", i=2), _s("测试样本四", i=3)]
    out = au.leakage(train, test)
    assert out["test_hit"] == 0


# ── 汇总与退出码 ────────────────────────────────────────────────


def test_run_passes_on_clean_data():
    samples = [_s(f"这是第{i}条正常样本，内容各不相同", "正面" if i % 2 else "负面", i) for i in range(120)]
    report = au.run(samples, path="ok.jsonl")
    assert report.verdict in ("pass", "warn")
    assert report.exit_code == 0


def test_run_fails_on_massive_leak():
    rows = [_s(f"样本内容{i}，各不相同", "正面" if i % 2 else "负面", i) for i in range(120)]
    report = au.run(rows, path="leak.jsonl", test=rows[:60])
    assert report.verdict == "fail"
    assert report.exit_code == 2


def test_run_fails_on_single_label():
    samples = [_s(f"样本{i}", "正面", i) for i in range(120)]
    report = au.run(samples, path="one.jsonl")
    assert any(f.code == "labels" and f.level == "fail" for f in report.findings)


def test_run_survives_non_rule_file():
    """传一个没有 predict() 的普通 .py —— 不能让整份体检崩掉，只降级成 warn。"""
    from pathlib import Path

    # 用包自己的 __init__.py 当"坏规则文件"，避免在沙箱里写临时文件
    not_rules = Path(__file__).resolve().parent.parent / "zeroinfer" / "__init__.py"
    samples = [_s(f"样本{i}", "正面" if i % 2 else "负面", i) for i in range(120)]
    report = au.run(samples, path="x.jsonl", rules_path=not_rules)
    assert any(f.code == "noise" and f.level == "warn" for f in report.findings)
