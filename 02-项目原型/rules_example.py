"""rules.py —— 由 zeroinfer fit 生成（示例产物）

任务    电商工单分类（4 类）
老师    qwen-turbo @ 2026-12-08
指标    准确率保留 96.1% / 规则直出率 74.0% / P99 0.4ms / 成本 -76%
依赖    无。仅使用 Python 标准库。

这个文件是「资产」本身：可以读、可以改、可以 diff、可以塞进任何项目、
断网也能跑。工具跑完就扔了，它留下。
"""

from __future__ import annotations

from dataclasses import dataclass, field

DELTA = 0.85  # 置信度阈值，由校准集扫描确定


# ── 词表（由路径 B 频繁模式挖掘产出）─────────────────────────────
LEXICON = {
    "refund":    ["退款", "退货", "退钱", "申请退", "退给我"],
    "logistics": ["快递", "物流", "没收到", "发货", "签收", "配送"],
    "fault":     ["报错", "闪退", "打不开", "卡死", "黑屏", "登录不上"],
    "slow":      ["一直没", "迟迟", "三天了", "好几天"],
}


# ── 规则集（路径 A+B+C 候选 103 条 → 贪心覆盖保留 8 条）──────────
@dataclass(frozen=True)
class Rule:
    id: str
    label: str
    precision: float          # 校准集上的准确率
    support: int              # 覆盖样本数
    all_of: tuple = ()        # 必须命中的词表
    none_of: tuple = ()       # 必须不命中的词表
    source: str = "pattern"   # tree / pattern / llm


RULES: tuple[Rule, ...] = (
    Rule("R07", "故障", 0.984, 52, ("fault",), ("refund",), "tree"),
    Rule("R01", "退款", 0.978, 92, ("refund",), ("logistics",), "pattern"),
    Rule("R04", "退款", 0.957, 46, ("refund", "slow"), (), "pattern"),
    Rule("R02", "故障", 0.962, 84, ("fault",), (), "tree"),
    Rule("R03", "物流", 0.955, 71, ("logistics",), ("refund",), "pattern"),
    Rule("R05", "物流", 0.931, 38, ("logistics", "slow"), (), "llm"),
    Rule("R06", "退款", 0.912, 61, ("refund",), (), "tree"),
    Rule("R08", "物流", 0.889, 44, ("logistics",), (), "tree"),
)


# ── 匹配 ────────────────────────────────────────────────────────
def _all(text: str, keys: tuple) -> bool:
    """keys 里每个词表都必须命中。空元组视为「无约束」。"""
    return all(any(w in text for w in LEXICON[k]) for k in keys)


def _any(text: str, keys: tuple) -> bool:
    """keys 里任一词表命中即返回 True。空元组返回 False。"""
    return any(any(w in text for w in LEXICON[k]) for k in keys)


def _matched(text: str) -> list[Rule]:
    return [r for r in RULES if _all(text, r.all_of) and not _any(text, r.none_of)]


# ── 推理（纯函数，无副作用，无外部调用）──────────────────────────
def predict(text: str) -> tuple[str | None, float, tuple[str, ...]]:
    """返回 (标签, 置信度, 命中规则 id)。

    置信度低于 DELTA 时标签为 None，调用方应回退给老师模型。
    """
    rules = _matched(text)
    if not rules:
        return None, 0.0, ()

    # 同一标签取最高 precision；不同标签按票差决胜
    best: dict[str, float] = {}
    for r in rules:
        best[r.label] = max(best.get(r.label, 0.0), r.precision)

    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    label, top = ranked[0]
    confidence = top if len(ranked) == 1 else top - ranked[1][1]

    if confidence < DELTA:
        return None, round(confidence, 3), tuple(r.id for r in rules)
    return label, round(confidence, 3), tuple(r.id for r in rules)


# ── 自测 ────────────────────────────────────────────────────────
if __name__ == "__main__":
    cases = [
        ("申请退款三天了还没到账", "退款"),
        ("快递显示已签收但我没收到", "物流"),
        ("App 一打开就闪退", "故障"),
        ("登录不上，一直提示报错", "故障"),
        ("退货申请提交一周了，迟迟没处理", "退款"),
        ("物流一直没更新，配送到哪了", "物流"),
        ("你们这产品挺好用的，就是有点贵", None),   # 长尾 → 回退
        ("想问一下怎么改收货地址", None),            # 长尾 → 回退
    ]

    print(f"{'输入':<28}{'规则':<8}{'置信度':<9}{'命中'}")
    print("-" * 64)
    for text, expect in cases:
        label, conf, ids = predict(text)
        mark = "→回退" if label is None else label
        print(f"{text:<28}{mark:<8}{conf:<9}{','.join(ids) or '-'}")

    # 冲突演示：退款词与物流词同时出现
    print()
    print("冲突案例：", predict("退款申请了但快递没收到"))
    print("（票差 0.023 < DELTA 0.85，判为拿不准 → 回退老师）")
