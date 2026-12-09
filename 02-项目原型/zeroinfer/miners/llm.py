"""路径 C：让老师自己解释判别依据。

前两路只能挖出「词级组合」，挖不出「这类话虽然没关键词但语气像投诉」。
这一路换个思路：把现有规则覆盖不到的边界样本丢给大模型，
让它说出判别依据，解析成候选规则。

**核心原则：大模型当规则作者，统计验证当裁判。**
老师说的规则一律先在数据上算 support / precision，
不成立的直接丢弃——它编出来的规则不能信。

为什么不让它直接产出全部规则？因为它会过度泛化，
说一堆「语气委婉」这种无法落成代码的话。
"""

from __future__ import annotations

import json
import re

from ..rule import MIN_SUPPORT, Rule, score
from ..teacher import Teacher

SYSTEM_PROMPT = """你是规则提取专家。你的产出会被编译成 if-else 代码，所以必须严格遵守：

1. 关键词必须是**能在文本中直接出现的字面词组**，例如「退款」「没收到」「闪退」。
   禁止使用「语气委婉」「情绪负面」这类抽象描述——代码没法判断它们。
2. **关键词长度 2~4 个字**，必须是概括多个样本共性的短词。
   严禁把整句话或样本原文照抄成关键词（这是最常见的错误）。
3. all_of 里的词必须全部出现；none_of 里的词任一出现则规则不匹配。
4. 规则要能覆盖多个样本，不要为单条文本写专属规则。
5. 只输出 JSON 数组，不要任何解释文字。
6. 输出 3~6 条规则，宁少勿滥。

正确示例：
[{"label": "退款", "all_of": ["退钱"], "none_of": ["发货"], "reason": "要退钱但不是在问发货"}]

错误示例（禁止）：
[{"label": "故障", "all_of": ["页面打不开，卡死"], "none_of": [], "reason": "照抄原文"}]

JSON 格式：
[{"label": "类别", "all_of": ["词1"], "none_of": ["词2"], "reason": "简短理由"}]"""

USER_TEMPLATE = """类别列表：{labels}

下面是现有规则**没能覆盖**的样本，每行格式为 [类别] 文本：

{samples}

请总结出能覆盖这类样本的判断规则。关键词必须是文本里真实出现的字面词。
只输出 JSON 数组。"""


def _extract_json(raw: str) -> list[dict]:
    """从模型输出里抠出 JSON 数组。小模型爱包 markdown 代码块，必须兜住。"""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()

    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict)]


def mine(
    texts: list[str],
    golds: list[str],
    labels: list[str],
    teacher: Teacher,
    existing: list[Rule],
    n_boundary: int = 60,
    per_label: int = 15,
    min_precision: float = 0.6,
    min_support: int = 3,
    max_word_len: int = 6,
    temperature: float = 0.3,
) -> list[Rule]:
    """对边界样本让老师解释，产出候选规则。

    existing 是**已选中的规则**（不是候选池）——只有它们覆盖不到的样本才算边界。
    拿候选池算边界会得到 0 个样本，因为候选池有几百条、几乎全覆盖（踩过这个坑）。

    min_support 默认放宽到 3：边界样本本身就是规则覆盖不到的稀缺表达，
    要求它覆盖 8 条以上等于要求它覆盖 16% 的边界，不合理。
    """
    # 边界样本：现有规则全都没命中的
    boundary: dict[str, list[str]] = {}
    for text, gold in zip(texts, golds):
        if any(r.matches(text) for r in existing):
            continue
        bucket = boundary.setdefault(gold, [])
        if len(bucket) < per_label:
            bucket.append(text)
        if sum(len(v) for v in boundary.values()) >= n_boundary:
            break

    if not boundary:
        return []

    rules: list[Rule] = []
    counter = 0
    rejected = 0

    for label in labels:
        samples = boundary.get(label)
        if not samples or len(samples) < 2:
            continue

        block = "\n".join(f"[{label}] {t}" for t in samples)
        try:
            raw = teacher.complete(
                SYSTEM_PROMPT,
                USER_TEMPLATE.format(labels="、".join(labels), samples=block),
                temperature=temperature,
            )
        except Exception:
            continue  # 单个类别失败不影响其他类别

        for item in _extract_json(raw):
            all_of = tuple(str(w) for w in item.get("all_of", []) if str(w).strip())
            none_of = tuple(str(w) for w in item.get("none_of", []) if str(w).strip())
            target_label = str(item.get("label", label)).strip()
            if target_label not in labels or not all_of:
                continue
            # 拦截照抄原文：关键词太长说明它把整句当成了条件
            if any(len(w) > max_word_len for w in all_of):
                continue

            candidate = Rule(
                id=f"L{counter + 1:02d}",
                label=target_label,
                all_of=all_of,
                none_of=none_of,
                source="llm",
            )
            # 裁判登场：老师说的规则必须在数据上成立
            scored = score(candidate, texts, golds)
            if scored.support < min_support or scored.precision < min_precision:
                continue

            counter += 1
            rules.append(scored)

    return rules
