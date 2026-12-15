"""老师模型调用。

三种实现：
  OpenAITeacher  任何 OpenAI 兼容端点（qwen / DeepSeek / 本地 Ollama 都行）
  MockTeacher    离线冒烟用，按关键词规则标注并注入可控噪声
  build_teacher  按 spec 字符串选择实现

MockTeacher 不是玩具——它让整条流水线在没有任何 API key 的情况下
也能跑通，用来验证代码逻辑而不是模型效果。
"""

from __future__ import annotations

import json
import math
import os
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

# ── 标注 prompt ──────────────────────────────────────────────────
SYSTEM_PROMPT = "你是一个严格的文本分类器。只输出标签本身，不要解释，不要标点。"

USER_TEMPLATE = """请把下面这条文本归入且仅归入一个类别。

可选类别：
{labels}

文本：
{text}

只输出类别名称。"""

# ── Jev 模式：直接读下一个 token 的概率，不要求生成完整文字 ──────
PROB_SYSTEM_PROMPT = "你是一个严格的文本分类器。只输出最匹配类别名称的第一个字，不要解释，不要标点。"

PROB_USER_TEMPLATE = """可选类别：{labels}

文本：
{text}

只输出最匹配类别的第一个字。"""


class Teacher(Protocol):
    name: str

    def label(self, texts: list[str], labels: list[str], temperature: float = 0.0) -> list[str]: ...

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str: ...

    def label_probs(self, texts: list[str], labels: list[str]) -> list[dict[str, float]]: ...


class OpenAITeacher:
    """OpenAI 兼容端点，用标准库 urllib 直连，不依赖 openai 包。

    temperature=0 保证标注尽量稳定。
    concurrency 控制并发数——本地 Ollama 默认并行度 4，云端可以更高。
    """

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        concurrency: int = 4,
    ):
        self.name = model
        self.model = model
        resolved_base = (base_url or os.environ.get("ZEROINFER_BASE_URL") or "").strip().rstrip("/")
        if not resolved_base:
            raise RuntimeError(
                "未配置模型服务地址（base_url）。代码里没有默认模型：请传 --base-url，"
                "或设置环境变量 ZEROINFER_BASE_URL，或复制 zeroinfer.env.example 为 zeroinfer.env 后填写。"
            )
        self.base_url = resolved_base
        self.api_key = api_key or os.environ.get("ZEROINFER_API_KEY")
        self.concurrency = max(1, concurrency)
        self.parse_failures: list[str] = []  # 记录解析失败的原文，供排查

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _call(self, text: str, label_block: str, temperature: float = 0.0) -> str:
        data = self._post(
            {
                "model": self.model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(labels=label_block, text=text)},
                ],
            }
        )
        return (data["choices"][0]["message"].get("content") or "").strip()

    def _label_one(
        self,
        text: str,
        labels: list[str],
        label_block: str,
        temperature: float = 0.0,
        retries: int = 2,
    ) -> str:
        for _ in range(retries + 1):
            raw = self._call(text, label_block, temperature)
            snapped = _snap(raw, labels)
            if snapped is not None:
                return snapped
            self.parse_failures.append(raw)
        return labels[-1]  # 重试仍失败，兜底为最后一个类别

    def label(self, texts: list[str], labels: list[str], temperature: float = 0.0) -> list[str]:
        label_block = "\n".join(f"- {lb}" for lb in labels)
        if self.concurrency == 1:
            return [self._label_one(t, labels, label_block, temperature) for t in texts]
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(
                pool.map(lambda t: self._label_one(t, labels, label_block, temperature), texts)
            )

    # ── Jev 模式：读 logits 拿概率，不让模型生成文字 ──────────────
    def _first_char_map(self, labels: list[str]) -> dict[str, str]:
        """标签首字 → 标签。首字冲突就没法用 logprobs 区分。"""
        m: dict[str, str] = {}
        for lb in labels:
            c = lb[0]
            if c in m and m[c] != lb:
                raise ValueError(
                    f"标签首字冲突：「{m[c]}」与「{lb}」都以「{c}」开头，"
                    f"logprobs 模式无法区分。请改用生成式标注，或调整标签命名。"
                )
            m[c] = lb
        return m

    def _probs_one(self, text: str, labels: list[str], first: dict[str, str]) -> dict[str, float]:
        """读一次下一个 token 的概率分布，映射回候选标签。"""
        data = self._post(
            {
                "model": self.model,
                "temperature": 0,
                "max_tokens": 1,          # 只要一个 token：概率全在这里
                "logprobs": True,
                "top_logprobs": 20,
                "messages": [
                    {"role": "system", "content": PROB_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": PROB_USER_TEMPLATE.format(
                            labels="、".join(labels), text=text
                        ),
                    },
                ],
            }
        )
        try:
            content = data["choices"][0]["logprobs"]["content"]
        except (KeyError, TypeError):
            return {}

        got: dict[str, float] = {}
        for item in content[0].get("top_logprobs", []):
            tok = (item.get("token") or "").strip()
            if not tok:
                continue
            lb = first.get(tok[0])
            if lb is not None:
                got[lb] = max(got.get(lb, 0.0), math.exp(item["logprob"]))

        total = sum(got.values())
        if total <= 0:
            return {}
        return {k: v / total for k, v in got.items()}

    def label_probs(self, texts: list[str], labels: list[str]) -> list[dict[str, float]]:
        """一次调用拿到整个概率分布，不生成文字、不会编造类别。

        相比生成式标注的三个好处：
          1. 结构上不可能输出不存在的类别（只读候选 token 的概率）
          2. 置信度直接可用，不用靠多轮重标估算一致性
          3. 0 输出 token，快且省

        注意：概率未校准，只能用于相对排序与阈值，不能当绝对准确率。
        """
        first = self._first_char_map(labels)
        if self.concurrency == 1:
            return [self._probs_one(t, labels, first) for t in texts]
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda t: self._probs_one(t, labels, first), texts))

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        """通用单轮对话，供路径 C 让老师自己解释判别依据。"""
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return (data["choices"][0]["message"].get("content") or "").strip()


class MockTeacher:
    """离线冒烟用：按关键词表标注，并按 noise 概率随机翻转。

    噪声率用来模拟真实老师的不稳定性——一致性检测正是要把它量出来。
    """

    KEYWORDS: dict[str, tuple[str, ...]] = {
        "退款": ("退款", "退货", "退钱", "申请退", "退给我"),
        "物流": ("快递", "物流", "没收到", "发货", "签收", "配送"),
        "故障": ("报错", "闪退", "打不开", "卡死", "黑屏", "登录不上"),
        "其他": ("咨询", "建议", "怎么", "请问", "活动"),
    }

    def __init__(self, noise: float = 0.04, seed: int = 0):
        self.name = f"mock(noise={noise})"
        self.noise = noise
        self.rng = random.Random(seed)

    def label(self, texts: list[str], labels: list[str], temperature: float = 0.0) -> list[str]:
        out: list[str] = []
        for text in texts:
            guess = next(
                (lb for lb in labels if any(k in text for k in self.KEYWORDS.get(lb, ()))),
                labels[-1],
            )
            if self.rng.random() < self.noise:
                guess = self.rng.choice(labels)
            out.append(guess)
        return out

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        """离线模拟：不产出任何规则，让路径 C 在没有真实模型时也能走通流程。"""
        return "[]"

    def label_probs(self, texts: list[str], labels: list[str]) -> list[dict[str, float]]:
        """模拟概率分布：按关键词判定，并按 noise 概率把分布摊平。

        noise 越高 → 熵越高 → 可行性检测越可能判 stop，与真实行为一致。
        """
        out: list[dict[str, float]] = []
        rest = max(1, len(labels) - 1)
        for text in texts:
            guess = next(
                (lb for lb in labels if any(k in text for k in self.KEYWORDS.get(lb, ()))),
                labels[-1],
            )
            if self.rng.random() < self.noise:
                out.append({lb: 1.0 / len(labels) for lb in labels})
            else:
                out.append({lb: (0.92 if lb == guess else 0.08 / rest) for lb in labels})
        return out


def _snap(raw: str, labels: list[str]) -> str | None:
    """把模型输出吸附到合法标签，吸附不上就返回 None。

    小模型经常不守格式：把类别列表整个吐回来、或者多写一句解释。
    关键原则是**宁可判为失败，也不能猜**——猜错会污染标签，
    而失败可以重试、可以统计成指标。

    返回 None 的情况：
      - 一个标签都匹配不上
      - 同时匹配到多个标签（模型把选项列出来了，意图不明）
    """
    cleaned = raw.strip().strip("\"'`，。.！!？?：:；;、 \n\t")
    if cleaned in labels:
        return cleaned

    hits = [lb for lb in labels if lb in cleaned]
    if len(hits) == 1:
        return hits[0]
    return None


def build_teacher(
    spec: str | None,
    base_url: str | None = None,
    api_key: str | None = None,
    concurrency: int = 4,
) -> Teacher:
    """spec 为 None 或 'mock' 时返回 MockTeacher，否则按模型名走真实端点。"""
    if not spec or spec.startswith("mock"):
        noise = 0.04
        if spec and ":" in spec:
            try:
                noise = float(spec.split(":", 1)[1])
            except ValueError:
                pass
        return MockTeacher(noise=noise)

    key = api_key or os.environ.get("ZEROINFER_API_KEY")
    if not key:
        raise RuntimeError(
            "未找到 API key。请设置环境变量 ZEROINFER_API_KEY，或用 --api-key 传入。\n"
            "配置模板见 02-项目原型/zeroinfer.env.example（复制为 zeroinfer.env 后填写）。\n"
            "只想验证流程可以改用 --teacher mock。"
        )
    return OpenAITeacher(model=spec, base_url=base_url, api_key=key, concurrency=concurrency)
