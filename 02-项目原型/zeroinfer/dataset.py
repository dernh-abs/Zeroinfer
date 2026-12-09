"""样本载入、切分与分布统计。"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MIN_SAMPLES = 200  # 低于此值直接拒绝，规则必然过拟合


@dataclass
class Sample:
    id: str
    text: str
    label: str | None = None
    review_status: str | None = None


def load_jsonl(path: str | Path, text_field: str, label_field: str | None = None) -> list[Sample]:
    """读 JSONL。每行一个对象，text_field 必填，label_field 可选。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到数据文件：{p}")

    samples: list[Sample] = []
    with p.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{p.name} 第 {lineno} 行不是合法 JSON：{e}") from e

            if text_field not in obj:
                raise ValueError(f"{p.name} 第 {lineno} 行缺少字段 '{text_field}'，实际字段：{list(obj)}")

            samples.append(
                Sample(
                    id=str(obj.get("id", lineno)),
                    text=str(obj[text_field]),
                    label=str(obj[label_field]) if label_field and obj.get(label_field) is not None else None,
                    review_status=(str(obj["review_status"]) if obj.get("review_status") is not None else None),
                )
            )

    if not samples:
        raise ValueError(f"{p.name} 里没有读到任何样本")
    return samples


def save_jsonl(path: str | Path, samples: list[Sample]) -> None:
    p = Path(path)
    with p.open("w", encoding="utf-8") as f:
        for s in samples:
            row = {"id": s.id, "text": s.text, "label": s.label}
            if s.review_status is not None:
                row["review_status"] = s.review_status
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def distribution(samples: list[Sample]) -> dict[str, int]:
    return dict(Counter(s.label for s in samples if s.label is not None))


def stratified_split(
    samples: list[Sample],
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 42,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """按标签分层切分为 挖掘 / 校准 / 测试。

    分层是必须的：校准集和测试集必须包含所有类别，
    否则置信度阈值会在缺失类别上失效。
    """
    rng = random.Random(seed)
    by_label: dict[str, list[Sample]] = {}
    for s in samples:
        by_label.setdefault(s.label or "__unlabeled__", []).append(s)

    mine: list[Sample] = []
    calib: list[Sample] = []
    test: list[Sample] = []

    for label in sorted(by_label):
        bucket = by_label[label][:]
        rng.shuffle(bucket)
        n = len(bucket)
        if n < 3:
            raise ValueError(
                f"类别 '{label}' 只有 {n} 条样本，无法同时分配到挖掘、校准和测试集；请补到至少 3 条。"
            )
        n_test = max(1, round(n * ratios[2]))
        n_calib = max(1, round(n * ratios[1]))
        if n_test + n_calib >= n:
            raise ValueError(
                f"类别 '{label}' 只有 {n} 条样本，按当前切分比例无法保留挖掘样本；请增加该类别数据。"
            )
        test.extend(bucket[:n_test])
        calib.extend(bucket[n_test : n_test + n_calib])
        mine.extend(bucket[n_test + n_calib :])

    rng.shuffle(mine)
    rng.shuffle(calib)
    rng.shuffle(test)
    return mine, calib, test
