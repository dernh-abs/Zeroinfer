"""把 CLUE 官方 TNEWS 压缩包转成 ZeroInfer 的 JSONL 格式。

TNEWS 是 15 类今日头条新闻分类，语义依赖远强于关键词工单——
用来验证「规则化在真实任务上还成不成立」，比自制模板数据可信得多。

用法：
    python tnews_to_jsonl.py tnews_public.zip
"""

from __future__ import annotations

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

# TNEWS 官方 15 类
LABELS = {
    "100": "故事", "101": "文化", "102": "娱乐", "103": "体育", "104": "财经",
    "106": "房产", "107": "汽车", "108": "教育", "109": "科技", "110": "军事",
    "112": "旅游", "113": "国际", "114": "证券", "115": "农业", "116": "游戏",
}


def convert(zip_path: str, member: str = "dev.json", limit: int | None = None) -> list[dict]:
    z = zipfile.ZipFile(zip_path)
    rows: list[dict] = []
    for line in z.read(member).decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        label = LABELS.get(str(o["label"]))
        if label is None:
            continue  # 跳过官方未标注的 test 样本
        rows.append({"id": str(o.get("id", len(rows) + 1)), "text": o["sentence"], "label": label})
        if limit and len(rows) >= limit:
            break
    return rows


def main() -> int:
    if len(sys.argv) < 2:
        print("用法：python tnews_to_jsonl.py tnews_public.zip")
        return 2

    zip_path = sys.argv[1]
    out_dir = Path(__file__).parent

    for member, out_name in (("dev.json", "tnews_dev.jsonl"), ("train.json", "tnews_train.jsonl")):
        rows = convert(zip_path, member)
        if not rows:
            continue
        out = out_dir / out_name
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        dist = Counter(r["label"] for r in rows)
        print(f"\n{member} → {out.name}")
        print(f"  {len(rows)} 条 · {len(dist)} 类")
        print("  分布：" + " / ".join(f"{k} {v}" for k, v in sorted(dist.items(), key=lambda kv: -kv[1])))

    return 0


if __name__ == "__main__":
    sys.exit(main())
