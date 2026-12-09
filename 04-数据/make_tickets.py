"""生成冒烟测试用的工单样例数据。

刻意制造三类真实情况：
  1. 类别分布不均      —— 退款多、其他少
  2. 8% 长尾无关键词   —— 逼出回退路径
  3. 5% 跨类关键词冲突 —— 逼出投票与置信度机制
"""

from __future__ import annotations

import json
import random
from pathlib import Path

TIME = ["三天", "一周", "好几天", "五天", "两天", "半个月"]
ITEM = ["手机壳", "耳机", "充电器", "数据线", "键盘", "鼠标", "支架"]
CHANNEL = ["App", "小程序", "网页", "客户端"]

TEMPLATES = {
    "退款": [
        "申请退款{time}了还没到账",
        "{item}我要退货，怎么操作",
        "退款提交{time}了还没处理",
        "买错了{item}想退钱",
        "退款流程走完了但钱没到",
        "{item}有质量问题，申请退货",
        "退给我的钱少了",
        "退款为什么被驳回",
    ],
    "物流": [
        "快递显示已签收但我没收到",
        "{item}物流一直没更新",
        "什么时候发货",
        "配送到哪了，{time}没动静",
        "{item}发什么快递",
        "快递员没放驿站就走了",
        "物流显示已签收，实际没收到",
    ],
    "故障": [
        "{channel}一打开就闪退",
        "登录不上，一直提示报错",
        "页面打不开，卡死",
        "{channel}黑屏了",
        "付款时报错，提交不了",
        "更新后{channel}登录不上",
    ],
    "其他": [
        "你们这产品挺好用的，就是有点贵",
        "想问一下怎么改收货地址",
        "最近有活动吗",
        "建议增加一个导出功能",
        "怎么开电子发票",
        "客服在吗，咨询个事",
        "会员怎么续费",
    ],
}

# 长尾：刻意不含任何类别关键词
TAILS = [
    "上次那个问题还没解决",
    "？？？",
    "在吗",
    "帮我看一下我的订单",
    "这个怎么办",
    "急",
    "回复一下",
    "还是老样子",
]

# 冲突：同时含两个类别的关键词
CONFLICTS = [
    ("退款申请了但快递没收到", "退款"),
    ("快递没收到，我要退款", "退款"),
    ("物流一直没更新，{item}我要退货", "物流"),
    ("闪退导致我没法申请退款", "故障"),
]


def make(n: int = 300, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []

    plan = [
        ("退款", int(n * 0.36)),
        ("物流", int(n * 0.28)),
        ("故障", int(n * 0.22)),
        ("其他", int(n * 0.14)),
    ]

    for label, count in plan:
        for _ in range(count):
            tpl = rng.choice(TEMPLATES[label])
            text = tpl.format(
                time=rng.choice(TIME),
                item=rng.choice(ITEM),
                channel=rng.choice(CHANNEL),
            )
            rows.append({"text": text, "label": label})

    # 注入长尾
    for _ in range(int(n * 0.08)):
        rows.append({"text": rng.choice(TAILS), "label": "其他"})

    # 注入冲突
    for _ in range(int(n * 0.05)):
        tpl, label = rng.choice(CONFLICTS)
        rows.append({"text": tpl.format(item=rng.choice(ITEM)), "label": label})

    rng.shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["id"] = str(i)
    return rows


if __name__ == "__main__":
    out = Path(__file__).parent / "tickets.jsonl"
    rows = make()
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"已生成 {len(rows)} 条 → {out}")
