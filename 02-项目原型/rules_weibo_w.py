"""rules.py —— 由 zeroinfer fit 生成（加权规则模式）

任务    微博情感二分类（加权）
老师    label
生成    2026-12-10
指标    直出准确率 98.5% / 直出率 89.7% / 规则 60 条
方法    RuleFit 思路：每条规则是一个 0/1 特征，权重由 L1 逻辑回归学得
依赖    无。仅使用 Python 标准库。

这是「资产」本身：能读、能改、能 diff、能塞进任何项目、断网也能跑。

怎么审计：RULES 按权重绝对值降序 —— 前几条决定大部分判定。
         想知道一条样本为什么被判成某类，调 explain(text)。
"""

from __future__ import annotations

DELTA = 5.027          # margin 阈值：top1 与 top2 的差额低于它就让调用方回退
LABELS = ('正面', '负面')
BIAS = {'正面': -3.9707, '负面': -4.1335}

# (id, 权重, 标签, 必须全部出现, 任一出现则不匹配, 来源)
RULES = (
    ('P1424',   6.588, '负面', ('悲伤',), (), 'pattern'),
    ('P1412',   6.565, '负面', ('失望',), (), 'pattern'),
    ('P1368',   6.271, '负面', ('泪',), (), 'pattern'),
    ('P1425',   5.752, '负面', ('伤心',), (), 'pattern'),
    ('P1076n',   5.611, '正面', ('哈哈',), ('泪',), 'pattern'),
    ('P051',   5.343, '正面', ('亲亲',), (), 'pattern'),
    ('P1373',   4.705, '负面', ('怒',), (), 'pattern'),
    ('P1027',  -4.583, '正面', ('你', '哈哈', '爱'), (), 'pattern'),
    ('P225n',   4.250, '正面', ('嘻嘻',), ('泪',), 'pattern'),
    ('P013',   4.094, '正面', ('开心',), (), 'pattern'),
    ('P045',   4.082, '正面', ('抱抱',), (), 'pattern'),
    ('T05',   4.043, '负面', ('晕',), ('哈哈', '抓狂', '泪', '这样'), 'tree'),
    ('P1686n',   3.686, '负面', ('抓狂',), ('孟孟',), 'pattern'),
    ('T02',   3.533, '负面', ('怒',), ('抓狂', '晕', '泪', '衰'), 'tree'),
    ('P1020n',  -3.391, '正面', ('哈哈', '嘻嘻'), ('我',), 'pattern'),
    ('P2173n',   3.083, '负面', ('抓狂',), ('嘻嘻',), 'pattern'),
    ('P1134n',   2.937, '正面', ('爱',), ('泪',), 'pattern'),
    ('P1326n',  -2.858, '正面', ('是', '鼓掌'), ('成',), 'pattern'),
    ('P1105n',  -2.815, '正面', ('嘻嘻', '爱'), ('泪',), 'pattern'),
    ('T10',   2.724, '负面', ('泪',), ('哈哈', '嘻嘻', '爱', '鼓掌'), 'tree'),
    ('P394n',   2.723, '正面', ('可爱',), ('么',), 'pattern'),
    ('P1374',   2.509, '负面', ('衰',), (), 'pattern'),
    ('P2771n',   2.389, '负面', ('晕',), ('吧',), 'pattern'),
    ('P259',   2.291, '正面', ('你', '爱'), (), 'pattern'),
    ('T03',   2.194, '负面', ('衰',), ('哈哈', '抓狂', '晕', '泪'), 'tree'),
    ('P003',   2.074, '正面', ('嘻嘻',), (), 'pattern'),
    ('P1126n',   1.856, '正面', ('鼓掌',), ('新华社',), 'pattern'),
    ('P1369',   1.848, '负面', ('抓狂',), (), 'pattern'),
    ('P1739n',   1.748, '负面', ('晕',), ('看',), 'pattern'),
    ('P760',  -1.741, '正面', ('哈哈', '嘻嘻', '的'), (), 'pattern'),
    ('P1318n',  -1.644, '正面', ('我', '爱'), ('了',), 'pattern'),
    ('P2405n',   1.628, '负面', ('衰',), ('逗我',), 'pattern'),
    ('P802',   1.550, '正面', ('我', '爱', '的'), (), 'pattern'),
    ('P1146',  -1.418, '正面', ('了', '嘻嘻', '是'), (), 'pattern'),
    ('P1128n',   1.399, '正面', ('鼓掌',), ('学会',), 'pattern'),
    ('P1195n',   1.322, '正面', ('是', '鼓掌'), ('哈哈',), 'pattern'),
    ('P1776n',   1.278, '负面', ('衰',), ('姚又琳',), 'pattern'),
    ('P588n',   1.261, '正面', ('鼓掌',), ('我',), 'pattern'),
    ('P006',   1.237, '正面', ('鼓掌',), (), 'pattern'),
    ('P360n',   1.096, '正面', ('太',), ('泪',), 'pattern'),
    ('P235',   1.053, '正面', ('嘻嘻', '在'), (), 'pattern'),
    ('P174n',   1.021, '正面', ('鼓掌',), ('了',), 'pattern'),
    ('P2124n',  -1.011, '负面', ('你', '泪'), ('是',), 'pattern'),
    ('P167n',   0.995, '正面', ('鼓掌',), ('的',), 'pattern'),
    ('P992',   0.968, '正面', ('了', '哈哈', '有'), (), 'pattern'),
    ('P050',   0.934, '正面', ('哈',), (), 'pattern'),
    ('P199',  -0.913, '正面', ('哈哈', '回复'), (), 'pattern'),
    ('P1610n',   0.760, '负面', ('衰',), ('哈哈',), 'pattern'),
    ('P049',  -0.731, '正面', ('笑',), (), 'pattern'),
    ('P212',  -0.712, '正面', ('哈哈', '这'), (), 'pattern'),
    ('P1405',  -0.709, '负面', ('出来',), (), 'pattern'),
    ('P883n',   0.688, '正面', ('有', '鼓掌'), ('哈哈',), 'pattern'),
    ('P636n',   0.686, '正面', ('嘻嘻',), ('我',), 'pattern'),
    ('P196',  -0.684, '正面', ('哈哈', '啊'), (), 'pattern'),
    ('T15',   0.651, '负面', ('哈哈', '泪', '的'), ('鼓掌',), 'tree'),
    ('P002',   0.648, '正面', ('你',), (), 'pattern'),
    ('P257',  -0.625, '正面', ('嘻嘻', '这'), (), 'pattern'),
    ('P758',  -0.580, '正面', ('了', '哈哈', '的'), (), 'pattern'),
    ('P1592',   0.563, '负面', ('也', '泪'), (), 'pattern'),
    ('P1198n',   0.561, '正面', ('在', '鼓掌'), ('哈哈',), 'pattern'),
)


def score(text: str) -> dict:
    """逐类加分。分数越高越像该类。

    一条规则只给它自己的标签加分，所以「含泪」只推高负面分。
    """
    s = dict(BIAS)
    for r in RULES:
        if all(t in text for t in r[3]) and not any(t in text for t in r[4]):
            s[r[2]] = s.get(r[2], 0.0) + r[1]
    return s


def predict(text: str):
    """返回 (标签, margin, 命中规则 id)。

    margin = 第一名的分 - 第二名的分。低于 DELTA 时标签为 None，
    调用方应回退给老师模型——宁可回退，也不猜。
    """
    s = score(text)
    order = sorted(s.items(), key=lambda kv: -kv[1])
    if not order:
        return None, 0.0, ()

    label, top = order[0]
    second = order[1][1] if len(order) > 1 else 0.0
    margin = top - second

    ids = tuple(
        r[0] for r in RULES
        if all(t in text for t in r[3]) and not any(t in text for t in r[4])
    )
    if margin < DELTA:
        return None, round(margin, 3), ids
    return label, round(margin, 3), ids


def explain(text: str, top: int = 5) -> list:
    """列出对本次判定贡献最大的几条规则，供人工审计。

    为什么只给 top 5：一份规则集可能上百条，审计者关心的是
    「这条判定主要靠什么」，不是全部。完整清单直接读 RULES。
    """
    hits = []
    for r in RULES:
        if all(t in text for t in r[3]) and not any(t in text for t in r[4]):
            hits.append(
                {"id": r[0], "label": r[2], "weight": round(r[1], 3), "source": r[5]}
            )
    hits.sort(key=lambda h: -abs(h["weight"]))
    return hits[:top]


if __name__ == "__main__":
    samples = [
        "示例文本"
    ]

    def _pad(s, width):
        """按显示宽度补空格：中文占 2 列，:<n 按字符数算会错位。"""
        shown = sum(2 if ord(c) > 127 else 1 for c in s)
        return s + " " * max(0, width - shown)

    print(_pad("输入", 32) + _pad("判定", 10) + _pad("margin", 10) + "主要依据")
    print("-" * 78)
    for text in samples:
        label, margin, _ids = predict(text)
        shown = label if label is not None else "→回退"
        why = explain(text, top=2)
        brief = ",".join(f"{h['id']}({h['weight']:+.2f})" for h in why) or "-"
        print(_pad(text, 32) + _pad(shown, 10) + _pad(str(margin), 10) + brief)
