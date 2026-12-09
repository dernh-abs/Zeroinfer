"""rules.py —— 由 zeroinfer fit 生成

任务    微博情感二分类
老师    label
生成    2026-12-08
指标    准确率保留 100.0% / 直出率 74.2% / 规则 16 条
依赖    无。仅使用 Python 标准库。

这是「资产」本身：能读、能改、能 diff、能塞进任何项目、断网也能跑。
"""

from __future__ import annotations

import math

DELTA = 0.8
LABELS = ('正面', '负面')

# (id, 标签, 准确率, 覆盖样本数, 必须全部出现, 任一出现则不匹配, 来源)
RULES = (
    ('R01', '负面', 1.000, 60, ('怒',), ('抓狂', '晕', '泪', '衰'), 'tree'),
    ('R02', '负面', 0.964, 281, ('泪',), (), 'pattern'),
    ('R03', '负面', 0.981, 106, ('抓狂',), (), 'pattern'),
    ('R04', '负面', 0.988, 81, ('衰',), (), 'pattern'),
    ('R05', '正面', 0.944, 108, ('鼓掌',), (), 'pattern'),
    ('R06', '负面', 0.943, 88, ('晕',), (), 'pattern'),
    ('R07', '正面', 0.885, 183, ('嘻嘻',), (), 'pattern'),
    ('R08', '正面', 0.849, 324, ('哈',), (), 'pattern'),
    ('R09', '正面', 0.909, 44, ('开心',), (), 'pattern'),
    ('R10', '正面', 0.763, 207, ('爱',), (), 'pattern'),
    ('R11', '正面', 0.782, 55, ('亲',), (), 'pattern'),
    ('R12', '负面', 0.771, 48, ('死',), (), 'pattern'),
    ('R13', '负面', 0.750, 56, ('被',), (), 'pattern'),
    ('R14', '正面', 0.778, 36, ('谢谢',), (), 'pattern'),
    ('R15', '正面', 0.762, 42, ('哦',), (), 'pattern'),
    ('R16', '负面', 0.736, 53, ('不', '啊', '我'), (), 'pattern'),
)


def wilson_lower(p, n, z=1.96):
    """准确率的 Wilson 置信下界——按样本量打折，避免小样本规则虚高。

    覆盖 3 条全对 (p=1.0, n=3)  → 0.438，基本不可信
    覆盖 50 条全对 (p=1.0, n=50) → 0.929，可信
    """
    if n <= 0:
        return 0.0
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - margin)


# 预计算每条规则的置信度，避免每次推理重复计算
CONF = tuple(wilson_lower(r[2], r[3]) for r in RULES)


def predict(text: str):
    """返回 (标签, 置信度, 命中规则 id)。

    置信度低于 DELTA 时标签为 None，调用方应回退给老师模型。

    这里用 precision 点估计而非 CONF（Wilson 下界）：置信下界的职责是在
    生成阶段把不可信的小样本规则挡在门外，规则一旦被选中就已验证过，
    运行时再打折就是重复惩罚。CONF 仍保留供 explain() 审计。
    """
    hits = [i for i, r in enumerate(RULES)
            if all(t in text for t in r[4]) and not any(t in text for t in r[5])]
    if not hits:
        return None, 0.0, ()

    best = {}
    for i in hits:
        lb = RULES[i][1]
        best[lb] = max(best.get(lb, 0.0), RULES[i][2])

    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    label, top = ranked[0]
    conf = top if len(ranked) == 1 else top - ranked[1][1]

    if conf < DELTA:
        return None, round(conf, 3), tuple(RULES[i][0] for i in hits)
    return label, round(conf, 3), tuple(RULES[i][0] for i in hits)


def explain(text: str):
    """逐条列出命中的规则及其置信度来源，供人工审计。"""
    out = []
    for i, r in enumerate(RULES):
        if all(t in text for t in r[4]) and not any(t in text for t in r[5]):
            out.append({
                "id": r[0], "label": r[1],
                "precision": r[2], "support": r[3],
                "confidence": round(CONF[i], 3), "source": r[6],
            })
    return out


if __name__ == "__main__":
    samples = [
        '成都宽窄巷子在@摄影师钟楼怪人 镜头下更加有味道，[?]好怀念在成都读书的日子????[鼓掌]',
        '回复@芳草碧连天722:[嘻嘻]微信总是慢半拍。 //@芳草碧连天722:太美了，受不了了[抓狂]',
        '[围观][围观][围观] //@wby王宝玉:@Calvin_Zhu的Style 美女到南京快去偶遇她了[鼓掌][鼓掌]我却走了[泪][泪]',
        '回复@光海神翼:呵呵，的确很美[可爱]',
        '20%和中奖一样的,血汗钱啊[泪]//@爱猫猫的妈妈_抵制玉林狗肉节:对呀！我老公一人挣钱养活一家三口，平均下来就没多少了！',
        'I love shanghai~[爱你]',
        '想玩儿股，反被股玩儿。//@小地喽?子:[哈哈]',
        '[抓狂][抓狂][抓狂] //@深爱紫海胆:打投诉电话没？',
    ]

    def _pad(s, width):
        """按显示宽度补空格：中文占 2 列，Python 的 :<30 按字符数算会错位。"""
        shown = sum(2 if ord(c) > 127 else 1 for c in s)
        return s + " " * max(0, width - shown)

    print(_pad("输入", 32) + _pad("规则", 10) + _pad("置信度", 10) + "命中")
    print("-" * 72)
    for text in samples:
        label, conf, ids = predict(text)
        shown = label if label is not None else "→回退"
        print(_pad(text, 32) + _pad(shown, 10) + _pad(str(conf), 10) + (",".join(ids) or "-"))
