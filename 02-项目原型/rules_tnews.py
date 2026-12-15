"""rules.py —— 由 zeroinfer fit 生成

任务    TNEWS 新闻分类
老师    label
生成    2026-12-08
指标    准确率保留 100.0% / 直出率 1.9% / 规则 3 条
依赖    无。仅使用 Python 标准库。

这是「资产」本身：能读、能改、能 diff、能塞进任何项目、断网也能跑。
"""

from __future__ import annotations

DELTA = 0.6
LABELS = ('体育', '军事', '农业', '国际', '娱乐', '房产', '故事', '教育', '文化', '旅游', '汽车', '游戏', '科技', '证券', '财经')

# (id, 标签, 准确率, 覆盖样本数, 必须全部出现, 任一出现则不匹配, 来源)
RULES = (
    ('R01', '房产', 1.000, 8, ('的', '房价'), (), 'pattern'),
    ('R02', '文化', 0.960, 25, ('下联',), (), 'pattern'),
    ('R03', '文化', 0.958, 24, ('上联',), (), 'pattern'),
)


def predict(text: str):
    """返回 (标签, 置信度, 命中规则 id)。

    置信度低于 DELTA 时标签为 None，调用方应回退给老师模型。
    """
    hits = [
        r for r in RULES
        if all(t in text for t in r[4]) and not any(t in text for t in r[5])
    ]
    if not hits:
        return None, 0.0, ()

    best = {}
    for r in hits:
        best[r[1]] = max(best.get(r[1], 0.0), r[2])

    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    label, top = ranked[0]
    conf = top if len(ranked) == 1 else top - ranked[1][1]

    if conf < DELTA:
        return None, round(conf, 3), tuple(r[0] for r in hits)
    return label, round(conf, 3), tuple(r[0] for r in hits)


if __name__ == "__main__":
    import sys

    samples = [
        '如何才能再看到老电影《桥》《瓦耳特保卫萨拉热窝》《老枪》等经典老片？',
        '放眼望山河｜辽阳：520快到了，这片紫色浪漫送给我们的爱',
        '此幅书法如何？',
        '为什么现在很多番茄吃起来很硬？',
        '西湖大学创办始期仅限博士研究生 百余博士将于9月入学',
        '单场5盖帽+5抢断有多难？邓肯0次，加内特0次，唯有他24次',
        '杜兰特说“离开哈登四年后才想起哈登的好”，对此你怎么看？',
        '枪管上背个“大铁饼”，二战苏军捷格加廖夫轻机枪',
    ]
    print(f"{'输入':<30}{'规则':<10}{'置信度':<9}命中")
    print("-" * 66)
    for text in samples:
        label, conf, ids = predict(text)
        shown = label if label is not None else "→回退"
        print(f"{text:<30}{shown:<10}{conf:<9}{','.join(ids) or '-'}")
