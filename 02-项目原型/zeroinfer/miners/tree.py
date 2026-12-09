"""路径 A：从浅层决策树导出 if-else 路径。

关键技巧：TF-IDF 用 binary=True，让特征值只有 0/1。
于是树的左右分支天然对应「词出现 / 词不出现」，
路径可以直接翻译成 AND / NOT 词条件，生成的代码才可读。
"""

from __future__ import annotations

import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier

from ..rule import MIN_SUPPORT, Rule


def tokenize(text: str) -> list[str]:
    return [t for t in jieba.cut(text) if t.strip()]


def mine(
    texts: list[str],
    golds: list[str],
    labels: list[str],
    max_depth: int = 5,
    min_samples_leaf: int = 5,
    max_features: int = 3000,
) -> list[Rule]:
    if len(set(golds)) < 2:
        return []

    vec = TfidfVectorizer(
        tokenizer=tokenize,
        binary=True,  # 0/1 特征：分支阈值 0.5 即「出现 / 不出现」
        max_features=max_features,
        min_df=2,
        token_pattern=None,
    )
    try:
        X = vec.fit_transform(texts)
    except ValueError:
        return []

    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )
    clf.fit(X, golds)

    feature_names = vec.get_feature_names_out()
    tree = clf.tree_
    class_names = [str(c) for c in clf.classes_]

    rules: list[Rule] = []
    counter = [0]

    def walk(node: int, pos: tuple[str, ...], neg: tuple[str, ...]) -> None:
        if tree.children_left[node] == tree.children_right[node]:  # 叶子
            # 注意：sklearn 1.4+ 的 tree_.value 存的是归一化比例，不是原始计数。
            # 样本数必须从 n_node_samples 取，否则每片叶子都会读成 1。
            n = int(tree.n_node_samples[node])
            if n < MIN_SUPPORT:
                return
            proportions = tree.value[node][0]
            cls_idx = int(proportions.argmax())
            counter[0] += 1
            rules.append(
                Rule(
                    id=f"T{counter[0]:02d}",
                    label=class_names[cls_idx],
                    all_of=pos,
                    none_of=neg,
                    source="tree",
                    support=n,
                    precision=float(proportions[cls_idx]),
                )
            )
            return

        word = str(feature_names[tree.feature[node]])
        # 左子树 = 特征 <= 0.5 = 词不出现；右子树 = 词出现
        walk(tree.children_left[node], pos, neg + (word,))
        walk(tree.children_right[node], pos + (word,), neg)

    walk(0, (), ())
    return rules
