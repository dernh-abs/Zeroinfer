"""可行性检测：开工前的廉价实验。

回答三个问题：
  1. 老师自己稳不稳？          → 概率熵（1 次调用）或自一致性（3 轮重标）
  2. 老师判得对不对？          → 老师 vs 真实标签准确率（准确率天花板）
  3. 规则化有希望追上吗？      → 逻辑回归基线

不达标就劝退。浪费一个月在不该做的任务上，比当场认输贵得多。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from .dataset import Sample
from .teacher import Teacher

# 判据阈值
CONSISTENCY_GO = 0.95
CONSISTENCY_WARN = 0.85

# 归一化熵阈值（熵 ÷ ln(类别数)；0=完全确定，1=完全均匀）
# 实测微博情感任务：判对时 0.04，判错时 0.32，所以 0.30 是合理分界
ENTROPY_GO = 0.30
ENTROPY_WARN = 0.60

BASELINE_GO = 0.85
BASELINE_WARN = 0.70
TEACHER_ACC_GO = 0.90
TEACHER_ACC_WARN = 0.80

# 一致性检测必须用非零温度：temperature=0 时输出完全确定，
# 测出来的 100% 只是"模型没有随机性"，不是"任务边界清晰"。
CONSISTENCY_TEMPERATURE = 0.7

# 粗略成本估算（qwen-turbo 量级，单次标注约 180 token）
TOKENS_PER_CALL = 180
PRICE_PER_1K_TOKENS = 0.0006  # 元，按实际单价改


@dataclass
class Feasibility:
    n_samples: int
    n_labels: int
    distribution: dict[str, int]
    consistency: float | None = None
    entropy: float | None = None
    stability_mode: str = "consistency"  # consistency / entropy
    teacher_accuracy: float | None = None
    baseline: float | None = None
    verdict: str = "go"  # go / warn / stop
    reasons: list[str] = field(default_factory=list)
    est_cost: float = 0.0
    est_calls: int = 0

    @property
    def exit_code(self) -> int:
        return 3 if self.verdict == "stop" else 0


def _tokenize(text: str) -> str:
    return " ".join(jieba.cut(text))


def teacher_consistency(
    teacher: Teacher,
    samples: list[Sample],
    labels: list[str],
    runs: int = 3,
    temperature: float = CONSISTENCY_TEMPERATURE,
) -> float:
    """同一批样本在非零温度下标 runs 次，返回两两一致率。

    温度是关键：0 的话输出完全确定，一致率恒为 100%，这个指标就废了。
    0.7 能把"边界样本摇摆"暴露出来——那才是规则真正追不上的部分。
    """
    texts = [s.text for s in samples]
    all_runs = [teacher.label(texts, labels, temperature=temperature) for _ in range(runs)]

    agree = 0
    total = 0
    for per_sample in zip(*all_runs):
        for i in range(len(per_sample)):
            for j in range(i + 1, len(per_sample)):
                total += 1
                agree += per_sample[i] == per_sample[j]
    return agree / total if total else 0.0


def teacher_accuracy(teacher: Teacher, samples: list[Sample], labels: list[str]) -> float | None:
    """老师 vs 真实标签的准确率——这是固化的天花板。

    老师自己再稳，判错就是判错。准确率 80% 的老师，固化后最多也就 80%，
    "保留 95%"无从谈起。样本无标签时返回 None。
    """
    labeled = [s for s in samples if s.label]
    if not labeled:
        return None
    preds = teacher.label([s.text for s in labeled], labels)
    correct = sum(p == s.label for p, s in zip(preds, labeled))
    return correct / len(labeled)


def logreg_baseline(samples: list[Sample], labels: list[str]) -> float:
    """TF-IDF + 逻辑回归的交叉验证准确率，作为"规则化能不能追上"的粗略上界。

    逻辑回归能到 85%，说明决策边界基本是词级别的，规则有戏。
    """
    X = [_tokenize(s.text) for s in samples]
    y = [s.label for s in samples]

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=2.0)),
        ]
    )
    n_splits = min(5, min(y.count(lb) for lb in set(y)))
    if n_splits < 2:
        return 0.0
    scores = cross_val_score(pipe, X, y, cv=n_splits, scoring="accuracy")
    return float(scores.mean())


def normalized_entropy(dist: dict[str, float], n_labels: int) -> float:
    """归一化熵：熵 ÷ ln(类别数)。0=完全确定，1=完全均匀。

    必须归一化，否则 2 类的熵上限 0.693、15 类的上限 2.7，
    阈值没法统一；归一化后一个阈值吃遍所有类别数。
    """
    if len(dist) < 2 or n_labels < 2:
        return 0.0
    ent = -sum(v * math.log(v + 1e-12) for v in dist.values() if v > 0)
    return ent / math.log(n_labels)


def teacher_stability_entropy(
    teacher: Teacher,
    samples: list[Sample],
    labels: list[str],
) -> tuple[float, float]:
    """1 次调用读概率分布，返回 (平均归一化熵, argmax 准确率)。

    相比 3 轮重标：
      - 调用量降到 1/3（实测 22.2s → 6.9s）
      - 判定结论一致（实测两边都判 go）
      - 区分力更强：判对时熵 0.028、判错时 0.219，差距 +0.192
    """
    texts = [s.text for s in samples]
    dists = teacher.label_probs(texts, labels)

    ents: list[float] = []
    correct = 0
    total = 0
    for s, d in zip(samples, dists):
        if not d:
            continue
        ents.append(normalized_entropy(d, len(labels)))
        if s.label:
            total += 1
            if max(d.items(), key=lambda kv: kv[1])[0] == s.label:
                correct += 1

    mean_ent = sum(ents) / len(ents) if ents else 1.0
    acc = correct / total if total else 0.0
    return mean_ent, acc


def check(
    samples: list[Sample],
    labels: list[str],
    teacher: Teacher | None = None,
    consistency_runs: int = 3,
    consistency_sample: int = 200,
    consistency_temperature: float = CONSISTENCY_TEMPERATURE,
    use_probs: bool = True,
) -> Feasibility:
    """跑完整可行性检测。

    use_probs=True 时优先走概率熵（1 次调用，快 3 倍）；
    端点不支持 logprobs 时自动回退到 3 轮重标的一致性。
    """
    from .dataset import distribution

    dist = distribution(samples)
    report = Feasibility(
        n_samples=len(samples),
        n_labels=len(labels),
        distribution=dist,
    )

    # Reproducible random sample avoids bias when JSONL rows are grouped by
    # time, source, or label. Use the same pool for teacher stability/accuracy.
    rng = random.Random(42)
    pool = rng.sample(samples, min(len(samples), max(1, consistency_sample)))

    if teacher is not None:
        if use_probs and hasattr(teacher, "label_probs"):
            try:
                mean_ent, acc = teacher_stability_entropy(teacher, pool, labels)
                report.entropy = mean_ent
                report.stability_mode = "entropy"
                report.est_calls = len(pool)
                if acc:
                    report.teacher_accuracy = acc
            except (ValueError, KeyError, TypeError):
                report.entropy = None  # 回退

        if report.entropy is None:
            report.consistency = teacher_consistency(
                teacher, pool, labels, runs=consistency_runs, temperature=consistency_temperature
            )
            report.stability_mode = "consistency"
            report.est_calls = consistency_runs * len(pool)
            report.teacher_accuracy = teacher_accuracy(teacher, pool, labels)

    report.baseline = logreg_baseline(samples, labels)
    report.est_cost = report.est_calls * TOKENS_PER_CALL / 1000 * PRICE_PER_1K_TOKENS

    c, e, a, b = report.consistency, report.entropy, report.teacher_accuracy, report.baseline

    # ── 劝退条件 ────────────────────────────────────────────────
    if c is not None and c < CONSISTENCY_WARN:
        report.verdict = "stop"
        report.reasons.append(
            f"老师自一致性仅 {c:.1%}（温度 {consistency_temperature}），"
            f"边界样本摇摆严重，规则追不上一个自己都不稳定的老师。"
        )
    if e is not None and e > ENTROPY_WARN:
        report.verdict = "stop"
        report.reasons.append(
            f"老师判断的归一化熵高达 {e:.2f}（阈值 {ENTROPY_WARN}），"
            f"说明它对大量样本都没把握，任务边界模糊。"
        )
    if a is not None and a < TEACHER_ACC_WARN:
        report.verdict = "stop"
        report.reasons.append(
            f"老师准确率仅 {a:.1%}，低于 {TEACHER_ACC_WARN:.0%} 门槛——"
            f"固化上限就是这个数，规则再准也追不上一个判错的老师。"
        )
    if b is not None and b < BASELINE_WARN:
        report.verdict = "stop"
        report.reasons.append(f"逻辑回归基线仅 {b:.1%}，决策边界远超词级规则能表达的范围。")

    # ── 警告条件 ────────────────────────────────────────────────
    if report.verdict != "stop":
        if c is not None and c < CONSISTENCY_GO:
            report.verdict = "warn"
            report.reasons.append(f"一致性 {c:.1%} 未达 95%，准确率保留目标建议下调到 90%。")
        if e is not None and e > ENTROPY_GO:
            report.verdict = "warn"
            report.reasons.append(f"归一化熵 {e:.2f} 偏高（> {ENTROPY_GO}），存在一批老师也拿不准的样本。")
        if a is not None and a < TEACHER_ACC_GO:
            report.verdict = "warn"
            report.reasons.append(f"老师准确率 {a:.1%} 未达 90%，固化后的绝对准确率上限约 {a:.0%}。")
        if b is not None and b < BASELINE_GO:
            report.verdict = "warn"
            report.reasons.append(f"基线 {b:.1%} 未达 85%，规则直出率可能卡在 50% 左右。")

    small = [lb for lb, n in dist.items() if n < 20]
    if small:
        report.reasons.append(f"类别样本过少：{', '.join(f'{lb}({dist[lb]})' for lb in small)}，建议合并或补充。")

    return report
