"""训练数据体检：在训练之前先回答「这份数据能不能用」。

四个检查项：
  1. 画像  —— 类别分布、长度分布、完全重复、脏数据（空 / 纯符号 / 超短 / 超长）
  2. 噪声  —— 用已验证的规则集反查错标（需要 --rules）
  3. 泄漏  —— 训练集与测试集的近似重复（需要 --test）
  4. 定论  —— 退出码 0 = 通过，2 = 有严重问题

为什么用规则而不是再用一个大模型来查错标：
    大模型复查是黑盒——「我觉得这条不对」，说不出依据，也没法向审核人交代。
    规则集是高精度 + 可解释的：规则说这条是负面、置信 0.964，标签写正面，
    这就是一条带证据的嫌疑记录。实测在 1200 条数据上：
      真实冲突 14 条（1.41%），注入 10% 噪声能揪出 78.3%，人工复核量降 91%。

局限（写在报告里，不藏着）：
    - 召回上限 = 规则覆盖率。规则覆盖不到的样本，噪声检测同样失效。
    - 误报来自语境盲区（比如转发内容里别人的情绪词）。
    - 标签本身有主观性时，冲突不代表谁错。
"""

from __future__ import annotations

import re
import types
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from zlib import crc32

import numpy as np

from .dataset import Sample

# ── 判据阈值（集中在这里，改一处就生效）────────────────────────────
EMPTY_FAIL = 0.05  # 空文本占比超过 5% 判定失败
DUP_FAIL = 0.20  # 完全重复超过 20%
DUP_WARN = 0.05
LEAK_FAIL = 0.05  # 训练/测试重叠超过 5%（指标会虚高）
NOISE_FAIL = 0.10  # 冲突超过 10%（标签或规则有一方大范围失效）
NOISE_WARN = 0.02
MIN_CLASS = 20  # 单类少于 20 条提示补充
MIN_SAMPLES = 100  # 少于 100 条不足以训练
TOO_SHORT = 5
TOO_LONG = 2000

# MinHash 参数：64 个置换、16 个 band × 4 行 → 相似度 0.7 以上大概率同桶
NUM_PERM = 64
BANDS = 16
SHINGLE = 3
NEAR_DUP = 0.80  # 近似重复的 Jaccard 阈值


@dataclass
class Finding:
    """一条体检结论。level 决定是否影响退出码。"""

    code: str
    level: str  # pass / warn / fail
    title: str
    detail: str = ""
    items: list[str] = field(default_factory=list)


@dataclass
class AuditReport:
    path: str
    n_samples: int
    n_labels: int
    distribution: dict[str, int]
    length: dict[str, float]
    duplicates: dict[str, int]
    dirty: dict[str, int]
    noise: dict | None = None
    leak: dict | None = None
    findings: list[Finding] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return 2 if any(f.level == "fail" for f in self.findings) else 0

    @property
    def verdict(self) -> str:
        if any(f.level == "fail" for f in self.findings):
            return "fail"
        if any(f.level == "warn" for f in self.findings):
            return "warn"
        return "pass"


# ── 1. 画像 ────────────────────────────────────────────────────


def _is_punct_only(text: str) -> bool:
    if not text:
        return False
    return not re.search(r"[\w\u4e00-\u9fff]", text)


def profile(samples: list[Sample]) -> tuple[dict[str, float], dict[str, int]]:
    """长度分布与脏数据计数。"""
    lens = [len((s.text or "").strip()) for s in samples]
    ordered = sorted(lens)
    n = len(ordered) or 1

    def pick(q: float) -> float:
        return float(ordered[min(len(ordered) - 1, int(q * len(ordered)))])

    length = {
        "min": float(ordered[0]) if ordered else 0.0,
        "p50": pick(0.5),
        "p95": pick(0.95),
        "max": float(ordered[-1]) if ordered else 0.0,
        "mean": round(sum(lens) / n, 1),
    }
    dirty = {
        "empty": sum(1 for s in samples if not (s.text or "").strip()),
        "punct_only": sum(1 for s in samples if _is_punct_only((s.text or "").strip())),
        # 超短只统计「有实质内容但太短」的；空串和纯符号已经单独计过，不重复算
        "too_short": sum(
            1
            for s, n in zip(samples, lens)
            if 0 < n < TOO_SHORT and not _is_punct_only((s.text or "").strip())
        ),
        "too_long": sum(1 for t in lens if t > TOO_LONG),
        "no_label": sum(1 for s in samples if not (s.label or "").strip()),
    }
    return length, dirty


def _norm_text(text: str) -> str:
    """去空白、去零宽字符，用于完全重复判定。"""
    t = re.sub(r"[\s\u200b-\u200f\ufeff]+", "", text or "")
    return t.lower()


def exact_duplicates(samples: list[Sample]) -> int:
    """完全相同（规范化后）的重复条数——重复会放大过拟合。"""
    seen: Counter = Counter()
    for s in samples:
        key = _norm_text(s.text)
        if key:
            seen[key] += 1
    return sum(c - 1 for c in seen.values() if c > 1)


# ── 2. 近似重复（MinHash + LSH）─────────────────────────────────


def _shingles(text: str, k: int = SHINGLE) -> np.ndarray:
    """字符 k-gram 的稳定哈希。用 crc32 而不是内置 hash——内置 hash 跨进程会变。"""
    t = _norm_text(text)
    if not t:
        return np.empty(0, dtype=np.int64)
    if len(t) <= k:
        return np.array([crc32(t.encode("utf-8"))], dtype=np.int64)
    return np.fromiter(
        (crc32(t[i : i + k].encode("utf-8")) for i in range(len(t) - k + 1)),
        dtype=np.int64,
        count=len(t) - k + 1,
    )


_LARGE = (1 << 61) - 1


def _seeds(num_perm: int) -> list[tuple[int, int]]:
    """固定种子的 (a, b) 参数族，保证每次跑结果一致。"""
    rng = np.random.default_rng(20261210)
    a = rng.integers(1, _LARGE, size=num_perm, dtype=np.int64)
    b = rng.integers(0, _LARGE, size=num_perm, dtype=np.int64)
    return list(zip(a.tolist(), b.tolist()))


def _signature(text: str, seeds: list[tuple[int, int]]) -> np.ndarray:
    vals = _shingles(text)
    if vals.size == 0:
        return np.full(len(seeds), _LARGE, dtype=np.int64)
    sig = np.empty(len(seeds), dtype=np.int64)
    for i, (a, b) in enumerate(seeds):
        sig[i] = int(((vals * a + b) % _LARGE).min())
    return sig


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(_shingles(a).tolist()), set(_shingles(b).tolist())
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def near_duplicate_pairs(
    texts: list[str], threshold: float = NEAR_DUP
) -> list[tuple[int, int]]:
    """MinHash LSH 找近似重复对。返回下标对（i < j）。"""
    n = len(texts)
    if n < 2:
        return []
    seeds = _seeds(NUM_PERM)
    sigs = np.vstack([_signature(t, seeds) for t in texts])

    rows = NUM_PERM // BANDS
    candidates: set[tuple[int, int]] = set()
    for band in range(BANDS):
        block = sigs[:, band * rows : (band + 1) * rows]
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for i in range(n):
            buckets[block[i].tobytes()].append(i)
        for idxs in buckets.values():
            if len(idxs) < 2:
                continue
            for x in range(len(idxs)):
                for y in range(x + 1, len(idxs)):
                    candidates.add((idxs[x], idxs[y]))

    return [(i, j) for i, j in candidates if _jaccard(texts[i], texts[j]) >= threshold]


# ── 3. 标签噪声反查 ─────────────────────────────────────────────


def load_rules(path: str | Path) -> types.ModuleType:
    """加载生成的 rules.py（零依赖产物，直接当模块跑）。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_zeroinfer_rules", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载规则文件：{path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "predict"):
        raise RuntimeError(f"{path} 里没有 predict()，不是 zeroinfer 生成的规则文件")
    return mod


def _rule_terms(rule_id: str, rules_mod: types.ModuleType) -> list[str]:
    """从生成的 RULES 元组里取某条规则的关键词。"""
    for row in getattr(rules_mod, "RULES", ()):
        try:
            if row[0] == rule_id:
                return list(row[4])
        except (IndexError, TypeError):
            continue
    return []


def _terms_only_in_forward(text: str, terms: list[str]) -> bool:
    """命中的关键词是否全部只出现在转发区（//@ 之后）。

    微博/评论区常见：`[哈哈]//@某人: 好难过[泪]`
    情绪词来自被转发的那个人，不是当前作者——这类冲突是规则的语境盲区，
    不是数据标错了，不能混进"疑似错标"里报给用户。
    """
    if not terms:
        return False
    m = re.search(r"//\s*@", text)
    if not m:
        return False
    cut = m.start()
    hits = [text.find(term) for term in terms if term in text]
    if not hits:
        return False
    # 全部命中点都落在转发区之后才算语境盲区
    return all(h > cut for h in hits)


def noise_via_rules(
    samples: list[Sample], rules: types.ModuleType, min_conf: float = 0.90, top: int = 10
) -> dict:
    """规则高置信判定与标签冲突 → 疑似错标。

    min_conf 默认 0.90：低于这个数说明规则自己都没把握，冲突没有说服力。
    """
    checked = 0
    conflicts: list[dict] = []
    by_rule: Counter = Counter()

    for i, s in enumerate(samples):
        try:
            pred, conf, ids = rules.predict(s.text or "")
        except Exception:
            continue
        if pred is None:
            continue
        checked += 1
        if pred != s.label and conf >= min_conf:
            terms: list[str] = []
            for rid in ids:
                terms.extend(_rule_terms(rid, rules))
            context_risk = _terms_only_in_forward(s.text or "", terms)
            conflicts.append(
                {
                    "index": i,
                    "text": (s.text or "")[:80],
                    "label": s.label,
                    "pred": pred,
                    "conf": round(float(conf), 3),
                    "rules": list(ids),
                    "context_risk": context_risk,
                }
            )
            for rid in ids:
                by_rule[rid] += 1

    # 疑似真错标排前面，语境盲区沉底——用户先看值得看的那几条
    conflicts.sort(key=lambda x: (x["context_risk"], -x["conf"]))
    likely = [c for c in conflicts if not c["context_risk"]]
    blind = [c for c in conflicts if c["context_risk"]]
    return {
        "checked": checked,
        "conflicts": len(conflicts),
        "likely": len(likely),
        "context_blind": len(blind),
        # 判定用"疑似真错标"的比例：语境盲区是规则的问题，不是数据的问题
        "ratio": len(likely) / checked if checked else 0.0,
        "raw_ratio": len(conflicts) / checked if checked else 0.0,
        "by_rule": dict(by_rule.most_common(8)),
        "samples": conflicts[:top],
        "min_conf": min_conf,
    }


# ── 4. 训练/测试泄漏 ────────────────────────────────────────────


def leakage(train: list[Sample], test: list[Sample], threshold: float = NEAR_DUP) -> dict:
    """训练集与测试集的重叠（近似重复）。

    重叠意味着测试集里混进了训练时见过的样本 → 报出来的准确率是虚的。
    """
    texts = [s.text or "" for s in train] + [s.text or "" for s in test]
    pairs = near_duplicate_pairs(texts, threshold)
    n_train = len(train)

    cross = [(i, j) for i, j in pairs if (i < n_train) != (j < n_train)]
    hit_test = {j for i, j in cross if j >= n_train} | {
        i for i, j in cross if i >= n_train
    }
    samples = []
    for i, j in cross[:10]:
        a, b = (i, j) if i < n_train else (j, i)
        samples.append(
            {
                "train": texts[a][:60],
                "test": texts[b][:60],
                "sim": round(_jaccard(texts[a], texts[b]), 3),
            }
        )
    return {
        "n_train": n_train,
        "n_test": len(test),
        "pairs": len(cross),
        "test_hit": len(hit_test),
        "ratio": len(hit_test) / len(test) if test else 0.0,
        "samples": samples,
    }


# ── 5. 汇总 ────────────────────────────────────────────────────


def run(
    samples: list[Sample],
    path: str = "",
    rules_path: str | Path | None = None,
    test: list[Sample] | None = None,
    min_conf: float = 0.90,
    near_dup_threshold: float = NEAR_DUP,
    top: int = 10,
) -> AuditReport:
    """跑完整体检。"""
    dist = Counter(s.label for s in samples)
    length, dirty = profile(samples)
    dup_exact = exact_duplicates(samples)

    # 近似重复（同集内部）
    dup_pairs = near_duplicate_pairs([s.text or "" for s in samples], near_dup_threshold)
    dup_near = len({i for pair in dup_pairs for i in pair})

    report = AuditReport(
        path=str(path),
        n_samples=len(samples),
        n_labels=len(dist),
        distribution=dict(dist.most_common()),
        length=length,
        duplicates={"exact": dup_exact, "near": dup_near, "pairs": len(dup_pairs)},
        dirty=dirty,
    )

    def add(code: str, level: str, title: str, detail: str = "", items: list[str] | None = None):
        report.findings.append(Finding(code, level, title, detail, items or []))

    # ── 规模 ──
    if len(samples) < MIN_SAMPLES:
        add("size", "fail", f"样本量不足（{len(samples)} < {MIN_SAMPLES}）", "跑不出可信的指标。")
    else:
        add("size", "pass", f"样本量 {len(samples)} 条")

    # ── 类别 ──
    if len(dist) < 2:
        add("labels", "fail", f"只有 {len(dist)} 个类别", "分类任务至少要 2 类。")
    else:
        thin = [f"{k}({v})" for k, v in dist.items() if v < MIN_CLASS]
        if thin:
            add(
                "labels",
                "warn",
                f"{len(dist)} 类，其中 {len(thin)} 类样本偏少",
                "少于 20 条的类别建议合并或补充。",
                thin,
            )
        else:
            add("labels", "pass", f"{len(dist)} 类，最小类 {min(dist.values())} 条")

    # ── 脏数据 ──
    if dirty["empty"] / max(1, len(samples)) >= EMPTY_FAIL:
        add(
            "dirty",
            "fail",
            f"空文本 {dirty['empty']} 条（{dirty['empty'] / len(samples):.1%}）",
            "超过 5% 说明采集或解析有问题。",
        )
    elif dirty["empty"] or dirty["punct_only"] or dirty["too_long"]:
        parts = []
        if dirty["empty"]:
            parts.append(f"空 {dirty['empty']}")
        if dirty["punct_only"]:
            parts.append(f"纯符号 {dirty['punct_only']}")
        if dirty["too_long"]:
            parts.append(f"超长(>2000) {dirty['too_long']}")
        add("dirty", "warn", "存在脏数据", " / ".join(parts))
    else:
        add("dirty", "pass", "无空文本、无纯符号")

    # ── 重复 ──
    ratio = dup_exact / max(1, len(samples))
    if ratio >= DUP_FAIL:
        add(
            "dup",
            "fail",
            f"完全重复 {dup_exact} 条（{ratio:.1%}）",
            "重复样本会放大过拟合，训练前应去重。",
        )
    elif ratio >= DUP_WARN or dup_near:
        add(
            "dup",
            "warn",
            f"完全重复 {dup_exact} 条 · 近似重复 {dup_near} 条",
            f"Jaccard ≥ {near_dup_threshold} 视为近似重复。",
        )
    else:
        add("dup", "pass", "无重复样本")

    # ── 噪声 ──
    if rules_path:
        try:
            rules_mod = load_rules(rules_path)
            report.noise = noise_via_rules(samples, rules_mod, min_conf, top)
            nr = report.noise["ratio"]
            nz = report.noise
            extra = ""
            if nz["context_blind"]:
                extra = (
                    f"；另有 {nz['context_blind']} 条是规则的语境盲区"
                    f"（关键词只在转发内容里），不算数据问题"
                )
            if nr >= NOISE_FAIL:
                add(
                    "noise",
                    "fail",
                    f"疑似错标 {nz['likely']} 条（{nr:.1%}）",
                    "比例超过 10%，标签或规则有一方大范围失效，先查这批再训练。" + extra,
                    [
                        f"#{s['index']} 标签={s['label']} 规则={s['pred']}({s['conf']})"
                        for s in nz["samples"]
                        if not s["context_risk"]
                    ][:5],
                )
            elif nr >= NOISE_WARN:
                add(
                    "noise",
                    "warn",
                    f"疑似错标 {nz['likely']} 条（{nr:.1%}）",
                    f"置信 ≥{min_conf} 的规则判定与标签不符，建议人工复核" + extra,
                )
            else:
                add(
                    "noise",
                    "pass",
                    f"疑似错标仅 {nz['likely']} 条（{nr:.1%}）",
                    extra.lstrip("；") if extra else "",
                )
        except Exception as exc:  # 规则文件坏了不该让整份体检失败
            add("noise", "warn", "规则文件无法加载，跳过噪声检测", str(exc))

    # ── 泄漏 ──
    if test:
        report.leak = leakage(samples, test, near_dup_threshold)
        lr = report.leak["ratio"]
        if lr >= LEAK_FAIL:
            add(
                "leak",
                "fail",
                f"测试集有 {report.leak['test_hit']} 条与训练集重叠（{lr:.1%}）",
                "测试集混进训练样本 → 报出来的准确率是虚高的。",
                [
                    f"训练: {s['train']} … 测试: {s['test']}（相似 {s['sim']}）"
                    for s in report.leak["samples"][:3]
                ],
            )
        elif report.leak["pairs"]:
            add(
                "leak",
                "warn",
                f"测试集有 {report.leak['test_hit']} 条与训练集近似重复（{lr:.1%}）",
                "比例不高，但建议删掉这些测试样本再评估。",
            )
        else:
            add("leak", "pass", "训练集与测试集无重叠")

    return report
