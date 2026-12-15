"""加权规则 vs 硬投票：验证 RuleFit 思路能不能同时提高覆盖率和准确率。

两种组合方式：
  A. 硬投票（现方案）：命中多条规则 → 同标签取最大置信度，跨标签取票差 → 过 δ 才直出
  B. 加权评分（RuleFit）：每条规则当 0/1 特征，Lasso 学权重，score = Σ w_i·r_i(x)，
     |score| 超过阈值才直出

B 的关键优势：单条规则不需要自己精度够高——只要它在组合里贡献正权重。
A 的问题是每条规则都得单独过关，大多数规则被 95% 门槛挡在门外。

严格流程（避免用 test 调参）：
  在 mine 上挖候选 → 在 calib 上学权重和阈值 → 在 test 上只测一次
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))

from zeroinfer import dataset as ds  # noqa: E402
from zeroinfer.miners import pattern  # noqa: E402
from zeroinfer.rule import score as rule_score  # noqa: E402

def split_seeded(samples: list[ds.Sample], seed: int):
    """按类别分层切成 mine 60% / calib 20% / test 20%，seed 控制顺序。"""
    import random

    by_label: dict[str, list[ds.Sample]] = {}
    for s in samples:
        by_label.setdefault(s.label, []).append(s)
    mine, calib, test = [], [], []
    rng = random.Random(seed)
    for lb, rows in by_label.items():
        rows = rows[:]
        rng.shuffle(rows)
        n = len(rows)
        a, b = int(n * 0.6), int(n * 0.8)
        mine += rows[:a]
        calib += rows[a:b]
        test += rows[b:]
    rng.shuffle(mine)
    rng.shuffle(calib)
    rng.shuffle(test)
    return mine, calib, test


def build_features(samples: list[ds.Sample], rules: list) -> np.ndarray:
    X = np.zeros((len(samples), len(rules)), dtype=np.float32)
    for i, s in enumerate(samples):
        t = s.text or ""
        for j, r in enumerate(rules):
            if r.matches(t):
                X[i, j] = 1.0
    return X


def run_once(samples: list[ds.Sample], seed: int, verbose: bool = False, C: float = 1.0, max_rules: int = 0):
    mine, calib, test = split_seeded(samples, seed)
    labels = sorted({s.label for s in samples})
    if len(labels) != 2:
        return None

    mine_t = [s.text for s in mine]
    mine_g = [s.label for s in mine]
    cands = pattern.mine(mine_t, mine_g, labels, min_precision=0.55, max_terms=3)

    kept = []
    calib_t = [x.text for x in calib]
    calib_g = [x.label for x in calib]
    for r in cands:
        s = rule_score(r, calib_t, calib_g)
        if s.support >= 5 and s.precision >= 0.60:
            kept.append(s)
    kept.sort(key=lambda r: -(r.precision * np.log1p(r.support)))
    kept = kept[:900]
    if not kept:
        return None

    Xc = build_features(calib, kept)
    yc = np.array([1 if s.label == labels[-1] else 0 for s in calib])
    clf = LogisticRegression(
        penalty="l1", solver="liblinear", C=C, max_iter=2000,
        class_weight="balanced", l1_ratio=1.0,
    )
    clf.fit(Xc, yc)

    # 可选：只保留权重最大的 K 条，避免几百条规则不可审计
    coef = clf.coef_[0]
    if max_rules and (coef != 0).sum() > max_rules:
        keep_idx = np.argsort(-np.abs(coef))[:max_rules]
        mask = np.zeros_like(coef, dtype=bool)
        mask[keep_idx] = True
        coef = np.where(mask, coef, 0.0)
        clf.coef_[0] = coef

    score_c = Xc @ clf.coef_[0] + clf.intercept_[0]
    pred_c = score_c > 0
    true_c = yc == 1
    best_tau, best_cov = None, -1.0
    for tau in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5):
        sel = np.abs(score_c) >= tau
        if not sel.any():
            continue
        acc = (pred_c[sel] == true_c[sel]).mean()
        if acc >= 0.97 and sel.mean() > best_cov:
            best_cov, best_tau = sel.mean(), tau
    if best_tau is None:
        best_tau = 2.5

    Xt = build_features(test, kept)
    yt = np.array([1 if s.label == labels[-1] else 0 for s in test])
    score_t = Xt @ clf.coef_[0] + clf.intercept_[0]
    pred_t = score_t > 0
    sel_t = np.abs(score_t) >= best_tau
    cov_t = float(sel_t.mean())
    acc_t = float((pred_t[sel_t] == yt[sel_t]).mean()) if sel_t.any() else 0.0
    n_active = int((np.abs(clf.coef_[0]) > 1e-6).sum())

    if verbose:
        print(f"  seed {seed:>2}  候选 {len(cands):>5} → 粗筛 {len(kept):>4} → L1 保留 {n_active:>4}"
              f"  τ={best_tau:<4} 直出 {cov_t:>6.1%} 准确 {acc_t:>6.1%}")
    return cov_t, acc_t, n_active


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--c", type=float, default=1.0, help="L1 正则强度的倒数，越小规则越少")
    ap.add_argument("--max-rules", type=int, default=0, help="非零权重规则数上限，0 表示不限制")
    a = ap.parse_args()

    samples = ds.load_jsonl(a.data, "text", "label")
    labels = sorted({s.label for s in samples})
    print(f"\n=== {Path(a.data).stem} · {len(samples)} 条 · {len(labels)} 类 · C={a.c} max_rules={a.max_rules or '不限'} ===\n")
    if len(labels) != 2:
        print("  多分类未在本实验覆盖（需 one-vs-rest），跳过")
        return 0

    covs, accs, ns = [], [], []
    for seed in range(1, a.seeds + 1):
        out = run_once(samples, seed, verbose=True, C=a.c, max_rules=a.max_rules)
        if not out:
            print(f"  seed {seed}: 无可用规则")
            continue
        covs.append(out[0])
        accs.append(out[1])
        ns.append(out[2])

    if not covs:
        return 1

    def stat(v):
        m = sum(v) / len(v)
        return m, (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5, min(v), max(v)

    cm, cs, cmin, cmax = stat(covs)
    am, asd, amin, amax = stat(accs)
    print("-" * 60)
    print(f"  直出率      {cm:>6.1%} ± {cs * 100:>4.1f}pt   （{cmin:.1%} ~ {cmax:.1%}）")
    print(f"  直出准确率  {am:>6.1%} ± {asd * 100:>4.1f}pt   （{amin:.1%} ~ {amax:.1%}）")
    print(f"  活跃规则    {sum(ns) / len(ns):>6.1f} 条")
    print(f"  过 70% 直出门槛：{sum(1 for c in covs if c >= 0.70)}/{len(covs)}")
    print(f"  过 95% 准确门槛：{sum(1 for x in accs if x >= 0.95)}/{len(accs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
