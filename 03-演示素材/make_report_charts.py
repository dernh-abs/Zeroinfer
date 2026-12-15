"""生成提交文档用的图表（数据全部来自当前产物与实测结果）。

用法：
    python make_report_charts.py

产物（03-演示素材/charts/）：
    fig_decision_curve.png   覆盖率-直出准确率决策曲线（微博 1,200 条测试集）
    fig_cost_curve.png       直出率对综合吞吐和模型调用量的影响
    fig_sota_compare.png     ChnSentiCorp 酒店评论：同口径准确率对比
    fig_dataset_matrix.png   5 个数据集：词级基线 vs 规则直出率
    fig_seed_spread.png      微博 15 种随机切分的直出率分布
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTO = ROOT / "02-项目原型"
OUT = HERE / "charts"

BLUE = "#1d4ed8"
DARK = "#0f2a4a"
GREY = "#94a3b8"
ORANGE = "#d97706"
RED = "#dc2626"


def _load_rules():
    spec = importlib.util.spec_from_file_location("rules_weibo", PROTO / "rules_weibo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fig_decision_curve() -> None:
    """在当前 130 条规则 + 独立测试集 1,200 条上扫描 margin。"""
    mod = _load_rules()
    rows = [
        json.loads(line)
        for line in (ROOT / "04-数据" / "split_weibo" / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pts = []
    for r in rows:
        s = mod.score(r["text"])
        order = sorted(s.items(), key=lambda kv: -kv[1])
        lab, top = order[0]
        second = order[1][1] if len(order) > 1 else 0.0
        pts.append((top - second, lab == r["label"]))
    pts.sort(key=lambda x: -x[0])

    xs: list[float] = []
    ys: list[float] = []
    # 在若干个阈值上取样（沿 margin 由高到低）
    n = len(pts)
    for k in range(1, n + 1):
        # 每 20 条取一个点，最后一个点必取（跳过极少样本的噪声段）
        if k < 10:
            continue
        if k % 20 != 0 and k != n:
            continue
        sel = pts[:k]
        xs.append(100.0 * k / n)
        ys.append(100.0 * sum(1 for _, ok in sel if ok) / k)
    # 全量点
    xs_all = 100.0 * len(pts) / n
    ys_all = 100.0 * sum(1 for _, ok in pts if ok) / n
    if xs[-1] != xs_all:
        xs.append(xs_all)
        ys.append(ys_all)

    fig, ax = plt.subplots(figsize=(9.6, 5.2), dpi=170)
    ax.plot(xs, ys, color=BLUE, lw=2.2)
    ax.axhline(95.0, color=GREY, lw=1, ls="--")
    ax.text(1.5, 95.2, "BERT-base 95.0%", color="#64748b", fontsize=8.5, va="bottom", ha="left")

    # 工作点 δ = 5.012 → 89.0% / 98.9%
    ax.scatter([89.0], [98.9], color=ORANGE, s=46, zorder=5)
    ax.annotate(
        "工作点 δ=5.012\n直出 89.0%，准确率 98.9%",
        xy=(89.0, 98.9), xytext=(62, 96.2),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2),
        color="#7c2d12",
    )
    ax.annotate(
        f"不过滤（全量输出）\n覆盖 100%，准确率 {ys_all:.1f}%",
        xy=(100, ys_all), xytext=(70, 90.4),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
        color="#334155",
    )
    ax.set_xlim(0, 102)
    ax.set_ylim(88, 100.5)
    ax.set_xlabel("直出率（覆盖率，%）", fontsize=10.5)
    ax.set_ylabel("直出准确率（%）", fontsize=10.5)
    ax.set_title("决策曲线：覆盖率与直出准确率（微博情感 1,200 条独立测试集）", fontsize=12.5, color=DARK, pad=10)
    ax.grid(alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(OUT / "fig_decision_curve.png", facecolor="white")
    plt.close(fig)
    print("saved fig_decision_curve.png")


def fig_cost_curve() -> None:
    """直出率 → 综合吞吐 与 模型调用量比例。吞吐按实测换算：
    规则 9,300 条/秒（6,000 条 0.64 秒）；模型 11.6 条/秒（qwen2.5:7b，4 并发实测）。"""
    t_rule = 6000 / 0.644   # ≈9317 条/秒
    t_model = 11.6

    cov = [i / 100 for i in range(0, 101, 2)]
    qps = [1.0 / ((1 - c) / t_model + c / t_rule) for c in cov]
    calls = [(1 - c) * 100 for c in cov]

    fig, ax1 = plt.subplots(figsize=(9.6, 5.2), dpi=170)
    ax1.plot(cov, qps, color=BLUE, lw=2.4)
    ax1.set_yscale("log")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(10, 12000)
    ax1.set_xlabel("直出率", fontsize=10.5)
    ax1.set_ylabel("综合吞吐（条/秒，对数轴）", fontsize=10.5, color=BLUE)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax1.tick_params(axis="x", labelcolor="#334155")
    ax1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xticklabels(["0", "20%", "40%", "60%", "80%", "100%"])
    ax1.grid(alpha=0.25, ls=":", which="both")

    ax2 = ax1.twinx()
    ax2.plot(cov, calls, color=ORANGE, lw=1.6, ls="--")
    ax2.set_ylabel("需调用模型的样本比例（%）", fontsize=10.5, color=ORANGE)
    ax2.tick_params(axis="y", labelcolor=ORANGE)
    ax2.set_ylim(0, 100)

    c0 = 0.895
    q0 = 1.0 / ((1 - c0) / t_model + c0 / t_rule)
    ax1.scatter([c0], [q0], color=BLUE, s=46, zorder=5)
    ax1.annotate(
        f"当前工作点 89.5%\n吞吐 ≈ {q0:.0f} 条/秒（纯模型 {t_model}）\n模型调用 10.5%",
        xy=(c0, q0), xytext=(0.30, 1600),
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.45", fc="#f1f5f9", ec="#cbd5e1", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.1),
    )
    ax1.set_title("直出率决定吞吐与模型调用量（按实测吞吐换算）", fontsize=12.5, color=DARK, pad=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cost_curve.png", facecolor="white")
    plt.close(fig)
    print("saved fig_cost_curve.png")


def fig_sota_compare() -> None:
    """ChnSentiCorp 酒店评论：公开对照 + 本次实测。"""
    items = [
        ("ZeroInfer 全量输出", 80.6, "ours"),
        ("FastText", 82.8, "other"),
        ("Word2Vec", 83.1, "other"),
        ("BERT-base", 95.0, "other"),
        ("RoBERTa-wwm-ext-large", 95.8, "other"),
        ("ZeroInfer 高置信子集（15.9%）", 96.2, "ours_hi"),
    ]
    items.sort(key=lambda x: x[1])
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    colors = []
    for _, _, kind in items:
        colors.append(ORANGE if kind == "ours" else (BLUE if kind == "ours_hi" else "#cbd5e1"))

    fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=170)
    bars = ax.barh(names, vals, color=colors, height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 0.35, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9.5, color="#1e293b")
    ax.set_xlim(70, 100)
    ax.set_xlabel("准确率（%）", fontsize=10.5)
    ax.set_title("ChnSentiCorp 酒店评论：同口径准确率对比", fontsize=12.5, color=DARK, pad=10)
    ax.grid(axis="x", alpha=0.25, ls=":")
    ax.tick_params(axis="y", labelsize=9.5)
    note = "ZeroInfer 高置信子集只覆盖 15.9% 的样本，其余样本待复核或交回模型"
    ax.text(0.995, 0.03, note, transform=ax.transAxes, ha="right", fontsize=8.5, color="#64748b")
    fig.tight_layout()
    fig.savefig(OUT / "fig_sota_compare.png", facecolor="white")
    plt.close(fig)
    print("saved fig_sota_compare.png")


def fig_dataset_matrix() -> None:
    """5 个数据集：词级基线 vs 加权规则直出率。"""
    names = ["微博情感", "电商商品类目", "电商评论情感", "酒店评论", "TNEWS 15 类"]
    base = [89.1, 88.3, 89.3, 88.1, 44.8]
    direct = [80.4, 40.2, 24.0, 15.6, 0.0]

    x = range(len(names))
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=170)
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], base, w, color="#cbd5e1", label="词级基线（TF-IDF + 逻辑回归）")
    b2 = ax.bar([i + w / 2 for i in x], direct, w, color=BLUE, label="加权规则直出率")
    for i, v in enumerate(base):
        ax.text(i - w / 2, v + 1.2, f"{v:.0f}%", ha="center", fontsize=8.5, color="#475569")
    for i, v in enumerate(direct):
        if i == 4:
            ax.text(i + w / 2, 2, "劝退", ha="center", fontsize=8.5, color=RED, rotation=0)
        else:
            ax.text(i + w / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.5, color=DARK)
    ax.axhline(70, color=ORANGE, lw=1.2, ls="--")
    ax.text(4.55, 71.5, "70% 直出门槛", color="#b45309", fontsize=8.5, ha="right")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("百分比（%）", fontsize=10.5)
    ax.set_title("5 个数据集：词级基线接近，规则直出率相差 5 倍", fontsize=12.5, color=DARK, pad=10)
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    ax.grid(axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(OUT / "fig_dataset_matrix.png", facecolor="white")
    plt.close(fig)
    print("saved fig_dataset_matrix.png")


def fig_seed_spread() -> None:
    """15 种随机切分的直出率（bench_seeds 实测）。"""
    vals = [79.0, 79.8, 88.4, 81.7, 80.0, 89.8, 48.6, 88.8, 47.3,
            90.5, 90.3, 71.7, 92.0, 89.1, 89.2]
    accs = [99.3, 99.9, 99.4, 99.4, 99.2, 98.9, 99.8, 98.9, 99.3,
            99.4, 99.4, 98.8, 99.1, 98.6, 99.3]
    mean = sum(vals) / len(vals)
    sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5

    fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=170)
    xs = list(range(1, len(vals) + 1))
    ax.axhspan(mean - sd, mean + sd, color=BLUE, alpha=0.08)
    ax.axhline(mean, color=BLUE, lw=1.6)
    ax.axhline(70, color=ORANGE, lw=1.2, ls="--")
    ax.scatter(xs, vals, s=40, color=BLUE, zorder=5)
    ax.text(15.3, mean + 1.5, f"均值 {mean:.1f}% ± {sd:.1f}", color=DARK, fontsize=9, ha="right")
    ax.text(15.3, 71.5, "70% 门槛", color="#b45309", fontsize=8.5, ha="right")
    for i, v in enumerate(vals):
        if v < 70:
            ax.scatter([i + 1], [v], s=46, color=RED, zorder=6)
            ax.text(i + 1, v - 6, f"{v:.0f}%", ha="center", fontsize=8, color=RED)
    ax.set_xlim(0.3, 15.7)
    ax.set_ylim(35, 100)
    ax.set_xticks(xs)
    ax.set_xlabel("切分编号", fontsize=10.5)
    ax.set_ylabel("直出率（%）", fontsize=10.5)
    ax.set_title("微博情感 6,000 条：15 种随机切分的直出率（13/15 达到 70%）", fontsize=12.5, color=DARK, pad=10)
    ax.grid(axis="y", alpha=0.25, ls=":")
    fig.tight_layout()
    fig.savefig(OUT / "fig_seed_spread.png", facecolor="white")
    plt.close(fig)
    print("saved fig_seed_spread.png")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_decision_curve()
    fig_cost_curve()
    fig_sota_compare()
    fig_dataset_matrix()
    fig_seed_spread()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
