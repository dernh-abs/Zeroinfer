"""生成直出率相关的演示图表。

用法：
    python make_charts.py

产物：
    chart_impact.png   直出率对成本/延迟/准确率的影响曲线
    chart_teacher.png  老师质量对直出率的影响（实测）

所有数字的来源见同目录的「直出率影响说明.md」。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).parent

# ── 实测值（本机 Ollama qwen2.5:7b，4 并发；100 条样本）───────────────────
MEASURED = {
    "coverage": 0.676,          # 直出率
    "rule_precision": 1.000,    # 规则直出准确率
    "teacher_accuracy": 0.892,  # qwen2.5:7b 对人工标注的准确率
    "teacher_qps": 15.1,        # 模型批量吞吐（条/秒）
    "rule_qps": 251193.0,       # 规则批量吞吐（条/秒）
    "teacher_p50": 85.0,        # 模型单条延迟 P50（ms）
    "rule_p50": 0.003,          # 规则单条延迟 P50（ms）
}

# ── 云端场景假设值（本地模型无 token 账单，此项仅用于云端对比）────────────
CLOUD_ASSUMED = {
    "daily_cost": 100.0,  # 元/天，原全部走云端模型；换成真实账单
}

# 老师质量实验（实测，测试集统一用人工标注评估）
TEACHER_EXP = [
    ("人工标注\ngold", 64.7, 100.0),
    ("qwen2.5:7b", 57.4, 89.7),
    ("噪声 4%", 61.8, 83.3),
    ("噪声 15%", 25.0, 82.4),
    ("噪声 30%", 2.9, 100.0),
]


def blended_qps(cov: float) -> float:
    """综合吞吐：直出部分走规则，回退部分走模型。"""
    return 1.0 / ((1 - cov) / MEASURED["teacher_qps"] + cov / MEASURED["rule_qps"])


def blended_latency(cov: float) -> float:
    """平均延迟（ms）。"""
    return cov * MEASURED["rule_p50"] + (1 - cov) * MEASURED["teacher_p50"]


def chart_impact() -> None:
    cov = [i / 100 for i in range(0, 101, 2)]
    qps = [blended_qps(c) for c in cov]
    accuracy = [
        (c * MEASURED["rule_precision"] + (1 - c) * MEASURED["teacher_accuracy"]) * 100
        for c in cov
    ]

    fig, ax1 = plt.subplots(figsize=(10, 5.6), dpi=160)

    ax1.plot(cov, qps, color="#378ADD", lw=2.4, label="综合吞吐（条/秒）")
    ax1.set_xlabel("直出率", fontsize=11)
    ax1.set_ylabel("综合吞吐（条/秒，对数轴）", fontsize=11, color="#378ADD")
    ax1.tick_params(axis="y", labelcolor="#378ADD")
    ax1.set_xlim(0, 1)
    # 跨 4 个数量级（15 → 25 万），线性轴会把 0~95% 的变化全部压平
    ax1.set_yscale("log")
    ax1.set_ylim(10, 400000)
    ax1.grid(alpha=0.25, ls=":", which="both")

    ax2 = ax1.twinx()
    ax2.plot(cov, accuracy, color="#D85A30", lw=2.4, label="整体准确率（%）")
    ax2.set_ylabel("整体准确率（%）", fontsize=11, color="#D85A30")
    ax2.tick_params(axis="y", labelcolor="#D85A30")
    ax2.set_ylim(85, 100.5)

    c0 = MEASURED["coverage"]
    q0 = blended_qps(c0)
    a0 = (c0 * MEASURED["rule_precision"] + (1 - c0) * MEASURED["teacher_accuracy"]) * 100
    ax1.axvline(c0, color="#888780", lw=1, ls=":")
    ax1.scatter([c0], [q0], color="#378ADD", s=60, zorder=5)
    ax2.scatter([c0], [a0], color="#D85A30", s=60, zorder=5)

    ax1.annotate(
        f"当前工作点 {c0:.1%}\n"
        f"吞吐 {q0:.1f} 条/秒（提速 {q0 / MEASURED['teacher_qps']:.1f}×）\n"
        f"平均延迟 {blended_latency(c0):.1f}ms（纯模型 {MEASURED['teacher_p50']:.0f}ms）\n"
        f"整体准确率 {a0:.1f}%（纯模型 {MEASURED['teacher_accuracy']:.1%}）",
        xy=(c0, q0),
        xytext=(0.08, 95),
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.55", fc="#F1EFE8", ec="#B4B2A9", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#888780", lw=1),
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9.5)

    ax1.set_title("直出率同时决定吞吐、延迟与准确率（本机实测）", fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(OUT / "chart_impact.png", facecolor="white")
    plt.close(fig)


def chart_teacher() -> None:
    names = [n for n, _, _ in TEACHER_EXP]
    cov = [c for _, c, _ in TEACHER_EXP]
    acc = [a for _, _, a in TEACHER_EXP]

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=160)
    x = range(len(names))
    w = 0.36

    b1 = ax.bar([i - w / 2 for i in x], cov, w, label="直出率（%）", color="#378ADD")
    b2 = ax.bar([i + w / 2 for i in x], acc, w, label="直出准确率（%）", color="#1D9E75")

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("百分比（%）", fontsize=11)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.legend(fontsize=10, loc="upper right")
    ax.set_title("训练标签质量决定直出率（测试集统一用人工标注评估）", fontsize=13, pad=12)

    fig.tight_layout()
    fig.savefig(OUT / "chart_teacher.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    chart_impact()
    chart_teacher()
    print("已生成：chart_impact.png / chart_teacher.png")
