"""运行 P0 命令并把真实输出渲染成终端风格图片。

为什么渲染而不是屏幕截图：
  1. 内容 100% 真实 —— 就是命令的实际输出
  2. 比屏幕截图清晰，适合放进 PPT
  3. 可复现，改命令重跑即可

用法：
    python capture_terminal.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).parent.parent
PROTO = ROOT / "02-项目原型"
OUT = Path(__file__).parent / "screenshots"
PY = sys.executable

BG = "#1E1E1E"
BAR = "#2D2D2D"
FG = "#D4D4D4"
DIM = "#8A8A8A"
GREEN = "#4EC9B0"
PROMPT = "#569CD6"

# 过滤 jieba 的启动噪音
NOISE = ("jieba", "Prefix dict", "Loading model", "Building prefix")


def run(cmd: list[str], env: dict | None = None) -> str:
    proc = subprocess.run(
        cmd,
        cwd=PROTO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, **(env or {})},
    )
    lines = (proc.stdout or "").splitlines()
    lines += [ln for ln in (proc.stderr or "").splitlines() if not any(n in ln for n in NOISE)]
    return "\n".join(ln for ln in lines if not any(n in ln for n in NOISE))


def render(title: str, prompt: str, output: str, path: Path) -> None:
    lines = output.splitlines() or ["(无输出)"]
    n = len(lines)
    height = max(3.2, 0.42 + n * 0.235 + 0.9)

    fig = plt.figure(figsize=(11.5, height), dpi=150, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 窗口标题栏
    ax.add_patch(plt.Rectangle((0, 1 - 0.55 / height), 1, 0.55 / height, color=BAR, zorder=1))
    for i, c in enumerate(("#FF5F56", "#FFBD2E", "#27C93F")):
        ax.plot(0.018 + i * 0.014, 1 - 0.275 / height, "o", color=c, markersize=5, zorder=2)
    ax.text(
        0.5, 1 - 0.275 / height, title,
        color=DIM, fontsize=8.5, ha="center", va="center", family="SimHei", zorder=2,
    )

    # 命令行
    top = 1 - 0.85 / height
    ax.text(0.018, top, prompt, color=PROMPT, fontsize=9.5, va="top", family="SimHei", zorder=2)

    # 输出正文
    ax.text(
        0.018, top - 0.34 / height, output,
        color=FG, fontsize=9.2, va="top", family="SimHei", zorder=2, linespacing=1.42,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    print(f"  ✓ {path.name}  ({n} 行)")


def main() -> int:
    print("\n  渲染终端截图\n")

    jobs = [
        (
            "01-check.png",
            "zeroinfer check — 可行性检测",
            "$ zeroinfer check tickets.jsonl --label-field label --teacher qwen2.5:7b",
            [PY, "-X", "utf8", "-m", "zeroinfer.cli", "check",
             "../04-数据/tickets.jsonl", "--label-field", "label",
             "--teacher", "qwen2.5:7b", "--sample", "120"],
            {"ZEROINFER_BASE_URL": "http://localhost:11434/v1", "ZEROINFER_API_KEY": "ollama"},
        ),
        (
            "02-fit.png",
            "zeroinfer fit — 规则提取",
            "$ zeroinfer fit tickets.jsonl --label-field label --out rules_tickets.py",
            [PY, "-X", "utf8", "-m", "zeroinfer.cli", "fit",
             "../04-数据/tickets.jsonl", "--label-field", "label",
             "--task", "电商工单分类", "--save-split", "../04-数据/split",
             "--out", "rules_tickets.py"],
            None,
        ),
        (
            "03-eval.png",
            "zeroinfer eval — 独立测试集评估",
            "$ zeroinfer eval rules_tickets.py --test split/test.jsonl --confusion",
            [PY, "-X", "utf8", "-m", "zeroinfer.cli", "eval",
             "rules_tickets.py", "--test", "../04-数据/split/test.jsonl", "--confusion"],
            None,
        ),
        (
            "04-inspect.png",
            "zeroinfer inspect — 逐条审查规则",
            "$ zeroinfer inspect rules_tickets.py",
            [PY, "-X", "utf8", "-m", "zeroinfer.cli", "inspect", "rules_tickets.py"],
            None,
        ),
        (
            "05-inspect-rule.png",
            "zeroinfer inspect --rule — 单条规则详情",
            "$ zeroinfer inspect rules_tickets.py --rule R01 --test split/test.jsonl",
            [PY, "-X", "utf8", "-m", "zeroinfer.cli", "inspect", "rules_tickets.py",
             "--rule", "R01", "--test", "../04-数据/split/test.jsonl"],
            None,
        ),
    ]

    for fname, title, prompt, cmd, env in jobs:
        output = run(cmd, env)
        render(title, prompt, output, OUT / fname)

    print(f"\n  已输出到 {OUT}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
