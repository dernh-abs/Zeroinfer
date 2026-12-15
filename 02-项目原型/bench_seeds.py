"""稳定性实验：同一份数据、同一版代码，只换随机切分，看指标抖多少。

为什么必须跑这个：
    每次优化后我只报「最后一次、最好的那次」，等于把最好的运气当能力。
    真实交付给客户时，他拿到的切分是随机的——所以该报的是均值 ± 标准差，
    不是某一次的峰值。

跑法：
    python bench_seeds.py <数据文件> [--seeds 8]

    每个种子：打乱 → fit（--save-split）→ eval（在独立 test 上）→ 记录
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from pathlib import Path

PY = Path(sys.executable)
WORK = Path(__file__).resolve().parent / "_bench"

RE_COV = re.compile(r"直出率\s+([\d.]+)%")
RE_ACC = re.compile(r"直出准确率\s+([\d.]+)%")
RE_RULES = re.compile(r"规则数\s+(\d+)")


def run_cli(args: list[str]) -> str:
    proc = subprocess.run(
        [str(PY), "-X", "utf8", "-m", "zeroinfer.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = proc.stdout + proc.stderr
    # 去掉 jieba 首次加载的噪音
    return "\n".join(
        line
        for line in out.splitlines()
        if not any(k in line for k in ("jieba", "Prefix dict", "Loading model", "Building prefix"))
    )


def one_seed(data_path: Path, rows: list[dict], seed: int) -> tuple[float, float, int]:
    WORK.mkdir(exist_ok=True)
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)

    src = WORK / f"data_s{seed}.jsonl"
    with src.open("w", encoding="utf-8") as f:
        for r in shuffled:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rules = WORK / f"rules_s{seed}.py"
    split = WORK / f"split_s{seed}"

    fit_out = run_cli(
        [
            "fit",
            str(src),
            "--label-field",
            "label",
            "--out",
            str(rules),
            "--save-split",
            str(split),
        ]
    )
    if not rules.exists():
        tail = fit_out.strip().splitlines()[-3:]
        raise RuntimeError(f"seed {seed} fit 失败：{tail}")

    ev = run_cli(["eval", str(rules), "--test", str(split / "test.jsonl")])
    cov = RE_COV.search(ev)
    acc = RE_ACC.search(ev)
    n = RE_RULES.search(fit_out)
    if not cov or not acc:
        raise RuntimeError(f"seed {seed} 解析失败：{ev[-200:]}")
    return float(cov.group(1)), float(acc.group(1)), int(n.group(1)) if n else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args()

    rows = [json.loads(line) for line in Path(a.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    name = Path(a.data).stem
    print(f"\n=== {name} · {len(rows)} 条 · {a.seeds} 种切分 ===\n")
    print(f"{'seed':>5} {'直出率':>8} {'直出准确率':>10} {'规则数':>6}")
    print("-" * 34)

    covs, accs, ns = [], [], []
    for seed in range(1, a.seeds + 1):
        try:
            cov, acc, n = one_seed(Path(a.data), rows, seed)
        except RuntimeError as e:
            print(f"{seed:>5}  {e}")
            continue
        covs.append(cov)
        accs.append(acc)
        ns.append(n)
        print(f"{seed:>5} {cov:>7.1f}% {acc:>9.1f}% {n:>6}")

    if not covs:
        print("\n没有成功的样本")
        return 1

    def stat(v: list[float]) -> tuple[float, float, float, float]:
        m = sum(v) / len(v)
        var = sum((x - m) ** 2 for x in v) / len(v)
        return m, var**0.5, min(v), max(v)

    cm, cs, cmin, cmax = stat(covs)
    am, asd, amin, amax = stat(accs)

    print("-" * 34)
    print(f"{'均值':>5} {cm:>7.1f}% {am:>9.1f}% {sum(ns) / len(ns):>6.1f}")
    print(f"{'标准差':>5} {cs:>7.1f}  {asd:>9.1f}")
    print(f"{'区间':>5} {cmin:.1f}~{cmax:.1f}%  {amin:.1f}~{amax:.1f}%")
    print()
    print(f"  诚实口径：直出率 {cm:.1f}% ± {cs:.1f} pt，直出准确率 {am:.1f}% ± {asd:.1f} pt")
    print(f"  过 70% 门槛的种子：{sum(1 for c in covs if c >= 70)}/{len(covs)}")
    print(f"  过 95% 准确率门槛的种子：{sum(1 for a_ in accs if a_ >= 95)}/{len(accs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
