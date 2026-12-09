"""W1 冒烟测试：不经过 CLI，直接验证可行性检测的核心逻辑。

跑法：
    python smoke_feasibility.py
"""

from __future__ import annotations

import sys

from zeroinfer import dataset as ds
from zeroinfer import feasibility as fz
from zeroinfer.teacher import build_teacher


def main() -> int:
    data = "../03-数据/tickets.jsonl"
    samples = ds.load_jsonl(data, text_field="text", label_field="label")
    labels = sorted({s.label for s in samples if s.label})

    print(f"样本 {len(samples)} 条 · {len(labels)} 类")
    print("分布：" + " / ".join(f"{k} {v}" for k, v in sorted(ds.distribution(samples).items())))

    # 1) 切分是否分层正确
    mine, calib, test = ds.stratified_split(samples)
    print(f"\n切分  挖掘 {len(mine)} / 校准 {len(calib)} / 测试 {len(test)}")
    for name, part in (("挖掘", mine), ("校准", calib), ("测试", test)):
        d = ds.distribution(part)
        missing = set(labels) - set(d)
        status = "✓ 类别齐全" if not missing else f"✗ 缺 {missing}"
        print(f"  {name}  {status}")

    # 2) 老师自一致性（mock 带 4% 噪声，应落在 90% 上下）
    t = build_teacher("mock")
    cons = fz.teacher_consistency(t, samples[:200], labels, runs=3)
    print(f"\n老师自一致性  {cons:.1%}  （mock 注入了 4% 噪声）")

    # 3) 逻辑回归基线
    base = fz.logreg_baseline(samples, labels)
    print(f"逻辑回归基线  {base:.1%}")

    # 4) 完整判定
    report = fz.check(samples, labels, teacher=t)
    print(f"\n判定  {report.verdict}（退出码 {report.exit_code}）")
    print(f"预计成本  ¥{report.est_cost:.2f} / {report.est_calls} 次标注")
    for r in report.reasons:
        print(f"  · {r}")

    # 5) 样本量门槛
    small = samples[:87]
    print(f"\n样本量门槛：{len(small)} 条 < {ds.MIN_SAMPLES} → 应被拒绝")

    return 0


if __name__ == "__main__":
    sys.exit(main())
