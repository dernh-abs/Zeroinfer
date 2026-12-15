"""ZeroInfer command line interface, implemented with the standard library."""

from __future__ import annotations

import argparse
import json
from collections import Counter
import sys
from pathlib import Path

from . import audit as au
from . import config as cfg
from . import dataset as ds
from . import feasibility as fz
from .teacher import build_teacher

SEP = "─" * 46

GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
DIM = "\033[2m"
RESET = "\033[0m"


def _c(text: str, color: str) -> str:
    return text if not sys.stdout.isatty() else f"{color}{text}{RESET}"


def _mark(ok: bool, good: str, bad: str) -> str:
    return f"√ {good}" if ok else f"× {bad}"


def _probe_labels() -> list[str]:
    """无标签数据时，ask 老师之前需要一个初始标签集合。

    W1 阶段先用 mock 的内置标签表兜底；接真实模型时应改为
    由模型自己归纳类别，或强制要求 --labels 参数。
    """
    from .teacher import MockTeacher

    return sorted(MockTeacher.KEYWORDS)


def _cmd_check(args: argparse.Namespace) -> int:
    try:
        samples = ds.load_jsonl(args.data, args.text_field, args.label_field)
    except (FileNotFoundError, ValueError) as e:
        print(_c(f"\n  × {e}\n", RED))
        return 2

    pending = [s.id for s in samples if s.review_status and s.review_status != "approved"]
    if pending:
        print(_c(f"\n  × 有 {len(pending)} 条标签尚未人工确认；请先将复核通过的行标记为 review_status=approved。\n", RED))
        return 2

    if len(samples) < args.min_samples:
        dist = ds.distribution(samples) if args.label_field else {}
        print(_c(f"\n  × 样本量不足：{len(samples)} 条 < 最小要求 {args.min_samples} 条\n", RED))
        print("  规则挖掘在这么少的样本上必然过拟合，线上会崩。")
        if dist:
            print("  当前分布：" + " / ".join(f"{k} {v}" for k, v in dist.items()))
            small = [f"{k} 仅 {v} 条" for k, v in dist.items() if v < 20]
            if small:
                print("  优先补充：" + "；".join(small))
        print(f"\n  建议：补到 {args.min_samples} 条以上再跑。\n")
        return 2

    # 不传 --teacher 也能跑：只做词级基线检查，不测老师
    teacher = None
    if args.teacher:
        try:
            teacher = build_teacher(args.teacher, args.base_url, args.api_key, args.concurrency)
        except RuntimeError as e:
            print(_c(f"\n  × {e}\n", RED))
            return 1
    elif args.label_field is None:
        print(_c("\n  × 数据没有标签时必须指定 --teacher 现场标注。\n", RED))
        return 1

    # 无标签则由老师现场标注
    if args.label_field is None:
        print("\n  未提供 --label-field，由老师现场标注全部样本…")
        labels = _probe_labels()
        for s, lb in zip(samples, teacher.label([s.text for s in samples], labels)):
            s.label = lb
        label_source = f"老师现场标注（{teacher.name}）"
    else:
        labels = sorted({s.label for s in samples if s.label})
        if len(labels) < 2:
            print(_c(f"\n  × 标签种类不足：只发现 {labels}\n", RED))
            return 2
        label_source = f"数据自带标签（{args.label_field}）"

    report = fz.check(
        samples,
        labels,
        teacher=teacher,
        consistency_runs=args.consistency_runs,
        consistency_sample=args.sample,
        consistency_temperature=args.consistency_temperature,
        use_probs=not args.no_probs,
    )

    if args.json:
        print(json.dumps(report.__dict__, ensure_ascii=False, indent=2))
        return report.exit_code

    # ── 终端输出 ────────────────────────────────────────────────
    print("\n  ZeroInfer · 可行性检测\n")
    dist_str = " / ".join(f"{k} {v}" for k, v in sorted(report.distribution.items()))
    print(f"  样本  {report.n_samples} 条 · {report.n_labels} 类（{dist_str}）")
    print(f"  标签  {label_source}")
    mode_desc = "1 次调用读概率熵" if report.stability_mode == "entropy" else f"{args.consistency_runs} 轮自一致性"
    teacher_desc = teacher.name if teacher else "未指定（仅词级基线）"
    print(f"  老师  {teacher_desc} · {mode_desc}")
    print(f"\n  {SEP}")

    if report.entropy is not None:
        e = report.entropy
        tag = _mark(e <= fz.ENTROPY_GO, "判断笃定", "判断犹豫")
        if fz.ENTROPY_GO < e <= fz.ENTROPY_WARN:
            tag = "▼ 有摇摆"
        print(f"  归一化熵        {e:>6.2f}    {tag}   （0=笃定 1=均匀）")

    if report.consistency is not None:
        c = report.consistency
        tag = _mark(c >= fz.CONSISTENCY_GO, "边界清晰", "边界模糊")
        if fz.CONSISTENCY_WARN <= c < fz.CONSISTENCY_GO:
            tag = "▼ 尚可"
        print(f"  老师自一致性    {c:>6.1%}    {tag}   （温度 {args.consistency_temperature}）")

    if report.teacher_accuracy is not None:
        a = report.teacher_accuracy
        tag = _mark(a >= fz.TEACHER_ACC_GO, "判得准", "判不准")
        if fz.TEACHER_ACC_WARN <= a < fz.TEACHER_ACC_GO:
            tag = "▼ 一般"
        print(f"  老师准确率      {a:>6.1%}    {tag}   ← 固化的天花板")

    b = report.baseline or 0.0
    tag = _mark(b >= fz.BASELINE_GO, "规则化有希望", "规则化无望")
    if fz.BASELINE_WARN <= b < fz.BASELINE_GO:
        tag = "▼ 勉强"
    print(f"  逻辑回归基线    {b:>6.1%}    {tag}")

    # 强特征覆盖率：只回答「有没有词能单独达到 95% 精度」，
    # 不预测最终直出率（实测会双向失真，见 feasibility.rule_reachability 注释）
    r = getattr(report, "rule_reach", None)
    if r is not None:
        if r >= 0.55:
            rtag = _c("√ 有强词可用", GREEN)
        elif r >= 0.20:
            rtag = _c("▼ 强词不足", YELLOW)
        else:
            rtag = _c("× 几乎无强词", RED)
        print(f"  强特征覆盖率    {r:>6.1%}    {rtag}   （单词达 95% 精度的占比 · 仅参考）")
        if getattr(report, "rule_reach_by_label", None):
            worst = [f"{k}{v:.0%}" for k, v in sorted(report.rule_reach_by_label.items(), key=lambda kv: kv[1])[:3]]
            print(f"  最难覆盖的类别  {' / '.join(worst)}")
    print(f"  {SEP}\n")

    fails = getattr(teacher, "parse_failures", [])
    if fails:
        rate = len(fails) / max(1, report.est_calls)
        print(_c(f"  [!] 标注解析失败 {len(fails)} 次（{rate:.1%}），已重试并兜底", YELLOW))
        print(f"    样例：{fails[0][:60]!r}")
        print(f"  {SEP}\n")

    verdict_text = {
        "go": "可以固化",
        "warn": "可以固化，但目标要下调",
        "stop": "不建议固化",
    }[report.verdict]
    color = {"go": GREEN, "warn": YELLOW, "stop": RED}[report.verdict]
    print(_c(f"  结论：{verdict_text}", color))

    for r in report.reasons:
        print(f"  原因：{r}")

    if report.verdict != "stop":
        target = (
            "准确率保留 95% / 直出率 70%"
            if report.verdict == "go"
            else "准确率保留 90% / 直出率 50%"
        )
        print(f"  建议目标    {target}")
        print(f"  预计成本    约 ￥{report.est_cost:.2f}（{report.est_calls} 次标注）")
        cmd = f"  → zeroinfer fit {args.data} --text-field {args.text_field}"
        if args.label_field:
            cmd += f" --label-field {args.label_field}"
        print(_c(f"\n{cmd}", DIM))

    print()
    return report.exit_code


def _cmd_run(args: argparse.Namespace) -> int:
    """一条命令跑完：读数据 → 训练规则 → 批量判定 → 写结果。

    这是把八个命令包装成的「产品形态」：用户只给数据和一条质量要求，
    拿回处理后的数据 + 一行摘要。中间怎么挖规则、怎么回退是黑盒，
    但每条判定都带 source 和 rules，需要时能查。
    """
    import time

    from . import codegen, confidence, selector
    from .miners import pattern as pat
    from .miners import tree as tree_miner

    started = time.perf_counter()

    # ── 质量要求 → 具体阈值 ────────────────────────────────────
    presets = {
        "accurate": (0.98, 0.30),   # 准确率优先
        "balanced": (0.95, 0.70),   # 默认
        "coverage": (0.90, 0.90),   # 覆盖优先
    }
    req = getattr(args, "requirement", "balanced")
    min_prec, target_cov = presets.get(req, presets["balanced"])
    if args.min_precision > 0:
        min_prec = args.min_precision
    if args.target_coverage > 0:
        target_cov = args.target_coverage

    # ── 读数据：原行与 Sample 严格对齐，输出时才能带上原始字段 ──
    path = Path(args.data)
    if not path.exists():
        print(_c(f"\n  × 找不到数据文件：{path}\n", RED))
        return 1

    raw_rows: list[dict] = []
    samples: list[ds.Sample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = str(obj.get(args.text_field) or "").strip()
        if not text:
            continue
        label = str(obj.get(args.label_field) or "").strip() or None
        raw_rows.append(obj)
        samples.append(ds.Sample(id=str(obj.get("id", len(samples))), text=text, label=label))

    if len(samples) < 100:
        print(_c(f"\n  × 样本太少（{len(samples)} 条），至少要 100 条才能训练。\n", RED))
        return 1

    labels = sorted({s.label for s in samples if s.label})
    if len(labels) < 2:
        print(_c("\n  × 需要至少 2 个类别，且每行都要有标签。\n", RED))
        print("  没有标签的数据请先用 zeroinfer annotate 预标注并人工复核。")
        return 1

    dist = Counter(s.label for s in samples)
    thin = [f"{k}({v})" for k, v in dist.items() if v < 20]
    if thin:
        print(_c(f"  [!] 这些类别样本偏少，规则可能学不出来：{', '.join(thin)}", YELLOW))

    req_desc = {"accurate": "准确率优先", "balanced": "均衡", "coverage": "覆盖优先"}[req]
    print("\n  ZeroInfer · 批量处理\n")
    print(f"  输入    {path} · {len(samples)} 条 · {len(labels)} 类")
    print(f"  要求    {req_desc}（准确率 ≥{min_prec:.0%}，目标覆盖 ≥{target_cov:.0%}）")
    print(f"  {SEP}")

    # ── [1/3] 训练规则 ────────────────────────────────────────
    mine_s, calib_s, test_s = ds.stratified_split(samples, seed=args.seed)
    mine_t = [s.text for s in mine_s]
    mine_g = [s.label for s in mine_s]
    calib_t = [s.text for s in calib_s]
    calib_g = [s.label for s in calib_s]

    cands = tree_miner.mine(mine_t, mine_g, labels)
    cands += pat.mine(mine_t, mine_g, labels, min_precision=0.55, max_terms=3)
    if not cands:
        print(_c("  × 挖不出任何候选规则，这个任务不适合规则化。\n", RED))
        return 4

    rs = selector.select_weighted(
        cands, mine_t, mine_g, calib_t, calib_g, labels, C=getattr(args, "weights_c", 1.0)
    )
    if not rs.rules:
        print(_c("  × 校准集上没有任何规则带信号。\n", RED))
        print("  建议先用 zeroinfer check 确认这个任务值不值得做。")
        return 4

    rows = confidence.scan_margin(rs, calib_t, calib_g)
    rs.delta = confidence.choose_margin(rows, target_cov, min_prec)
    print(f"  [1/3] 训练规则   候选 {len(cands)} → 加权保留 {len(rs.rules)} 条 · δ={rs.delta}")

    # ── [2/3] 批量判定 ────────────────────────────────────────
    teacher = None
    if getattr(args, "fallback", "abstain") == "teacher":
        teacher = build_teacher(args.teacher, args.base_url, args.api_key, args.concurrency)
        if teacher is None:
            print(_c("  × 选择 teacher 回退但没有可用的老师模型。\n", RED))
            return 1

    results: list[tuple[str | None, float, str, tuple[str, ...]]] = []
    pending: list[int] = []
    for i, s in enumerate(samples):
        label, margin, ids = rs.predict(s.text)
        if label is None:
            pending.append(i)
            results.append((None, margin, "abstain", ids))
        else:
            results.append((label, margin, "rules", ids))

    if teacher is not None and pending:
        texts = [samples[i].text for i in pending]
        filled = teacher.label(texts, labels)
        for idx, lb in zip(pending, filled):
            _, margin, _, ids = results[idx]
            results[idx] = (lb, margin, "fallback", ids)

    n_direct = sum(1 for r in results if r[2] == "rules")
    n_fallback = sum(1 for r in results if r[2] == "fallback")
    n_abstain = sum(1 for r in results if r[2] == "abstain")
    cov = n_direct / len(samples)
    tail = f" · 回退模型 {n_fallback}" if n_fallback else ""
    print(
        f"  [2/3] 批量判定   直出 {n_direct}（{cov:.1%}）"
        f" · 待复核 {n_abstain}{tail}"
    )

    # ── [3/3] 写结果 ──────────────────────────────────────────
    out = Path(args.out or (path.parent / f"{path.stem}-result.jsonl"))
    with out.open("w", encoding="utf-8") as f:
        for obj, (label, margin, source, ids) in zip(raw_rows, results):
            row = dict(obj)
            row["prediction"] = label
            row["confidence"] = margin
            row["source"] = source           # rules / fallback / abstain
            row["rules"] = list(ids)         # 命中的规则 id，可追溯
            row["needs_review"] = label is None
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  [3/3] 结果输出   {out} · {len(results)} 行")
    print(f"  {SEP}")

    # ── 验收：只在 hold-out 上算，训练过的样本不算 ──────────────
    test_texts = {s.text for s in test_s}
    hit = [i for i, s in enumerate(samples) if s.text in test_texts]
    if hit:
        direct_right = sum(
            1 for i in hit if results[i][2] == "rules" and results[i][0] == samples[i].label
        )
        total_right = sum(1 for i in hit if results[i][0] == samples[i].label)
        n_direct_test = sum(1 for i in hit if results[i][2] == "rules")
        if n_direct_test:
            print(f"  直出准确率   {direct_right / n_direct_test:>6.1%}   （{len(hit)} 条 hold-out 上）")
        print(f"  覆盖率       {cov:>6.1%}   （回退 {n_abstain + n_fallback} 条）")
        if n_fallback:
            # 只有真让模型兜底时，「全量准确率」才有意义
            print(f"  全量准确率   {total_right / len(hit):>6.1%}   （直出 + 模型兜底）")
        elif n_abstain:
            print(f"  {_c('回退部分未判定，故不报全量准确率——加了 --fallback teacher 才有。', DIM)}")

    print(f"  耗时         {time.perf_counter() - started:.1f}s")
    print()
    if n_abstain:
        print(f"  {_c(f'待复核的 {n_abstain} 条已标记 needs_review=true，可以用 --fallback teacher 让模型兜底。', DIM)}")
    print(f"  {_c('每条判定都带 source 和 rules，需要追依据时看这两个字段。', DIM)}")
    print()
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    """数据体检：训练之前先看这份数据能不能用。"""
    try:
        samples = ds.load_jsonl(args.data, args.text_field, args.label_field)
    except (FileNotFoundError, ValueError) as e:
        print(_c(f"\n  × {e}\n", RED))
        return 1

    test_samples = None
    if args.test:
        try:
            test_samples = ds.load_jsonl(args.test, args.text_field, args.label_field)
        except (FileNotFoundError, ValueError) as e:
            print(_c(f"\n  × 测试集读取失败：{e}\n", RED))
            return 1

    if args.rules and not Path(args.rules).exists():
        print(_c(f"\n  × 找不到规则文件：{args.rules}\n", RED))
        return 1

    report = au.run(
        samples,
        path=args.data,
        rules_path=args.rules,
        test=test_samples,
        min_conf=args.min_conf,
        top=args.top,
    )

    if args.json:
        payload = {
            "path": report.path,
            "n_samples": report.n_samples,
            "n_labels": report.n_labels,
            "distribution": report.distribution,
            "length": report.length,
            "duplicates": report.duplicates,
            "dirty": report.dirty,
            "noise": report.noise,
            "leak": report.leak,
            "verdict": report.verdict,
            "findings": [f.__dict__ for f in report.findings],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return report.exit_code

    # ── 终端输出 ──
    print("\n  ZeroInfer · 数据体检\n")
    dist_str = " / ".join(f"{k} {v}" for k, v in list(report.distribution.items())[:6])
    print(f"  数据  {report.path}")
    print(f"  规模  {report.n_samples} 条 · {report.n_labels} 类（{dist_str}）")
    lg = report.length
    print(f"  长度  P50 {lg['p50']:.0f} · P95 {lg['p95']:.0f} · 最长 {lg['max']:.0f}")
    if report.noise:
        print(f"  噪声  用 {args.rules} 反查（置信 ≥{report.noise['min_conf']}）")
    if report.leak:
        print(f"  泄漏  对照测试集 {report.leak['n_test']} 条")
    print(f"\n  {SEP}")

    icon = {"pass": ("√", GREEN), "warn": ("▼", YELLOW), "fail": ("×", RED)}
    for f in report.findings:
        mark, color = icon[f.level]
        print(f"  {_c(mark, color)} {f.title}")
        if f.detail:
            print(f"    {_c(f.detail, DIM)}")
        for item in f.items:
            print(f"      · {item}")

    print(f"\n  {SEP}")

    # 噪声样本单列，这是最有用的东西
    if report.noise and report.noise["samples"]:
        print("\n  疑似错标（规则高置信判定与标签不符，建议人工复核）：\n")
        for s in report.noise["samples"][: args.top]:
            tag = "  [语境盲区]" if s.get("context_risk") else ""
            print(f"    #{s['index']}  标签={s['label']}  规则判={s['pred']}（{s['conf']}）{','.join(s['rules'])}{tag}")
            print(f"      {s['text']}")
        nz = report.noise
        print(
            f"    共 {nz['likely']} 条疑似真错标 · {nz['context_blind']} 条语境盲区"
            f"（关键词只在转发内容里，不是数据问题）"
        )
        print()

    n_fail = sum(1 for f in report.findings if f.level == "fail")
    n_warn = sum(1 for f in report.findings if f.level == "warn")
    if n_fail:
        print(_c(f"\n  结论：不建议直接训练（{n_fail} 项严重问题）\n", RED))
    elif n_warn:
        print(_c(f"\n  结论：可以训练，但有 {n_warn} 项建议处理\n", YELLOW))
    else:
        print(_c("\n  结论：数据干净，可以训练\n", GREEN))

    if not args.rules:
        print(f"  {_c('提示：传 --rules 可以用规则集反查标签噪声', DIM)}")
    if not args.test:
        print(f"  {_c('提示：传 --test 可以检查训练/测试集是否泄漏', DIM)}")
    print()
    return report.exit_code


def _cmd_fit(args: argparse.Namespace) -> int:
    """核心命令：从样本 + 老师标签生成 rules.py。"""
    from . import codegen, confidence, selector, verify
    from .miners import pattern, tree

    try:
        samples = ds.load_jsonl(args.data, args.text_field, args.label_field)
    except (FileNotFoundError, ValueError) as e:
        print(_c(f"\n  × {e}\n", RED))
        return 2

    pending = [s.id for s in samples if s.review_status and s.review_status != "approved"]
    if pending:
        print(_c(f"\n  × 有 {len(pending)} 条标签尚未人工确认；不能直接训练老师的预标注结果。\n", RED))
        print("  请逐条检查 label，确认后将 review_status 改为 approved；不确定的样本可删除或留待后续复核。")
        return 2

    if len(samples) < args.min_samples:
        print(_c(f"\n  × 样本量不足：{len(samples)} 条 < 最小要求 {args.min_samples} 条\n", RED))
        return 2

    labels = sorted({s.label for s in samples if s.label})
    if len(labels) < 2:
        print(_c(f"\n  × 标签种类不足：只发现 {labels}\n", RED))
        return 2

    print("\n  ZeroInfer · 规则提取\n")

    # [1/5] 切分。小数据时把校准集加厚——precision 估计需要足够样本，
    # 68 条上算出的 95% 准确率根本不可信。
    ratios = (0.5, 0.3, 0.2) if len(samples) < 1000 else (0.6, 0.2, 0.2)
    sparse_labels = [(lb, n) for lb, n in ds.distribution(samples).items() if n < 20]
    if sparse_labels:
        print(_c("  ▼ 少数类样本偏少：" + " / ".join(f"{lb} {n} 条" for lb, n in sparse_labels)
                 + "；该类校准结果不稳定，建议补样本", YELLOW))
    try:
        mine_s, calib_s, test_s = ds.stratified_split(samples, ratios=ratios)
    except ValueError as e:
        print(_c(f"\n  × {e}\n", RED))
        return 2
    print(
        f"  [1/5] 样本切分      {len(mine_s)} 挖掘 / {len(calib_s)} 校准 / {len(test_s)} 测试"
        f"（分层，{ratios[1]:.0%} 校准）"
    )

    mine_t, mine_g = [s.text for s in mine_s], [s.label for s in mine_s]
    calib_t, calib_g = [s.text for s in calib_s], [s.label for s in calib_s]
    test_t, test_g = [s.text for s in test_s], [s.label for s in test_s]

    if args.save_split:
        outdir = Path(args.save_split)
        outdir.mkdir(parents=True, exist_ok=True)
        ds.save_jsonl(outdir / "mine.jsonl", mine_s)
        ds.save_jsonl(outdir / "calib.jsonl", calib_s)
        ds.save_jsonl(outdir / "test.jsonl", test_s)
        print(f"        切分已保存 → {outdir}/（eval 请用其中的 test.jsonl）")

    # [2/5] 候选规则
    import time

    t0 = time.time()
    cand_tree = tree.mine(mine_t, mine_g, labels)
    cand_pat = pattern.mine(mine_t, mine_g, labels)
    n_pat_raw = len(cand_pat)
    cand_pat = pattern.refine(cand_pat, mine_t, mine_g, labels, target=args.min_precision)
    candidates = cand_tree + cand_pat
    parts = [f"决策树 {len(cand_tree)}", f"频繁模式 {n_pat_raw} + 精化 {len(cand_pat) - n_pat_raw}"]

    # 路径 C：让老师解释边界样本。
    # 边界必须按「初步选中的规则」算，不是按候选池——候选池有几百条规则，
    # 几乎覆盖全部样本，拿它算边界会得到 0 个样本（踩过这个坑）。
    teacher = None
    if args.teacher and not args.no_llm_rules:
        from .miners import llm

        try:
            teacher = build_teacher(args.teacher, args.base_url, args.api_key, args.concurrency)
            rs_pre = selector.select(
                candidates,
                mine_t,
                mine_g,
                calib_t,
                calib_g,
                labels,
                min_confidence=args.min_confidence,
                target_coverage=args.target_coverage,
                max_rules=args.max_rules,
            )
            cand_llm = llm.mine(mine_t, mine_g, labels, teacher, rs_pre.rules)
            candidates = candidates + cand_llm
            parts.append(f"老师自解释 {len(cand_llm)}")
        except RuntimeError as e:
            print(_c(f"  ▼ 路径 C 跳过：{e}", YELLOW))

    print(f"  [2/5] 候选规则      {' · '.join(parts)}  →  {len(candidates)} 条（{time.time() - t0:.1f}s）")

    if not candidates:
        print(_c("\n  × 没有任何候选规则通过初筛。\n", RED))
        print("  建议：任务可能不适合规则化，先跑 check 确认。")
        return 4

    # [3/5] 规则选择
    # 规则数上限：0 = 不限制。
    # 截断会破坏 bias 一致性——实测电商情感从 440 条截到 60 条，直出率 74% → 7.8%。
    # 可审计性靠 explain(top=N) 保证，不靠砍规则。
    if args.max_rules > 0:
        max_rules = args.max_rules
    else:
        max_rules = 0 if not getattr(args, "no_weights", False) else 60

    if getattr(args, "no_weights", False):
        rs = selector.select(
            candidates,
            mine_t,
            mine_g,
            calib_t,
            calib_g,
            labels,
            min_confidence=args.min_confidence,
            target_coverage=args.target_coverage,
            max_rules=args.max_rules,
        )
        print(
            f"  [3/5] 规则选择      重算后合格 {rs.meta['n_after_rescore']} 条 → "
            f"贪心覆盖保留 {len(rs.rules)} 条（硬投票）"
        )
    else:
        rs = selector.select_weighted(
            candidates,
            mine_t,
            mine_g,
            calib_t,
            calib_g,
            labels,
            max_rules=max_rules,
            C=getattr(args, "weights_c", 1.0),
        )
        if rs.rules:
            print(
                f"  [3/5] 规则选择      重算后合格 {rs.meta['n_after_rescore']} 条 → "
                f"L1 非零权重 {rs.meta['n_after_l1']} 条 → 保留 {len(rs.rules)} 条（加权）"
            )
        else:
            print("  [3/5] 规则选择      L1 没有留下任何规则")

    if not rs.rules:
        print(_c("\n  × 没有规则可用。\n", RED))
        if getattr(args, "no_weights", False):
            from .rule import min_support_for

            need = min_support_for(args.min_confidence)
            print(f"  门槛 {args.min_confidence} 意味着每条规则至少要覆盖 {need} 条校准样本且全对。")
            print(f"  当前校准集只有 {len(calib_t)} 条。")
            print("\n  三个可选方向：")
            print(f"    1. 降门槛：--min-confidence {max(0.5, args.min_confidence - 0.25):.2f}")
            print("    2. 改用默认的加权模式（去掉 --no-weights）")
            print("    3. 换任务：这个任务可能不适合规则化，先跑 check 确认")
        else:
            print("  校准集里没有任何词级规则带信号。先跑 check 确认这个任务值不值得做。")
        return 4

    # [4/5] 阈值校准
    if rs.weighted:
        rows = confidence.scan_margin(rs, calib_t, calib_g)
        if args.delta == "auto":
            rs.delta = confidence.choose_margin(
                rows, args.target_coverage, args.min_precision
            )
        else:
            rs.delta = float(args.delta)
        print(f"  [4/5] margin 校准   δ = {rs.delta}")
        rs.meta["curve"] = rows
    else:
        rows = confidence.scan(rs, calib_t, calib_g)
        if args.delta == "auto":
            rs.delta = confidence.choose(rows, args.target_coverage, args.min_precision)
        else:
            rs.delta = float(args.delta)
        print(f"  [4/5] 置信度校准    δ = {rs.delta}")

    # [5/5] 生成代码
    ev = verify.evaluate(rs, test_t, test_g)
    code = codegen.generate(
        rs,
        {
            "task": args.task,
            "teacher": args.label_field or "数据自带标签",
            "retained": ev.precision,
            "coverage": ev.coverage,
            # Keep the held-out test examples out of the generated artifact.
            "samples": [],
        },
    )
    out = Path(args.out)
    out.write_text(code, encoding="utf-8")
    print(f"  [5/5] 代码生成      {out} · {len(code.splitlines())} 行")

    print(f"\n  {SEP}")
    print(f"  直出率        {ev.coverage:>6.1%}    命中 {ev.n_direct}/{ev.n} 条")
    print(f"  直出准确率    {ev.precision:>6.1%}")
    print(f"  规则数        {len(rs.rules)}")
    mode_desc = "加权规则（L1）" if rs.weighted else "硬投票（贪心）"
    print(f"  组合方式      {mode_desc}")
    print(f"  {SEP}\n")

    # 决策曲线：让用户自己挑工作点，而不是我们替他定「70% 达标」
    curve = rs.meta.get("curve") or []
    if rs.weighted and curve:
        print("  覆盖率-准确率权衡（校准集上扫 margin 阈值）：\n")
        print(f"    {'margin≥':>8} {'覆盖率':>8} {'直出准确率':>10} {'命中':>7}")
        print(f"    {'-' * 38}")
        marks = [r for r in curve if r["coverage"] > 0]
        step = max(1, len(marks) // 6)
        for r in marks[::step]:
            star = "  ← 当前" if abs(r["tau"] - rs.delta) < 1e-9 else ""
            print(
                f"    {r['tau']:>8.2f} {r['coverage']:>7.1%} "
                f"{r['precision']:>9.1%} {r['n']:>7}{star}"
            )
        print()

    coverage_ok = ev.coverage >= args.target_coverage
    precision_ok = ev.precision >= args.min_precision
    target_ok = coverage_ok and precision_ok
    if not coverage_ok:
        print(_c(f"  ▼ 直出率 {ev.coverage:.1%} 未达 {args.target_coverage:.0%} 目标", YELLOW))
    if not precision_ok:
        print(_c(f"  ▼ 直出准确率 {ev.precision:.1%} 未达 {args.min_precision:.0%} 门槛", YELLOW))
    if not target_ok:
        print("  建议：放宽 --min-precision，或补充样本让规则覆盖更多表达。")

    print(f"  √ 已写出 {out}（零第三方依赖 · 可读可改可 diff）")
    print(_c(f"\n  → python {out}   # 直接运行看效果", DIM))
    print(_c(f"  → zeroinfer eval {out} --test <测试集>", DIM))
    print()
    return 0 if target_ok else 4


def _cmd_annotate(args: argparse.Namespace) -> int:
    """Create a human-reviewable labeling draft from unlabeled JSONL."""
    try:
        samples = ds.load_jsonl(args.data, args.text_field)
        labels = list(dict.fromkeys(lb.strip() for lb in args.labels.split(",") if lb.strip()))
        if len(labels) < 2:
            raise ValueError("--labels 至少要提供两个逗号分隔的类别")
        if any(s.label is not None for s in samples):
            raise ValueError("输入文件已含 label；annotate 仅接受未标注数据，避免覆盖现有标签")
        if Path(args.data).resolve() == Path(args.out).resolve():
            raise ValueError("--out 不能覆盖输入文件")
        teacher = build_teacher(args.teacher, args.base_url, args.api_key, args.concurrency)
        predictions = teacher.label([s.text for s in samples], labels)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="\n") as f:
            for sample, label in zip(samples, predictions):
                f.write(json.dumps({
                    "id": sample.id,
                    "text": sample.text,
                    "label": label,
                    "teacher_label": label,
                    "label_source": teacher.name,
                    "review_status": "pending",
                }, ensure_ascii=False) + "\n")
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(_c(f"\n  × {e}\n", RED))
        return 2
    except Exception as e:
        print(_c(f"\n  × 老师标注失败：{e}\n", RED))
        return 1

    failures = len(getattr(teacher, "parse_failures", []))
    print(f"\n  已生成 {len(samples)} 条预标注草稿 → {out}")
    print(f"  老师 {teacher.name} · 类别 {', '.join(labels)} · 待人工复核 {len(samples)} 条")
    if failures:
        print(_c(f"  ▼ 老师输出格式异常 {failures} 次；请重点检查这些样本及兜底类别。", YELLOW))
    print("  确认每条 label 后，将 review_status 改为 approved，再运行 fit。")
    print()
    return 0


def _load_rules_module(path: str):
    """动态加载生成的 rules.py。产物是零依赖纯代码，直接 import 即可。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location("generated_rules", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"无法加载规则文件：{path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cmd_eval(args: argparse.Namespace) -> int:
    """在独立测试集上评估生成的 rules.py。"""
    try:
        mod = _load_rules_module(args.rules)
        samples = ds.load_jsonl(args.test, args.text_field, args.label_field)
    except (FileNotFoundError, ValueError, SyntaxError) as e:
        print(_c(f"\n  × {e}\n", RED))
        return 2

    if not hasattr(mod, "predict") or not hasattr(mod, "RULES"):
        print(_c(f"\n  × {args.rules} 不像 zeroinfer 生成的规则文件（缺 predict / RULES）\n", RED))
        return 2

    labels = sorted({s.label for s in samples if s.label})
    texts = [s.text for s in samples]
    golds = [s.label for s in samples]

    n = len(texts)
    direct = 0
    correct = 0
    direct_mask: list[bool] = []
    confusion: dict[str, dict[str, int]] = {}
    per_label: dict[str, list[int]] = {}
    latencies = []

    import time

    for text, gold in zip(texts, golds):
        t0 = time.perf_counter()
        label, conf, _ids = mod.predict(text)
        latencies.append((time.perf_counter() - t0) * 1000)
        pred = label if label is not None else "→回退"
        direct_mask.append(label is not None)
        confusion.setdefault(gold, {})
        confusion[gold][pred] = confusion[gold].get(pred, 0) + 1
        if label is not None:
            direct += 1
            hit = label == gold
            correct += int(hit)
            stat = per_label.setdefault(gold, [0, 0])
            stat[1] += 1
            stat[0] += int(hit)

    coverage = direct / n if n else 0.0
    precision = correct / direct if direct else 0.0
    latencies.sort()
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    p99 = latencies[int(len(latencies) * 0.99)] if latencies else 0.0

    print("\n  ZeroInfer · 评估\n")
    print(f"  规则文件  {args.rules} · {len(mod.RULES)} 条规则 · δ = {mod.DELTA}")
    print(f"  测试集    {n} 条 · {len(labels)} 类")

    if args.teacher:
        try:
            t = build_teacher(args.teacher, args.base_url, args.api_key, args.concurrency)
            tpreds = t.label(texts, labels)
            t_acc = sum(p == g for p, g in zip(tpreds, golds)) / n if n else 0.0
            print(f"  老师模型  {t.name} · 准确率 {t_acc:.1%}")
            direct_pairs = [(p, g) for p, g, is_direct in zip(tpreds, golds, direct_mask) if is_direct]
            teacher_direct_acc = (
                sum(p == g for p, g in direct_pairs) / len(direct_pairs) if direct_pairs else 0.0
            )
            retained = precision / teacher_direct_acc if teacher_direct_acc else 0.0
            print(f"\n  {SEP}")
            print(
                f"  覆盖子集准确率保留 {retained:>6.1%}    "
                f"规则 {precision:.1%} / 老师同子集 {teacher_direct_acc:.1%}"
            )
            fallback_pairs = [(p, g) for p, g, is_direct in zip(tpreds, golds, direct_mask) if not is_direct]
            if fallback_pairs:
                fallback_acc = sum(p == g for p, g in fallback_pairs) / len(fallback_pairs)
                overall = (correct + sum(p == g for p, g in fallback_pairs)) / n if n else 0.0
                print(f"  回退子集老师准确率 {fallback_acc:.1%} · 规则+老师整体准确率 {overall:.1%}")
        except RuntimeError as e:
            print(_c(f"  ▼ 老师评估跳过：{e}", YELLOW))
            print(f"\n  {SEP}")
    else:
        print(f"\n  {SEP}")

    print(f"  直出率          {coverage:>6.1%}    命中 {direct}/{n}")
    print(f"  直出准确率      {precision:>6.1%}")
    print(f"  延迟 P50 / P99  {p50:.3f} ms / {p99:.3f} ms")
    print(f"  {SEP}\n")

    # 逐标签
    print("  逐标签（直出部分）")
    for lb in labels:
        stat = per_label.get(lb)
        if not stat or stat[1] == 0:
            print(f"    {lb:<8} 无规则命中（全部回退）")
            continue
        print(f"    {lb:<8} {stat[0] / stat[1]:>6.1%}    {stat[1]} 条")

    # 混淆矩阵
    if args.confusion:
        print("\n  混淆矩阵（行 = 真实，列 = 预测）")
        cols = labels + ["→回退"]
        print("    " + " " * 10 + "".join(f"{c:>8}" for c in cols))
        for gold in labels:
            row = confusion.get(gold, {})
            print(f"    {gold:<10}" + "".join(f"{row.get(c, 0):>8}" for c in cols))

    ok = coverage >= args.target_coverage and precision >= args.min_precision
    if coverage < args.target_coverage:
        print(_c(f"\n  ▼ 直出率未达 {args.target_coverage:.0%} 目标", YELLOW))
    if precision < args.min_precision:
        print(_c(f"\n  ▼ 直出准确率未达 {args.min_precision:.0%} 门槛", YELLOW))
    print(f"\n  → zeroinfer inspect {args.rules} --worst 5")
    print()
    return 0 if ok else 4


def _inspect_weighted(args: argparse.Namespace, mod, rules: list) -> int:
    """加权产物的审查：RULES 是 (id, 权重, 标签, 必含, 禁含, 来源) 六元组。

    硬投票产物是七元组（含 precision/support），改加权后 inspect 忘了同步，
    曾直接 ValueError。这里按产物形状分流。
    """
    if args.rule:
        target = next((r for r in rules if r[0] == args.rule), None)
        if target is None:
            print(_c(f"\n  × 找不到规则 {args.rule}\n", RED))
            print("  可用规则：" + ", ".join(r[0] for r in rules[:12]) + " ...")
            return 2
        rid, w, label, all_of, none_of, source = target
        print(f"\n  {rid} → {label}    权重 {w:+.3f}    来源 {source}\n")
        if all_of:
            print(f"    if  全部包含 {list(all_of)}")
        if none_of:
            print(f"    and 任一不包含 {list(none_of)}")
        print(f"    then {label} 加 {w:+.3f} 分")
        if args.test:
            samples = ds.load_jsonl(args.test, args.text_field, args.label_field)
            hit, miss = [], []
            for s in samples:
                if all(k in s.text for k in all_of) and not any(k in s.text for k in none_of):
                    (hit if s.label == label else miss).append(s)
            print(f"\n  命中 {len(hit)} 条正确 · {len(miss)} 条错误")
            for s in miss[:5]:
                print(f"    × {s.text[:44]}    真实 = {s.label}")
        print()
        return 0

    order = sorted(rules, key=lambda r: -abs(r[1]))
    if args.worst:
        order = order[-args.worst:]
        print(f"\n  权重最小的 {args.worst} 条规则\n")
    else:
        print(f"\n  {args.rules} · {len(rules)} 条规则 · δ = {mod.DELTA} · 加权模式（按 |权重| 排序）\n")
    print(f"  {'ID':<8}{'权重':>9}  {'标签':<8}条件")
    print("  " + "─" * 62)
    for rid, w, label, all_of, none_of, source in order:
        cond = "+".join(all_of) or "(空)"
        if none_of:
            cond += "  -" + " -".join(none_of)
        print(f"  {rid:<8}{w:>+9.3f}  {label:<8}{cond}")
    if order:
        print(f"\n  → zeroinfer inspect {args.rules} --rule {order[0][0]}")
    print()
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    """逐条审查规则。这是「这是代码不是模型」的证据。"""
    try:
        mod = _load_rules_module(args.rules)
    except (FileNotFoundError, SyntaxError) as e:
        print(_c(f"\n  × {e}\n", RED))
        return 2

    rules = list(mod.RULES)
    confs = list(getattr(mod, "CONF", []))

    # 加权产物 RULES 是六元组；硬投票是七元组。按形状分流。
    if rules and len(rules[0]) == 6:
        return _inspect_weighted(args, mod, rules)

    if args.rule:
        target = next((r for r in rules if r[0] == args.rule), None)
        if target is None:
            print(_c(f"\n  × 找不到规则 {args.rule}\n", RED))
            print("  可用规则：" + ", ".join(r[0] for r in rules))
            return 2

        rid, label, prec, sup, all_of, none_of, source = target
        conf = confs[rules.index(target)] if confs else prec
        print(f"\n  {rid} → {label}    来源 {source}\n")
        print(f"  准确率 {prec:.3f}    覆盖 {sup} 条    置信下界 {conf:.3f}\n")
        if all_of:
            print(f"    if  全部包含 {list(all_of)}")
        if none_of:
            print(f"    and 任一不包含 {list(none_of)}")
        print(f"    then {label}")

        if args.test:
            samples = ds.load_jsonl(args.test, args.text_field, args.label_field)
            hit, miss = [], []
            for s in samples:
                if all(t in s.text for t in all_of) and not any(t in s.text for t in none_of):
                    (hit if s.label == label else miss).append(s)
            print(f"\n  命中 {len(hit)} 条正确 · {len(miss)} 条错误")
            for s in miss[:5]:
                print(f"    × {s.text[:44]}    真实 = {s.label}")
        print()
        return 0

    # 列表模式
    rows = list(zip(rules, confs)) if confs else [(r, r[2]) for r in rules]
    if args.worst:
        rows = sorted(rows, key=lambda x: x[1])[: args.worst]
        print(f"\n  置信度最低的 {args.worst} 条规则\n")
    else:
        print(f"\n  {args.rules} · {len(rules)} 条规则 · δ = {mod.DELTA}\n")

    print(f"  {'ID':<6}{'标签':<8}{'准确率':>8}{'覆盖':>7}{'置信下界':>10}  条件")
    print("  " + "─" * 62)
    for (rid, label, prec, sup, all_of, none_of, source), conf in rows:
        cond = "+".join(all_of) or "(空)"
        if none_of:
            # 多个否定词要分开显示，连在一起会被误读成一个词
            cond += "  -" + " -".join(none_of)
        print(f"  {rid:<6}{label:<8}{prec:>8.3f}{sup:>7}{conf:>10.3f}  {cond}")

    print(f"\n  → zeroinfer inspect {args.rules} --rule {rules[0][0]}")
    print()
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    """单条文本试跑，演示用。"""
    try:
        mod = _load_rules_module(args.rules)
    except (FileNotFoundError, SyntaxError) as e:
        print(_c(f"\n  x {e}\n", RED))
        return 2

    import time

    t0 = time.perf_counter()
    label, conf, ids = mod.predict(args.text)
    elapsed = (time.perf_counter() - t0) * 1000

    print(f"\n  输入  {args.text}")
    if label is None:
        print(_c(f"  结果  → 回退老师（置信度 {conf} < δ {mod.DELTA}）", YELLOW))
        print("  原因  " + ("无规则命中" if not ids else f"命中 {', '.join(ids)} 但票差不足"))
    else:
        print(_c(f"  结果  {label}    置信度 {conf}    命中 {', '.join(ids)}", GREEN))
    print(f"  耗时  {elapsed:.3f} ms")

    if args.explain and hasattr(mod, "explain"):
        print("\n  命中规则明细")
        for r in mod.explain(args.text):
            print(
                f"    {r['id']}  {r['label']:<6}  准确率 {r['precision']:.3f}"
                f"  覆盖 {r['support']:>3}  置信下界 {r['confidence']:.3f}  [{r['source']}]"
            )
    print()
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    """把 rules.py 打包成可分发的规则包。"""
    import json
    import zipfile
    from datetime import date

    try:
        mod = _load_rules_module(args.rules)
    except (FileNotFoundError, SyntaxError) as e:
        print(_c(f"\n  x {e}\n", RED))
        return 2

    src = Path(args.rules)
    code_text = src.read_text(encoding="utf-8")
    meta = {
        "name": args.name,
        "task": args.task,
        "created": date.today().isoformat(),
        "license": args.license,
        "labels": list(mod.LABELS),
        "delta": mod.DELTA,
        "n_rules": len(mod.RULES),
        "rules": [
            (
                {"id": r[0], "weight": r[1], "label": r[2], "all_of": list(r[3]),
                 "none_of": list(r[4]), "source": r[5]}
                if len(r) == 6 else
                {"id": r[0], "label": r[1], "precision": r[2], "support": r[3],
                 "all_of": list(r[4]), "none_of": list(r[5]), "source": r[6]}
            )
            for r in mod.RULES
        ],
        "dependencies": [],
        "generated_by": "zeroinfer",
    }

    readme = f"""# {args.name}

由 ZeroInfer 生成的规则包。

- 任务：{args.task}
- 规则数：{len(mod.RULES)}
- 置信度阈值 δ：{mod.DELTA}
- 许可证：{args.license}

## 用法

```python
from rules import predict

label, conf, ids = predict("你的文本")
if label is None:
    label = call_your_model("你的文本")   # 置信度不足，回退大模型
```

零第三方依赖，只用 Python 标准库。
"""

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("rules.py", code_text)
        z.writestr("meta.json", json.dumps(meta, ensure_ascii=False, indent=2))
        z.writestr("README.md", readme)

    print(f"\n  √ 已打包 {out}")
    print(f"    rules.py    {len(code_text.splitlines())} 行 · 零依赖")
    print(f"    meta.json   {len(mod.RULES)} 条规则元数据")
    print(f"    README.md   用法说明")
    print(f"    许可证      {args.license}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zeroinfer",
        description="把窄任务上的大模型判断，编译成零边际成本的确定性代码",
    )
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="可行性检测：这个任务能不能固化成规则代码")
    c.add_argument("data", help="JSONL 数据文件")
    c.add_argument("--text-field", default="text", help="文本字段名")
    c.add_argument("--label-field", default=None, help="标签字段名；没有则由老师现场标注")
    c.add_argument("--teacher", default=None, help="模型名；mock 或 mock:0.1 走离线模拟")
    c.add_argument("--base-url", default=None)
    c.add_argument("--api-key", default=None)
    c.add_argument("--concurrency", type=int, default=4, help="并发标注数；本地 Ollama 建议 4")
    c.add_argument("--consistency-runs", type=int, default=3)
    c.add_argument(
        "--consistency-temperature",
        type=float,
        default=fz.CONSISTENCY_TEMPERATURE,
        help="一致性检测用的温度；0 会让这个指标失去意义",
    )
    c.add_argument(
        "--no-probs",
        action="store_true",
        help="禁用概率熵模式，退回 3 轮重标（端点不支持 logprobs 时用）",
    )
    c.add_argument("--sample", type=int, default=200, help="抽多少条做一致性检测")
    c.add_argument("--min-samples", type=int, default=ds.MIN_SAMPLES)
    c.add_argument("--json", action="store_true", help="机器可读输出")
    c.set_defaults(func=_cmd_check)

    r = sub.add_parser("run", help="一条命令跑完：训练规则 + 批量判定 + 写结果")
    r.add_argument("data", help="带标签的 JSONL 数据文件")
    r.add_argument("--text-field", default="text", help="文本字段名")
    r.add_argument("--label-field", default="label", help="标签字段名（run 必须有标签）")
    r.add_argument("--out", default=None, help="结果文件；默认 <数据名>-result.jsonl")
    r.add_argument(
        "--requirement",
        choices=["accurate", "balanced", "coverage"],
        default="balanced",
        help="质量要求：accurate 准确率优先 / balanced 均衡 / coverage 覆盖优先",
    )
    r.add_argument("--min-precision", type=float, default=0, help="覆盖 requirement：直出准确率下限")
    r.add_argument("--target-coverage", type=float, default=0, help="覆盖 requirement：目标覆盖率")
    r.add_argument(
        "--fallback",
        choices=["abstain", "teacher"],
        default="abstain",
        help="规则判不了时怎么办：abstain 标待复核（默认）/ teacher 调模型兜底",
    )
    r.add_argument("--teacher", default=None, help="回退用的模型名")
    r.add_argument("--base-url", default=None)
    r.add_argument("--api-key", default=None)
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--weights-c", type=float, default=1.0, help="L1 正则强度倒数")
    r.add_argument("--seed", type=int, default=42, help="切分随机种子")
    r.set_defaults(func=_cmd_run)

    u = sub.add_parser("audit", help="数据体检：训练前查重复、脏数据、标签噪声、测试集泄漏")
    u.add_argument("data", help="要体检的 JSONL 数据文件")
    u.add_argument("--text-field", default="text", help="文本字段名")
    u.add_argument("--label-field", default="label", help="标签字段名")
    u.add_argument("--rules", default=None, help="生成的 rules.py；传了才能反查标签噪声")
    u.add_argument("--test", default=None, help="测试集 JSONL；传了才检查训练/测试泄漏")
    u.add_argument("--min-conf", type=float, default=0.90, help="噪声反查用的规则置信度下限")
    u.add_argument("--top", type=int, default=10, help="最多列出多少条疑似错标")
    u.add_argument("--json", action="store_true", help="输出 JSON")
    u.set_defaults(func=_cmd_audit)

    a = sub.add_parser("annotate", help="用老师生成待人工复核的标签草稿")
    a.add_argument("data", help="未标注 JSONL 文件")
    a.add_argument("--text-field", default="text")
    a.add_argument("--labels", required=True, help="类别名，逗号分隔")
    a.add_argument("--teacher", required=True, help="老师模型名；mock 仅用于流程演示")
    a.add_argument("--base-url", default=None)
    a.add_argument("--api-key", default=None)
    a.add_argument("--concurrency", type=int, default=4)
    a.add_argument("--out", default="annotated-review.jsonl")
    a.set_defaults(func=_cmd_annotate)

    f = sub.add_parser("fit", help="规则提取：生成零依赖的 rules.py")
    f.add_argument("data", help="JSONL 数据文件")
    f.add_argument("--text-field", default="text")
    f.add_argument("--label-field", required=True, help="带人工/老师标签的数据字段")
    f.add_argument("--out", default="rules.py")
    f.add_argument("--task", default="未命名任务", help="写进产物 docstring 的任务名")
    f.add_argument("--target-coverage", type=float, default=0.70, help="直出率目标")
    f.add_argument(
        "--min-confidence",
        type=float,
        default=0.85,
        help=(
            "规则置信度的 Wilson 下界门槛。0.85 = 有 95%% 把握认为该规则准确率≥85%%；"
            "降到 0.60 会让 70%% 准确率的垃圾规则混进规则集"
        ),
    )
    f.add_argument(
        "--max-rules",
        type=int,
        default=0,
        help="规则数上限；0 = 不限制（推荐，截断会让 bias 失配、覆盖率崩塌）",
    )
    f.add_argument(
        "--no-weights",
        action="store_true",
        help="退回硬投票（贪心覆盖 + Wilson 门槛），用于和新模式对照",
    )
    f.add_argument(
        "--weights-c",
        type=float,
        default=1.0,
        help="L1 正则强度的倒数：越小规则越少越保守（加权模式）",
    )
    f.add_argument("--delta", default="auto", help="置信度阈值；auto = 校准集扫描")
    f.add_argument("--min-precision", type=float, default=0.95, help="δ 扫描时的直出准确率下限")
    f.add_argument("--teacher", default=None, help="路径 C 用的老师模型；不传则跳过路径 C")
    f.add_argument("--base-url", default=None)
    f.add_argument("--api-key", default=None)
    f.add_argument("--concurrency", type=int, default=4)
    f.add_argument("--no-llm-rules", action="store_true", help="关闭路径 C")
    f.add_argument("--save-split", default=None, help="把挖掘/校准/测试三份切分存到目录")
    f.add_argument("--min-samples", type=int, default=ds.MIN_SAMPLES)
    f.set_defaults(func=_cmd_fit)

    e = sub.add_parser("eval", help="在独立测试集上评估生成的 rules.py")
    e.add_argument("rules", help="生成的 rules.py")
    e.add_argument("--test", required=True, help="测试集 JSONL")
    e.add_argument("--text-field", default="text")
    e.add_argument("--label-field", default="label")
    e.add_argument("--teacher", default=None, help="同时评估老师模型以算准确率保留")
    e.add_argument("--base-url", default=None)
    e.add_argument("--api-key", default=None)
    e.add_argument("--concurrency", type=int, default=4)
    e.add_argument("--target-coverage", type=float, default=0.70)
    e.add_argument("--min-precision", type=float, default=0.95)
    e.add_argument("--confusion", action="store_true", help="打印混淆矩阵")
    e.set_defaults(func=_cmd_eval)

    i = sub.add_parser("inspect", help="逐条审查规则")
    i.add_argument("rules", help="生成的 rules.py")
    i.add_argument("--rule", default=None, help="查看单条规则详情，如 R01")
    i.add_argument("--worst", type=int, default=0, help="列出置信度最低的 N 条")
    i.add_argument("--test", default=None, help="配合 --rule 查看覆盖样本")
    i.add_argument("--text-field", default="text")
    i.add_argument("--label-field", default="label")
    i.set_defaults(func=_cmd_inspect)

    pr = sub.add_parser("predict", help="单条文本试跑")
    pr.add_argument("rules", help="生成的 rules.py")
    pr.add_argument("--text", required=True, help="要判别的文本")
    pr.add_argument("--explain", action="store_true", help="列出命中的规则明细")
    pr.set_defaults(func=_cmd_predict)

    x = sub.add_parser("export", help="打包成可分发的规则包")
    x.add_argument("rules", help="生成的 rules.py")
    x.add_argument("--name", default="未命名规则包")
    x.add_argument("--task", default="未命名任务")
    x.add_argument("--license", default="CC-BY-NC-4.0")
    x.add_argument("--out", default=None, help="输出 zip 路径")
    x.set_defaults(func=_cmd_export)

    return p


def main(argv: list[str] | None = None) -> int:
    # 模型配置不内置默认值：从环境变量 / zeroinfer.env 读（模板见 zeroinfer.env.example）
    cfg.load_env_file()
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "teacher", None) is None:
        args.teacher = cfg.env_or_none("ZEROINFER_TEACHER")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
