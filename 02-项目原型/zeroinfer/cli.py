"""ZeroInfer command line interface, implemented with the standard library."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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

    try:
        teacher = build_teacher(args.teacher, args.base_url, args.api_key, args.concurrency)
    except RuntimeError as e:
        print(_c(f"\n  × {e}\n", RED))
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
    print(f"  老师  {teacher.name} · {mode_desc}")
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

    # [3/5] 贪心选择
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
        f"贪心覆盖保留 {len(rs.rules)} 条"
    )

    if not rs.rules:
        from .rule import min_support_for

        need = min_support_for(args.min_confidence)
        print(_c("\n  × 没有规则能在校准集上达到置信度门槛。\n", RED))
        print(f"  门槛 {args.min_confidence} 意味着每条规则至少要覆盖 {need} 条校准样本且全对。")
        print(f"  当前校准集只有 {len(calib_t)} 条，单条规则最多覆盖 {len(calib_t)} 条。")
        print("\n  三个可选方向：")
        print(f"    1. 降门槛：--min-confidence {max(0.5, args.min_confidence - 0.25):.2f}")
        print(f"    2. 扩样本：校准集需 ≥ {need * 6} 条（保证每条规则有足够覆盖）")
        print("    3. 换任务：这个任务可能不适合规则化，先跑 check 确认")
        return 4

    # [4/5] 阈值校准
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
    print(f"  {SEP}\n")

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


def _cmd_inspect(args: argparse.Namespace) -> int:
    """逐条审查规则。这是「这是代码不是模型」的证据。"""
    try:
        mod = _load_rules_module(args.rules)
    except (FileNotFoundError, SyntaxError) as e:
        print(_c(f"\n  × {e}\n", RED))
        return 2

    rules = list(mod.RULES)
    confs = list(getattr(mod, "CONF", []))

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
            {
                "id": r[0], "label": r[1], "precision": r[2], "support": r[3],
                "all_of": list(r[4]), "none_of": list(r[5]), "source": r[6],
            }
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
        default=0.60,
        help="规则置信度下界门槛（Wilson）。0.85 需要每条规则覆盖 ≥22 条校准样本",
    )
    f.add_argument("--max-rules", type=int, default=60)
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
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
