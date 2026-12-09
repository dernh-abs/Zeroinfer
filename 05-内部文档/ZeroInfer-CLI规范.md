# ZeroInfer CLI 规范 v0.1

> 七个命令，五个是 P0。
> 设计原则：命令行不藏黑盒，每一步都把中间态摊在终端上。

---

## 0. 全局约定

**退出码**

| 码 | 含义 |
|---|---|
| 0 | 成功 |
| 1 | 运行错误（IO、老师模型超时、生成异常） |
| 2 | 参数错误（字段不存在、路径不可写、样本量不足） |
| 3 | 可行性不达标（`check` 主动劝退） |
| 4 | 指标未达标（`fit` / `eval` 没到 P0 门槛） |

退出码 3 和 4 是刻意的：**工具要敢于说"这事做不了"。**

**通用参数**

```
--teacher TEXT      老师模型，默认读 ZEROINFER_TEACHER
--base-url TEXT     OpenAI 兼容端点，默认读 ZEROINFER_BASE_URL
--api-key TEXT      默认读 ZEROINFER_API_KEY
-q, --quiet         只输出关键数字
--json              机器可读输出，供 CI 调用
```

**输出风格**：数字对齐；进度用 `[n/5]`；关键指标用 `✓ / ✗ / ▼`，不用 emoji；每个命令结尾给一条 `→` 下一步建议；失败必须给"原因 + 可执行建议"，不许裸抛 traceback。

---

## 1. `zeroinfer annotate` — 生成待复核标签（P0）

`annotate` 接受未标注 JSONL、显式标签集合和老师模型，写出 `label`、`teacher_label`、`label_source` 与 `review_status=pending`。老师输出仅作建议；用户必须逐条核对，确认后标记为 `approved` 才能 `fit`。标注失败或格式异常需要显眼提示，不能静默当成可信标签。

```bash
zeroinfer annotate inbox.jsonl --labels "退款,物流,故障,其他" --teacher qwen2.5:7b --out reviewed.jsonl
```

## 2. `zeroinfer check` — 可行性检测（P0）

开工前的廉价实验，半天跑完，避免在不该做的任务上耗一个月。

```bash
zeroinfer check <data> --text-field TEXT [--label-field TEXT]
                       [--consistency-runs 3] [--sample 200]
```

```
  ZeroInfer · 可行性检测

  样本  500 条 · 4 类（退款 182 / 物流 143 / 故障 112 / 其他 63）
  老师  qwen-turbo · 3 轮自一致性

  ──────────────────────────────────────────────
  老师自一致性      96.4%    ✓ 边界清晰
  逻辑回归基线      88.2%    ✓ 规则化有希望
  ──────────────────────────────────────────────

  结论：可以固化
  建议目标    准确率保留 95% / 直出率 70%
  预计成本    约 ¥0.60（1500 次标注）

  → zeroinfer fit data.jsonl --label-field category
```

**劝退（退出码 3）**

```
  老师自一致性      71.3%    ✗ 边界模糊
  逻辑回归基线      54.0%    ✗ 规则化无望

  结论：不建议固化
  原因：同一输入 3 次标注有 28.7% 不一致，任务本身噪声大于规则能表达的上限。
  建议：先收窄任务定义（合并相近类别），或补充判别标准后再试。
```

---

## 3. `zeroinfer fit` — 规则提取（P0，核心）

```bash
zeroinfer fit <data> --text-field TEXT --label-field TEXT
                     [--out rules.py] [--target-coverage 0.70]
                     [--min-precision 0.95] [--max-rules 60]
                     [--delta auto] [--no-llm-rules] [--min-samples 200]
```

```
  ZeroInfer · 规则提取

  [1/5] 样本切分      300 挖掘 / 100 校准 / 100 测试（按标签分层）
  [2/5] 老师标注      500/500 · 38.2s · ¥0.42
  [3/5] 候选规则      决策树 24 · 频繁模式 61 · 老师自解释 18  →  103 条
  [4/5] 规则选择      贪心覆盖 · 保留 43 条 · 冲突合并 6 组
  [5/5] 代码生成      rules.py · 187 行

  ──────────────────────────────────────────────
  准确率保留   96.1%    老师 92.0% → 规则 88.4%   ✓
  规则直出率   74.0%    置信度阈值 δ = 0.85      ✓
  延迟 P99     0.4 ms   老师 620 ms             ✓
  调用成本     -76%     月省约 ¥2,340 @12万次/天  ✓
  ──────────────────────────────────────────────

  ✓ 已写出 rules.py（零第三方依赖 · 187 行 · 可单测）
  → zeroinfer eval rules.py --test heldout.jsonl
```

**样本不足（退出码 2）**

```
  ✗ 样本量不足：87 条 < 最小要求 200 条

  规则挖掘在 87 条样本上必然过拟合，线上会崩。
  当前分布：退款 41 / 物流 29 / 故障 12 / 其他 5
  建议：补到 200 条以上；「其他」类仅 5 条，优先合并或补充。
```

**指标未达标（退出码 4）**

```
  准确率保留   88.2%    ✗ 低于 95% 门槛
  规则直出率   41.0%    ✗ 低于 70% 门槛

  差异集中在「其他」类：规则 61.3% vs 老师 89.0%
  建议：合并「其他」到相邻类，或补 100 条该类样本后重跑。
  已写出 rules.py，可先看效果：zeroinfer inspect rules.py
```

---

## 4. `zeroinfer eval` — 评估（P0）

```bash
zeroinfer eval <rules.py> --test <data> [--text-field TEXT] [--label-field TEXT]
                          [--delta FLOAT] [--plot]
```

```
  ZeroInfer · 评估（测试集 1000 条，全程未参与挖掘与调参）

  混淆矩阵（行 = 老师，列 = 规则）
           退款  物流  故障  其他  回退
  退款      241    2     0     1     12
  物流        3  198     1     0     14
  故障        0    1   176     2     11
  其他        2    0     3    89     18

  逐类差异
  其他    规则 83.2%  vs  老师 89.0%   ▼ 语义长尾为主
  故障    规则 95.1%  vs  老师 96.7%   ✓
  退款    规则 97.6%  vs  老师 97.2%   ✓
  物流    规则 96.1%  vs  老师 96.6%   ✓

  阈值扫描
  δ      直出率   准确率保留
  0.70   91.2%    91.4%
  0.80   82.5%    94.6%
  0.85   74.0%    96.1%   ← 当前
  0.90   61.3%    97.8%

  → zeroinfer inspect rules.py --worst 10
```

---

## 5. `zeroinfer inspect` — 审查规则（P0）

给人看的命令，也是 demo 里"这是代码不是模型"的证据。

```bash
zeroinfer inspect <rules.py> [--rule R07] [--worst N] [--label TEXT]
```

```
  R07 → 退款    来源 频繁模式    support 46    precision 0.957

    if 命中词表「退款|退货|退钱|申请退」
    and 命中词表「没收到|迟迟|一直没」
    then 退款

  覆盖 46 条 · 与老师一致 44 条
  不一致 2 条：
    #118  「退款流程走完了但钱没到」      老师 = 物流
    #302  「申请退款后快递显示已签收」    老师 = 退款
```

`--worst 10` 按 precision 升序列出最该修的规则。

---

## 6. `zeroinfer predict` — 单条试跑（P1）

```bash
zeroinfer predict <rules.py> --text "退款申请三天了还没到账" [--explain]
```

```
  命中 R07 · 置信度 0.957
  → 退款
  耗时 0.31 ms
```

未命中时：

```
  无规则命中 · 置信度 0.000
  → 回退老师（rules.py 不产生结论）
  建议：这条属于长尾，检查是否需要补规则
```

---

## 7. `zeroinfer export` — 打包规则包（P1）

```bash
zeroinfer export <rules.py> --name "电商工单分类" --license CC-BY-NC-4.0
```

```
  ✓ 已打包  ecommerce-ticket-zh.zip
    rules.py     187 行 · 零依赖
    meta.json    任务 / 指标 / 老师模型 / 生成日期 / 许可证
    tests/       12 条边界用例
    README.md
```

**规则包是 Git 仓库，不是数据库。** Web 只是货架。

---

## 8. 命令优先级与排期对应

| 命令 | 优先级 | 排期 |
|---|---|---|
| `annotate` | P0 | W1 |
| `check` | P0 | W1 |
| `fit` | P0 | W1~W3 |
| `inspect` | P0 | W3 |
| `eval` | P0 | W4 |
| `predict` | P1 | W5 |
| `export` | P1 | W6 |
