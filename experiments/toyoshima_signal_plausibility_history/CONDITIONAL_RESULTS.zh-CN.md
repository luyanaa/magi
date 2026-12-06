# Conditional 整体收益（视觉前提未核查）

**视觉前提状态：`NOT_VERIFIED_SIGNAL_CONTENT_UNAVAILABLE`。仓库里没有任何真实信号图（`figures/` 为空），因此本文只回答"在既有 processed signal 与既有 unit loss 之下，历史项整体是否更有利"，完全不回答"这些信号看起来是否合理"。不得把本文读作对用户条件的完整满足。**

## 1. 唯一 loss 输入与冻结口径

| 项 | 值 |
|---|---|
| 输入 | `experiments/toyoshima_support_stability/results.json` |
| SHA-256 | `4f9ce9932ff74f619c33334ff8cefa3ab3242d85d3ba713ae40cc7847bbac736`（与 pin 相等） |
| 口径 Card | `CARD.zh-CN.md`，SHA-256 `a14e007d9dcab01ecd7a085c643cf49d041b1762a8fc037a092959f557b2f401`（首次 global stats 前冻结） |
| 计算代码 | `scripts/produce_conditional.py`，canonical 运行时版本 SHA-256 `70b322618c8a1cd48de77af4cd7200bfe8e4f008c7c907d1fc181c9e35ec3adb`；output-path 打印修正后当前磁盘版本 SHA-256 `393f749b3c62a160c676a05bb2e1bc9f4684ecb4e474f89d709d7482af60f6ca`（修正不影响任何数值，见 `receipts/cli_path_fix.json`），仅标准库 |
| 产物 | `conditional_results.json` SHA-256 `2e17c4bced6aa23bb0ce592e29d138c0e691fab21673aa27446c65bef35696ea` |
| 运行 receipt | `receipts/conditional_run_receipt.json` SHA-256 `f2f6d19cdafec922e4aef8f2d065dd34bd42189ec9297594cf008906865032c0` |

Hierarchy（事前固定）：每 AN 内对 available scored 神经元单元等权取 mean → 每 physical animal 内对 available AN 等权取 mean → physical animal 等权。`available` = `unit_risks` 中 `status == "scored"` 的 62 个单元；14 个 `unsupported_target_unit` 保留 null、不插补、单列。无任何额外 QC mask，不删动物、不删单元、不按 loss/risk 选子集，不新 fit/predict/CV，不重聚合 epochs。

## 2. 结果（三个对比并列，同一权重）

| 对比 | mean | median | 负/零/正（animal D） | 改善比例 | 有效 animal N |
|---|---:|---:|---|---:|---:|
| `H_noP = BH − B1`（主） | **+0.003433** | **+0.000560** | 8 / 0 / 9 | 8/17 = **0.4706** | 17 |
| `H_vs_Q = BH − BQ`（非嵌套替换，次参照） | +0.0000033 | +0.000400 | 7 / 0 / 10 | 7/17 = 0.4118 | 17 |
| `BH − B0`（第三；B0 = 当前 sign-onehot） | +0.003454 | +0.001189 | 8 / 0 / 9 | 8/17 = 0.4706 | 17 |

方向约定：差值为负 = BH 更低（历史项更有利）。

三者一起读（不挑最有利的一条）：主对比的均值与中位数都为正，只有 8/17 动物出现改善；`H_vs_Q` 的均值几乎为 0 但改善比例更低（7/17）；`BH − B0` 与主对比同向。**没有一条对比显示历史项整体更有利**。第 4 节的模型平均 loss 是**另一套权重**（62 个 scored 单元逐单元等权），与这里 animal 等权差的 estimand 不同，二者不可相除，本文不给出任何百分比式的"相对改善"。

## 3. 每只 physical animal 的 D（全部保留，无删除）

| animal | AN coverage (valid/expected) | unit coverage | D (H_noP: BH−B1) | D (H_vs_Q: BH−BQ) | D (BH−B0) |
|---:|---|---|---:|---:|---:|
| 1 | 1/1 | 3/4 ⚠ | -0.001640 | +0.000400 | -0.000507 |
| 2 | 1/1 | 4/4 | +0.000949 | -0.002778 | +0.018211 |
| 4 | 1/1 | 3/4 ⚠ | -0.000485 | +0.000408 | -0.004336 |
| 5 | 1/1 | 4/4 | +0.001388 | +0.000638 | -0.005763 |
| 6 | 1/1 | 3/4 ⚠ | -0.002450 | -0.001000 | -0.001537 |
| 7 | 1/1 | 4/4 | +0.002207 | -0.000251 | -0.006737 |
| 9 | 1/1 | 4/4 | -0.003113 | +0.011985 | +0.011498 |
| 10 | 1/1 | 4/4 | +0.000560 | +0.003675 | +0.001593 |
| 11 | 1/1 | 3/4 ⚠ | -0.004304 | -0.007441 | +0.003496 |
| 12 | 1/1 | 1/4 ⚠ | +0.052198 | -0.033264 | +0.052021 |
| 13 | 1/1 | 4/4 | -0.000315 | -0.004367 | -0.000258 |
| 14 | 1/1 | 4/4 | -0.000158 | -0.000244 | +0.001902 |
| 15 | 2/2 | 6/8 ⚠ | +0.003366 | +0.014833 | +0.007025 |
| 17 | 2/2 | 6/8 ⚠ | +0.005336 | +0.003538 | +0.011941 |
| 20 | 1/1 | 4/4 | +0.004403 | +0.004255 | +0.001189 |
| 22 | 1/1 | 3/4 ⚠ | +0.001082 | +0.009660 | -0.030855 |
| 23 | 1/1 | 2/4 ⚠ | -0.000664 | +0.000008 | -0.000157 |

17 只动物在三个对比下都可用（`D` 均非 null，有效 N = 17，无全部 unsupported 的动物）。9 只动物未达**各自**的 expected coverage——单 AN 动物 expected 为 4，双 AN 动物（15、17）expected 为 8，其中 15 与 17 都是 6/8。覆盖缺口涉及两个层面的事实，而不是本轮新诊断出的两个原因，**不能统一归因为"literal 标签缺失"**：record 级的事实是该 animal 的某条 record 的文字标签里没有该名字；unit 级的事实是该 unit 在冻结评分域中本来就是 `unsupported_target_unit`（评分状态沿用旧 study，而不是本轮按标签重新判定）。两者可以并存，本报告不推断哪一个构成上游原因。animal 12 只有 1/4。这不是剔除，是覆盖不足；它们仍按各自 available 单元等权计入，不插补、不加权补偿。本表只作分解展示，不要求每只动物改善，也不据此增删动物。

**冻结评分域中未评分的 unit**（≠ 该 animal 的所有 record 都没有该 literal 标签）：

- animal 1 · AN=0：3/4，ASEL 未评分
- animal 4 · AN=0：3/4，ASER 未评分
- animal 6 · AN=0：3/4，ASEL 未评分
- animal 11 · AN=1：3/4，ASER 未评分
- animal 12 · AN=1：1/4，ASEL / BAGL / BAGR 未评分
- animal 15 · AN=0：2/4，ASEL / ASER 未评分
- animal 17 · AN=0：3/4，ASEL 未评分；AN=1：3/4，ASER 未评分
- animal 22 · AN=0：3/4，ASER 未评分
- animal 23 · AN=0：2/4，ASEL / ASER 未评分

具体反例（`source_plan.json` 的 `literal_primary_rows`）：record 23 的 ASER 在标签文件第 11 行记为 **present**，record 24 的 ASER 是 `missing_label`；两者合并成 `animal=23|AN=0|neuron=ASER` 时，在旧 loss 源里该 unit 是 `unsupported_target_unit`。所以"unit 未评分"不能被读成"这只动物的每条 record 都没有该标签"。本轮的 62 scored / 14 unsupported、所有 coverage 计数与权重一律沿用旧源，不因这条澄清改动。

## 4. 参考背景（描述，不作主张）

四个模型的 unit loss 在 62 个 scored 单元上的等权均值（全部并列，不挑指标）：B0 0.021659、B1 0.022421、BQ 0.022255、BH 0.023871。仅用于给上表差值一个尺度感，不是假设检验，也不构成模型选择。

## 5. 事前算术控制与独立核对

- A/B/C 手工控制（`receipts/conditional_selfcheck.json`）：11/11 通过。`D_A = +0.5`、`D_B = −2`、`D_C = null`、global mean = median = **−0.75**、负/零/正 = 1/0/1、改善比例 1/2、有效 N = 2；把 4 个单元直接 pool 得 **−0.5**，与 −0.75 不同，说明该控制能抓出漏掉 AN/animal 层级的错误。
- 独立复核：Good 的 `audit/conditional_source_driver.py` 在真实 source 上执行（只读其代码，未修改），stdout 存为 `audit/conditional_reference_results.json`（SHA-256 `f5009a72c699c47b142c8e74eab667259787ad03045ca64b9ad2302da5964ce1`）。与我的结果逐项比对 17 animal × 3 contrast 的 `D`、每 AN 可用/应有单元数、null 集合与 global mean/median/counts/fraction，容差事前固定 `abs 1e-12 或 rel 1e-12`：**PASS**，54 组均通过预先固定容差比较，不表示逐位相等（`receipts/conditional_reference_comparison.json` SHA-256 `f070010a6fa56ebf01576c624000607cbeb023a36dd4467c1e21fac1f3aa936c`）。
- 复现分两步，不能混为一谈：(a) 修正前，同一模块以 throwaway 输出路径二次执行，**数值与 coverage payload 在忽略 timestamp / run metadata 后与 canonical 一致**，但该次 CLI 因最终打印 `out.relative_to(REPO_ROOT)` 限制而 **exit 1**（数值已在报错前写出）；(b) 该打印限制已按单行修正为 `str(out)`，修正后以仓库外临时 `--out` 实际执行一次，**exit 0**，除 `created_utc`、`run`、`code.sha256` 这些必然的 provenance 差异外全部 payload 完全一致，source/Card/canonical 三个 hash 均未改变（`receipts/cli_path_fix.json`）。`receipts/conditional_run_receipt.json` 里的 code pin 是**历史版本**，现磁盘脚本 hash 已不同，新 hash 由新 receipt 绑定，不主张旧 pin 仍等于磁盘。

## 6. 边界（不要越读）

- **没有任何 real gallery**；`figures/` 为空。视觉前提既非 QC pass 也非 QC fail，而是未核查。
- 这是 post hoc 汇总：口径在 cohort/MSE 已暴露后选定；cohort 沿用原 study 既有 cohort，本轮不新选、不重组，不是 blind prereg，也不是新 replication。
- 无 CI、无新模型拟合、无分层胜率要求；不给统一科学验收，不宣称因果、在线、物理时钟或 latent state 识别。
- 单动物上的大值（如 animal 12 的 +0.052）只作覆盖说明，不做删一敏感性分析，也不据此改评分 mask。
