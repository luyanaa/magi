# H_mean 结果（真实 cohort，单卡）

_状态：真实运行与独立数值审计均已完成。以下只报告这个本地预先冻结的有限
fixed-λ 线性 ridge 策略在固定支持上的结果；不是统一科学验收，也不构成对
其它条件均值、动力学或噪声机制的推断。_

## 观察（固定支持）

- 覆盖：17 physical animals、19 animal×AN units、19 条 ordered same-record
  `[RIMR, RMED]` 记录、1,176 个目标行；20 个 ledger 槽中 record 24 为
  `unsupported_joint_panel_missing_RIMR`，record 23 保留为 AN0/R1/T54。
- 运行：单进程、native threads=1、`-B`；2026-11-04T12:20:46Z→12:53:33Z，
  wall 1,966.7 s，exit 0，stderr 空。5,525 个三排除 P cells 全部新拟合，
  83 个 pair-pool 重拟合按精确身份复用旧 cache；38 个 ridge 模型。
- 固定支持完备：1,176/1,176 行三模型分数有限，`weight_sum = 1.0`，未删行、
  未重归一化、未裁剪有限极端值。

## 三个固定权重对比（主结果表）

| contrast | 含义 | 值 |
|---|---|---|
| `delta_mean_vs_P` | `MSE2(P+B+d) − MSE2(P)` | **+0.0019831388786700267** |
| `delta_mean_d_vs_B` | `MSE2(P+B+d) − MSE2(P+B)` | **−0.0006332979198997466** |
| `delta_mean_B_vs_P` | `MSE2(P+B) − MSE2(P)` | **+0.002616436798569773** |

三模型固定权重均分：

| 模型 | 均分 |
|---|---|
| P（旧 full-P 条件混合均值） | 0.17132178269344417 |
| P+B | 0.1739382194920137 |
| P+B+d | 0.17330492157211447 |

## 有限策略命题与读法

本地预先冻结的命题是：固定原 P 均值后，用 source-OOF 残差训练的 `λ=0.1` 加权多输出
ridge 修正（`B` 与 `B+d` 两臂）是否降低留出动物 MSE2，以及 d 是否有超出
B-only 校准的增量。

- 主 contrast 为正：该 d-enabled 修正**没有**降低相对原 P 的注册均分。
- `d` 特异性 contrast 为负：Bd 比 B-only 校准更低，但两者都高于 P；按冻结
  outcome rule 这属于 `no_improvement` 分支——可以描述"比更差的 B 校准好"，
  不能说"当前 d 带来净收益"。
- 非负/失败只约束这个有限估计量，不表示不存在其它条件均值、动力学或更细的
  ρ/MSE2 调参策略。

## 描述统计（不作 veto，不替代主对比）

| 层 | 行数 | P | P+B | P+B+d |
|---|---|---|---|---|
| AN0 | 720 | 0.2246062424084599 | 0.2265180421183148 | 0.22652665519068255 |
| AN1 | 456 | 0.09520112595770988 | 0.09882418716872875 | 0.09727387354559026 |

（全体固定权重均分见上方"三模型固定权重均分"表，此处不重复。）

- 逐 animal（17 个）固定权重均值范围：P 0.04819–0.39190，B 0.04812–0.39475，
  Bd 0.04747–0.38910。
- 8/17 个 animal 的 Bd 均值低于 P；Bd−P 区间 [−0.01241, +0.02092]，
  B−P 区间 [−0.00155, +0.01452]，Bd−B 区间 [−0.01722, +0.01371]。

## 尾部风险（保留，不删）

- 最大有限 MSE2 行 index 265（`w = 0.0008169934640522876`）：
  P 5.233273447074439、P+B 4.974579920751005、P+B+d 5.118146073225093。
  该行对主 contrast 的固定权重贡献为 `w*(Bd-P) = -0.00009405831196842023`，
  即这一行是**改善方向**（与全体 `+0.001983…` 相反）。它的单项规模
  `w*MSE2(P+B+d) = 0.004181491889889782` 只是该行加权分数，不是主 contrast 贡献。
  该行按设计保留，不删不裁剪。
- 最小有限 MSE2 约 3.1e-5。没有 non-finite 行；没有重归一化。

## 独立审计

- `review/gate2_mean_replay.json`：335 项检查全部 pass；点预测最大差
  2.220446049250313e-15，CV 分数最大差 1.5543122344752192e-15，contrast
  最大差 9.974659986866641e-18。独立实现覆盖行权重、ledger、cache/anchor
  身份、条件高斯密度（自身 Cholesky，先对 X 边缘归一）、663 个 fold 的选择、
  source-OOF stack、两臂 ridge（Good 的 augmented WLS 参考）、MSE2 与
  per-model full-support 汇总。
- 该 replay 共享冻结旧 `runner`/`data`/`background` 的输入验证与 G 算子；
  这不宣称全栈独立。
- 首次 replay 因把 `animal|AN` 反过来解析而失败；失败日志与 Python exit 1
  保留在 `review/gate2_mean_replay_attempt1_failure.json`，未做任何 fit 回退。
- 密度数学另经一次性手算 probe 校验（单分量闭式差 0.0，双分量 joint−边缘
  分解差 8.9e-16），记录于 `review/gate2_density_preflight.json`。

## 竞争解释（必须同时说明）

- 原 P 用 NLL2 选参与 ridge 用 MSE2 拟合存在目标不匹配；收益/损失可能来自
  基线 calibration 而非残差结构。
- ρ 网格粗（0…1 五档）；更细 ρ 或直接按 MSE2 调 P 会改变基线，未检验。
- OOF 训练基线比 held-target 原 full-P 少一个 donor，存在小样本 stacking
  transport 偏差。
- 单一已暴露 cohort；上游 detrend/normalization 与 filter/fill 的时间支持未知；
  nominal phase 不等于实际 delivery；`d` 含 current prefix point。
- 固定 λ=0.1 不是最优；结论只适用于这个本地预先冻结的 regularizer。

## 产物

| 产物 | 文件 | sha256（前 16 位） |
|---|---|---|
| 结果 | `mean/results_mean.json` | 2b6101e3b41a23ac |
| 选择证据 | `mean/selection_mean.json` | a30981ac32d73298 |
| 执行 receipt | `receipts/mean_execution.json` | 8831b89324d39317 |
| 独立复算 | `review/gate2_mean_replay.json` | d2e56ae7dc438234 |
| 密度 preflight | `review/gate2_density_preflight.json` | 4d507ba0fff893eb |
| Gate 1 disposition | `review/gate1_mean_main_disposition.json` | 9d18504df122d20a |
| Gate 2 disposition | `review/gate2_mean_main_disposition.json` | 677d19b9a06740c2 |
