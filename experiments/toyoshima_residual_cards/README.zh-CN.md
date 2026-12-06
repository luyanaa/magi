﻿# Toyoshima residual cards — H_mean 与 H_shape 分卡真实结果及独立审计完成

本目录包含两张在同一既有 processed cohort 上按冻结顺序逐一执行的卡。H_mean fixed-λ 主 contrast `Bd−P = +0.00198314`，未改善 registered MSE2；H_shape 在固定原 full-P 均值与共同 prefix shape context 下得到 `X1−X0 raw NLL2 = −0.01025602`。两卡独立报告，不合成统一科学 PASS，也不对无限制均值/噪声机制作推断。
Gate 1/2（H_mean）与 Gate 3/4（H_shape）的技术/数值审计均完成；`freeze_manifest.json` 中 `score_authorized: false` 仍仅是冻结时点的历史字段，冻结设计未改写。

## H_mean 真实结果（已产出，无 PASS/无推断）

- 结果：`mean/results_mean.json`（sha256 2b6101e3…），selection
  `mean/selection_mean.json`（a30981ac…），执行 receipt
  `receipts/mean_execution.json`（8831b893…），运行捕获
  `receipts/mean_run.{stdout.log,stderr.log,exit,start_utc,end_utc}`。
- 运行：单进程、native threads=1、`-B`，2026-11-04T12:20:46Z→12:53:33Z，wall
  1,966.7 s，exit 0，stderr 空；5,525 个新 P cells 全为本次新拟合，83 个 pair-pool
  重拟合精确复用旧 cache。19 units / 1,176 行全部 scored / 38 ridge。
- 固定权重 contrast（1,176 行，weight_sum 1.0）：
  `delta_mean_vs_P = +0.00198314`、`delta_mean_d_vs_B = −0.00063330`、
  `delta_mean_B_vs_P = +0.00261644`。读法：预注册的 d-enabled 有限 ridge 修正
  没有降低相对原 P 的注册均分（主 contrast 为正），而 Bd 低于 B-only（d 特异性项
  为负）；按冻结 outcome rule 属 `no_improvement` 分支，不推断其他条件均值不存在。
- 描述统计（固定权重）：整体 P=0.17132178、B=0.17393822、Bd=0.17330492；
  AN0（720 行）P=0.224606、B=0.226518、Bd=0.226527；AN1（456 行）
  P=0.095201、B=0.098824、Bd=0.097274。逐 animal（17 个）中 8 个 animal 的 Bd 均值
  低于 P，Bd−P 区间 [−0.01241, +0.02092]，B−P 区间 [−0.00155, +0.01452]；
  Bd 与 B 的逐 animal 差异区间 [−0.01722, +0.01371]。
- 尾部：最大有限 MSE2 行 index 265（P 5.23327、Bd 5.11815、B 4.97458），其对主
  contrast 的固定行权重贡献为 −9.405831196842e-5，已保留未删；最小有限 MSE2 约 3.1e-5。
- 独立复算：`review/gate2_mean_replay.json`（d2e56ae7…）335 项检查全 pass，
  最大差异 2.2e-15（条件均值），contrast 差异约 1e-17；密度数学另有
  `review/gate2_density_preflight.json` 记录的单/双分量手算对照（差异 0 与 8.9e-16）。
  该 replay 共享冻结旧 runner/data/background 的输入验证与 G 算子，不宣称全栈独立。
  限制（必须随结果同时说明）：P 用 NLL2 选参而 ridge 用 MSE2 拟合（目标不匹配）、
  ρ 网格粗、OOF 训练基线比 held-target 少一个 donor（stacking transport）、单一已
  暴露 cohort、λ=0.1 固定非最优、d 含 current prefix point；无 p/CI/bootstrap/阈值，
  无科学 PASS。

## H_shape 真实结果（单卡，有限策略）

- 1,176/1,176 注册行均有有限分数，原权重和为 1。固定共同 original-P 均值后，X0=`[B,Vprefix]` 的平均 raw NLL2 为 0.435476348798，X1=`[B,Vprefix,d]` 为 0.425220326004；primary `delta_shape_d_vs_prefix = −0.010256022794`。
- AN 描述使用每行 `unit` 的 AN 段分组，并在子集内按原目标行权重归一：AN0 720 行、质量 10/17，X0=0.607470050573、X1=0.580299032649、差 −0.027171017924；AN1 456 行、质量 7/17，X0=0.189771060548、X1=0.203679316512、差 +0.013908255964。两组无重叠并覆盖全部 1,176 行；方向相反是描述统计，不是 veto 或新的检验。
- `review/gate4_shape_replay.json` 的逐行 core replay 为 `match`、0 failures；其历史 AN 字段曾错误按 physical-animal roster 重复分组 (828/558)，现由 `review/gate4_shape_an_partition_refresh.json` 的 unit-row partition 取代。不可再使用旧 AN 字段。
- 真实结果、eta 分布、尾部贡献、误差与边界详见 `shape/RESULTS.zh-CN.md`；Gate 4 主 disposition 见 `review/gate4_shape_main_disposition.json`。这仍是有限策略下的 centered-error log-score 观察，不是条件均值、物理/神经 noise 或全局科学结论。

## 所有权边界

- 设计方（冻结，禁改）：`mean/protocol.json`、`mean/EXPERIMENT_CARD.zh-CN.md`、
  `shape/protocol.json`、`shape/EXPERIMENT_CARD.zh-CN.md`、`freeze_manifest.json`。
- 实现方（生产侧）：共享 `baseline.py`/`synthetic.py`/`runner.py`，`mean/` 与 `shape/`
  两卡实现、`test_*.py`、本 README/RUN_CARD、`receipts/**` 及执行后相应结果文件。
  本轮 `shape/model.py` 保持 Gate 3 数学参考时的字节；生产编排实现位于
  `shape/run.py`、`runner.py`、`test_shape_run.py`。
- `review/**` 存放审计与参考证据，不是冻结协议；冻结 manifest 的 `score_authorized: false`
  是冻结时点的历史字段。每张卡须由 Main 独立 gate 释放，本目录不修改冻结文件。

## 共享基底层 API（`baseline.py`）

- `load_dataset()`：直接调用冻结的 `runner.load_dataset()`（只读，不写 receipt/
  cache），并核对输入身份与四个拟合源码哈希是否仍为冻结值。
- `fit_pool(...)`：用冻结 `_fit_pool` 拟合 25 个纯 P 网格单元（P-only），
  G 特征按 own-animal-excluded 交叉拟合。
- `select(...)`：完整 `Ppolicy(Q)` —— 对 Q 内每个验证动物 v 在 `Q\{v}` 上拟合
  25 个候选，按冻结的 NLL2 规则（record-equal，先动物后记录；突变失败即
  `+inf`；并列取较大 η 再取较大 ρ）选参，再在 Q 上用选中单元重拟合；重拟合失败
  会原样传播其 status/errors。
- `predict_rows(...)`：只用一个
  `conditional(X_b, shift = g + ρd).mean` 给出 full-P 条件均值；保留所有 own-prefix
  可观测的行，后续窗口损坏只让对应 origin 无效，未来标签缺失只让该行不可打分。
- `row_support_problem(...)` / `oof_baseline(...)`：源动物 a 的基线必须来自整个
  `Ppolicy(Q\{a})`（含重新选参）；只有所有预定 source 行与标签都有效时才返回
  训练栈，否则 `rows = None`、`usable_for_training = False` 并逐阶段记录类型化失败。
- `CompositeCache`：只写本目录 `cache/`；旧实验 cache 只读，且仅在纯 P 拟合身份
  （冻结输入身份 + 四个冻结源码哈希 + key/动物序/单元）完全一致时才可复用；向旧
  根写入一律拒绝。
- `baseline_coverage(...)`：不拟合，仅按角色与池大小枚举覆盖面。

## H_mean 卡片（`mean/`）

- `mean/model.py`：固定 λ=0.1 的加权多输出 ridge。source 加权标准化特征与残差输出
  （零方差/不可分辨方差坐标保留、scale=1），未惩罚截距，目标
  `Σ w‖u_z−b0−x_zβ‖² + 0.1‖β‖_F²`，通过惩罚正规方程 Cholesky 求解；λ 不按行数缩放。
- `mean/run.py`：
  - 旧 selected full-P 基线：按旧 `results.selected_models` 的 P 条目重算旧
    `_fit_job` key，核对 `cache_file`/payload 身份/ordered `source_records`/ρ/η，
    再用 S 的 moment estimate 重建 G，给出解析 full-P 条件均值 `g+ρd+E_P[e|B]`；
  - source OOF 栈：每个 `a` 用完整 `Ppolicy(S\{a})`（内部重新选 ρ/η）产生
    `u_a=Y_a−m_P^{S\a}(a)`，权重 `1/(D_s R_a T_r)` 归一为 1，每个 donor animal 质量相等；
  - 两臂（`B`、`B+d`）共用同一残差栈与权重，无 λ CV；
  - 逐行 `MSE_2` 与三个固定权重 contrast；任一 registered primary pair 不可用时整条
    contrast `unavailable`（不重归一化、不裁剪有限极端值）；
  - `plan()` 不拟合，只枚举 19 units / 83 policies / 221 fold pools / 5,525 cells /
    38 ridge fits / 0 λ cells。

## H_shape 卡片实现与真实结果（`shape/`；Gate 3/4 已完成）

- 固定完整 original-P 条件均值；X0=`[B,Vprefix]`，X1=`[B,Vprefix,d]`，两臂共用
  同一 source-OOF residual、权重和 zero-centered RMS；K2 零残差均值全协方差混合只建模
  条件形状，不表示偏斜或额外条件均值。
- `shape/run.py`：每个 source animal 的残差基线为整个 `Ppolicy(Q\{a})`，其 rho/eta
  重新在自身池内选择；对每个 held validation `v`，独立重建 `Ppolicy(Q\{v})` 和 shape
  source stack。交换 h/v 角色时共享相同无角色 shape fit identity，validation score
  仍分别保留。当前 original full-P mean anchor 只读验证旧 selected cache identity，
  不使用 H_mean 输出或 held H_mean outcome。
- 原始 source mass 为 `1/(D_s R_a T_r)`，每 animal 原始质量 `1/D_s`；shape η 用
  source-only LOAO，以全部规定 validation 为完整支持，不对失败 folds/rows 重归一。
  原始 target row 权重不变；缺一条注册对比行则 contrast 为 `null`。
- `plan()` 仅枚举/读验输入、原始 P anchors 和 exact job/source identity，无新拟合、
  预测或打分。已运行只读计划并核验：19 units、304 Ppolicy pools、704 pure-P pools /
  17,600 cells（含 10,000 个四重排除新 P cells）、830 unique inner shape fits、
  1,660 directed validation score cells 与 38 outer shape fits。
- Gate 3 Main disposition 记录了 source/CLI 审读与 release；真实 cohort 运行与审计见实际 receipts 及 Gate 4 文件。Synthetic 证据仍仅为工程验证，不替代真实结果或科学解释。

## 命令（`runner.py`）

```bash
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner check
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner jobs
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner smoke-capture
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner mean-plan
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner mean-smoke
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner verification
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner mean --execute   # 已执行，不重跑
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner shape-plan
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner shape-smoke-capture
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner shape --execute  # 已按 Main Gate 3 release 执行，勿重跑
```

环境固定：执行时 `OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=1`、
`PYTHONDONTWRITEBYTECODE=1`、`-B`；默认单进程串行。`check`/`jobs`/两卡 `*-plan` 只读真实验证与枚举；`*-smoke` 为合成端到端。H_mean 与 H_shape 真实计算均已结束，不因另一卡结果重新选均值/超参或重跑。

## 现有证据

- 共享层与 H_mean 历史实现验证：`receipts/mean_implementation_verification_r2.json`
  记录当时 42 项通过、mean-smoke 子进程证据及旧基线只读身份审计；它不覆盖当前
  H_shape 代码。较早的 33 项记录仅属历史。
- 描述统计边界：`run.animal_summary` 与 unit 的 per-model 汇总都按“该模型在完整
  registered rows 上全有限”才给出加权均值；否则 `mean = None` 并给出
  `required_rows/valid_rows/missing_rows/status`。单个 arm 失败不会抹掉其它
  arm 或其它模型的均值，也不对 partial 行做重归一化。结果 schema 升为
  `..._mean_results_v2`（`animal_summary[animal].models.<P|B|Bd>` 与
  `unit_status.*.mse.<model>_support`）。
- 汇总修复后的合成 capture：`receipts/mean_smoke_inner_after_summary_fix.json`；
  其源码身份见该 receipt，不借用为当前 H_shape 证据。
- 独立数值对照：`review/main_mean_numeric_probe.json` 保存 Main 对 ridge 实现所作的 augmented WLS/KKT 参考；Gate 1 已由 Main 独立 disposition（`review/gate1_mean_main_disposition.json`），仅为实现/数值审计，不是科学 PASS。
- 共享层历史证据：`receipts/synthetic_smoke_capture.json`、
  `receipts/synthetic_smoke_inner.json`；更早的 `receipts/synthetic_smoke.json`
  仅作历史保留。
- H_shape 数学参考：`review/gate3_shape_reference_capture.json` 及 Gate 3 disposition，限定于模型数学与工程边界。
- H_shape 实际运行：`shape/results_shape.json`、`shape/selection_shape.json`、`receipts/shape_execution.json` 和 `receipts/shape_run_process.json`；service PTY 合并 stdout/stderr，空 stderr 占位不证明无 stderr。
- H_shape Gate 4 全量行/参数复算：`review/gate4_shape_replay.json`；正确 AN 分区复算：`review/gate4_shape_an_partition_refresh.json`；Main disposition：`review/gate4_shape_main_disposition.json`。
- H_shape 专项 tests/synthetic/plan 记录为 Gate 3 工程证据，不能被表述为科学结果或全栈独立复现。

## 完成状态与解释边界

H_mean 已完成独立真实结果审计；H_shape 已完成按冻结次序的真实运行、Gate 4 数值复算及 AN 描述更正。结论严格按卡分开：有限 λ=0.1 ridge 未改善 H_mean 主 MSE2；有限 d-enabled zero-mean K2 shape 策略在共同原 P 均值、共同 Vprefix 下呈现较低的整体 centered-error log loss。不得把 shape 差异当成纯噪声证据：若 `b(X)=E[Y|X]−m_P`，则 `E[(Y−m_P)(Y−m_P)'|X]=Cov(Y|X)+b(X)b(X)'`；H_mean ridge 失败也不证明 `b=0`。

此 cohort 已暴露且为 upstream whole-trace detrend/normalization 后的 processed observable，filter/fill 的时间支持未知，nominal phase 非真实 delivery。无在线/因果/control-law/Markov/内在神经/物理噪声/总体/独立复现外推；无 p/CI/bootstrap/permutation/equivalence/阈值/中位数/全动物或分层 veto；不做统一科学 PASS。更窄的后续候选仅为先检查 AN 条件迁移/匹配正则化下 d 增量与风险模式，不自动授权第三实验或额外调参。
