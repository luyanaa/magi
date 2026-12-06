# H_shape 结果（真实 cohort，单卡）

_状态：真实执行完成，Gate 4 独立数值复算与 AN 行分区更正已由 Main 审读。以下仅描述冻结的有限 shape 策略；不构成统一科学 PASS，也不证明物理/神经噪声机制。H_mean 结果另见 `mean/RESULTS.zh-CN.md`，两卡不合并作结论。_

## 固定支持上的 primary 结果

两臂均用完全相同的原 full-P 条件均值 `m_P`、source-OOF centered residual、权重与 RMS；X0 使用 `[B,Vprefix]`，X1 只在相同上下文上追加 `d`。唯一 primary 为固定 1,176 行权重上的 `NLL2(X1,e)−NLL2(X0,e)`，其中 `e=Y−m_P`，越负表示该有限 X1 形状策略的 centered-error log score 越低。

| 固定权重结果 | 数值 |
|---|---:|
| X0=`[B,Vprefix]` 平均 raw NLL2 | 0.435476348798 |
| X1=`[B,Vprefix,d]` 平均 raw NLL2 | 0.425220326004 |
| `delta_shape_d_vs_prefix`（X1−X0） | **−0.010256022794** |
| 注册行 / 有限得分行 | 1,176 / 1,176 |
| 原始行权重总和 | 1.0 |

该负差只表示：在这套固定支持、共同 `m_P` 与共同 `Vprefix` 下，冻结的 d-enabled K=2 zero-conditional-mean covariance-mixture 策略获得较低的描述性 centered prediction-error log loss。它不是 H_mean 的均值结果，也不是对任意 shape 族的结论。

## AN 行分区描述（原始目标权重）

每一行按其 `unit` 字段的第二段 `str(row["unit"]).split("|")[1]` 归入唯一 AN。行集合不重叠且覆盖全部 1,176 行；AN0/AN1 权重质量分别为 10/17、7/17，总和 1。下表只在对应 AN 子集内按冻结的原始 target-row weights 归一，没有等动物权重、检验或 veto。

| AN | 行数 | 原权重质量 | X0 NLL2 | X1 NLL2 | X1−X0 |
|---|---:|---:|---:|---:|---:|
| AN0 | 720 | 10/17 | 0.607470050573 | 0.580299032649 | −0.027171017924 |
| AN1 | 456 | 7/17 | 0.189771060548 | 0.203679316512 | +0.013908255964 |
| 合计 | 1,176 | 1.0 | — | — | — |

AN0/AN1 方向相反只是分层描述，不改变预先固定的总体权重或 primary，也不作异质性检验。animal×AN 单元内的原权重描述行保存在 Gate 4 refresh capture；没有计算 equal-animal pooled outcome。双 AN 动物 15、17 的每行仅按其 `animal×AN` unit 进入一组。

## 选择、有限尾部与完整执行

每臂 19 个 outer units 独立按冻结的 source-only LOAO 规则选择 eta：

| eta | X0 units | X1 units |
|---:|---:|---:|
| 0.05 | 4 | 9 |
| 0.10 | 6 | 6 |
| 0.25 | 3 | 2 |
| 0.50 | 6 | 2 |
| 1.00 | 0 | 0 |

两臂没有选到 eta=1，但各自选择 eta 的结果可能影响正则化/聚类，不能将总体差异唯一归因于真实 d 信息。

有限尾部均保留。绝对加权 primary 贡献最大的两行：

| index | record / animal / target | X0 NLL2 | X1 NLL2 | 行差 X1−X0 | 原权重贡献 |
|---:|---|---:|---:|---:|---:|
| 265 | 5 / 5 / 25 | 12.268494246 | 5.928961253 | −6.339532994 | −0.005179357021 |
| 703 | 13 / 13 / 7 | 2.053118535 | 5.976014110 | +3.922895575 | +0.004807470068 |

真实计算使用单进程、native threads=1、`-B`；命令为 `.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner shape --execute`，实际 Python exit=0，wall 2,412.6589 s。service 采用 PTY 合并 stdout/stderr，因此 `shape_run.stderr.log` 是空占位文件，**不是**“无 stderr”的证据。结果共 304 个 P-policy、221 个新 triple-pool policy / 40,000 个 source candidate scores、83 个由既有 Gate 2 身份证明复用的 pair-policy、19 个原 full-P anchors、102 个 source stacks、830 个 unique inner + 38 个 outer = 868 shape fits、166 directed contexts / 1,660 validation cells，以及 1,176 个 outer scored rows。没有删减有限极端行。

## Gate 4 独立数值审计与 AN 更正

完整 Gate 4 replay 状态 `match`、0 failures：`review/gate4_shape_replay.json`。该 replay 核对 221 个新 triple P-policy 的 40,000 个 raw-NLL2 source candidate scores、868 个 shape fit identities/parameters、1,660 个 directed cell（103,920 row scores）、原 full-P common means、1176 rows/weights/support 与 primary。最大绝对差：P CV NLL2 `1.07e−14`，shape row raw NLL2 `1.43e−14`，mP `1.78e−15`，outer row raw NLL2 `7.11e−15`，primary contrast `1.39e−17`，row weight `2.17e−19`。该 full capture 的 core 数值核验有效，但其中最初的 AN 描述字段采用了 physical-animal roster membership，双 AN animal 的行被重复计入，曾错误显示 828/558 行；**这些历史 AN 字段已由下列 refresh 取代，不得复用**。

AN-only 描述修正实际运行：`.venv/bin/python -B -m experiments.toyoshima_residual_cards.review.gate4_shape_replay --refresh-an-partition`；Python exit=0，stderr 单独捕获且为空。`review/gate4_shape_an_partition_refresh.json` 状态 `match`、0 failures，检查 `720+456=1176`、行索引恰好分区一次、原权重质量 `10/17 + 7/17 = 1`，并从同一个 immutable `results_shape.json` 读取。Reference SHA-256 `6213ee1a68ad011bac79f603aef916f9b951c0be8f58be0cb0f313bd168c9756`；results SHA-256 `a4ad3c0654b1374d2e907560fc5a9fd0ae92b7ea993bf7e414086501c0c1216a`。更正说明保存在 `review/gate4_shape_an_partition_correction.json`；旧错误描述仍原样留在原 capture 中作为历史记录，未改写/隐去。

独立边界：reference expected side 未 import/call H_shape/H_mean producer 或 shared baseline 的 feature/score/selector/fit 实现；它复用冻结旧 data/runner/background 的 full-file 输入验证、窗口几何、G/background 运算和 B/d 构造，故不宣称 full-stack 独立。AN refresh 只对已独立逐行复算的 immutable 结果重新分区/汇总；没有新拟合、预测、target scoring、selection、选参或 tolerance 改动。

## 解释边界与下一步候选

共同使用的 `m_P` 不保证是真实条件均值。令 `b(X)=E[Y|X]−m_P`，且 `e=Y−m_P`，则 `E[ee'|X]=Cov(Y|X)+b(X)b(X)'`。因此 H_shape 的 log-score 收益可能包含共同均值失配项，**不是纯神经/物理 conditional-noise 证据**。H_mean 的固定 `lambda=0.1` ridge 没有净改善，也不证明 `b(X)=0` 或没有其它均值动力学。两臂各自 source-LOAO 选择 eta；eta/regularization 差异亦可能贡献有限策略的表现。

两卡在同一已暴露 processed cohort 上逐一执行、分别回答其有限问题。输入经历的 upstream whole-trace detrend/normalization 与 filter/fill 时间支持未知，nominal phase 不等于真实 delivery。不得外推到 online forecast、causality/control law、Markov、intrinsic neural/physical noise、总体效应或独立复现；无 p/CI/bootstrap/permutation/equivalence/阈值/全局科学 PASS，AN/animal 方向不作为 veto。更窄的后续候选仅是先检查 AN 条件迁移/匹配正则化下 d 增量与风险模式；这不是自动授权的第三个实验或调参。

## 证据与冻结身份

| 证据 | SHA-256 |
|---|---|
| `shape/results_shape.json` | `a4ad3c0654b1374d2e907560fc5a9fd0ae92b7ea993bf7e414086501c0c1216a` |
| `shape/selection_shape.json` | `e6a293bf9f19f05ce159631d38047ba24e9186945c7c164d88b63be85b7d1f59` |
| `receipts/shape_execution.json` | `ea1e3e5cd3ae6b8cecd670381c5e83c29134e070cd1a4991c9d586fa7efa5013` |
| `review/gate4_shape_replay.json` (core replay; superseded AN description) | `d7e4aa0b180eee04eddd25a2ccb4d2ce37e2a081e8ca62caadbd883a2b4e355b` |
| `review/gate4_shape_an_partition_refresh.json` (correct AN table) | `5d6e8cced5614066730c0211be0d19fba4fcfb098703d16fec1db14797dc6f15` |
| `review/gate4_shape_main_disposition.json` | Main’s Gate 4 engineering/numerical disposition |

At execution, `shape/run.py`=`2014bb5f…`, `shape/model.py`=`420247b3…`, `runner.py`=`229d0492…`, `baseline.py`=`94d5caea…`, `mean/run.py`=`f5313dd4…`, `mean/model.py`=`c67aed8c…`; frozen shape protocol/card/manifest pins remain `2f479117…` / `4f1cef76…` / `9614f082…`. Freeze status fields remain historical and unchanged.
