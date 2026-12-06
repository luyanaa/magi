# Toyoshima predictive-state round：卡 1、卡 2 与卡 3 结果

**总状态（completed）：** 三卡均已完成独立技术复核（1/3、2/3、3/3）。卡 1 接受有限正向组平均 H 增量；卡 2 维持两项固定 C-shape 特征的负结果；卡 3 报告有限跨动物一步/两步递推预测效用，精确 composition/Markov/控制律未确立。逐卡技术复核不构成统一科学验收。独立复核：[card1](review/card1.json)、[card2](review/card2.json)、[card3](review/card3.json)；独立 reference 脚本：[reference_card1.py](review/reference_card1.py)、[reference_card2.py](review/reference_card2.py)、[reference_card3.py](review/reference_card3.py)、[compare_card3.py](review/compare_card3.py)；card 3 reference 输出：[card3_reference.json](review/card3_reference.json)。

# 卡 1 — 同一 ψ_F 任务上的 source-only ridge 估计器诊断

**卡 1 状态：** 已完成独立技术复核（review 1/3；[card1.json](review/card1.json)）；下方卡 1 数值保留不变。

## 1. 卡 1 范围

- 卡 1 只替换估计器：相同 source rows/weights、目标 `ψ_F`、17 animal outer folds、76 target slots（62 scored + 14 unsupported）、记录/anchor/animal 层级与平方损失。
- 卡 2 在此之后才获授权并执行（见卡 2 节）；卡 3 在卡 2 完成后才获授权并执行（见卡 3 节）。
- 旧未惩罚 OLS primary 永久保留、只读：BH−B1 动物等权均值 `+0.0034329927346839735`，中位数 `+0.0005603873049494044`，8/17 动物为负。
- 所有新数字都是同一 cohort 上的 exploratory estimator diagnostic，不是独立复制，也不是新生物学样本。

## 2. 冻结协议与输入

卡 1 执行前先写 `protocol.json` revision 1；卡 1 完成后、任何卡 3 拟合之前，仅追加卡 3 多输出 ridge 目标尺度约定（输出求和 + λ‖A‖²_F；CV/报告为三分量均值 MSE，即目标/3，不改变 λ 含义），形成 revision 2。卡 1 的模型/估计器字段未变；为保证 receipt 中的协议哈希与当前文件一致，卡 1 以同一确定性代码重跑并复核，指标逐位一致。

当前 `protocol.json`（revision 2）sha256 `dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb`。其 authorization/status 字段是初始授权 snapshot，不随后续逐卡放行改写；执行状态以 receipt 与本报告为准。输入全部来自已冻结缓存（卡 2/3 按协议读取 primary20 processed float32 arrays），未读取 raw movie：

| 输入 | sha256 |
|---|---|
| `experiments/toyoshima_history_ablation/results.json` | `580c394829b39991e7fd9568b2d5d138d30c8c10c3ca85dae7cd2f253222eb72` |
| `experiments/toyoshima_state_sufficiency/results.json` | `3b26f37b2339d2a61b649b100314f009266b3a8489d174deb0f2bdbe0d092253` |
| `experiments/toyoshima_state_sufficiency/source_plan.json` | `9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe` |
| `experiments/toyoshima_current_quadratic/results.json` | `354ac5d9562314dfa7f29e1f2a9be3877b3a65b8bf635eeb9b8f71dd026d5762` |
| 父协议 `toyoshima_state_sufficiency/protocol.json` | `d026ab4f8ebd4936ff1031d59c8661d62811d7b75dc4af3c5d3db32c548f8917` |

运行前 214 项 preflight 全部通过，包括：两份缓存逐 block ψ 与旧 B1 prediction 完全一致；76 fold 的 source weights 与冻结 `hierarchical_source_weights` 完全一致；62 个旧 scored unit 的 B0/B1/BH 逐 episode loss 与 unit loss 可复算；旧 primary 均值/中位数/负动物数 pin 一致；旧 BQ 缓存与旧 B0/B1/BH 一致；target animal 不进入 donor，held-out 记录集合与目标动物全部记录一致。

## 3. 模型与调参（冻结）

- `B0 = onehot(s_C)`；复用旧缓存，不新拟合。
- `B1 = onehot(s_C) + ψ_C`。
- `BH = onehot(s_C) + ψ_C + ψ_H`。
- `BQ = onehot(s_C) + ψ_C + ψ_C²`。
- source-weighted L2 column-scaled ridge：不中心化、无 intercept；只惩罚连续系数；`onehot(s_C)` 类别系数不惩罚。惩罚施加在 source-L2 缩放后的连续系数坐标，`β_raw = β_scaled / scale` 用于报告 raw 系数与预测贡献。
- λ 网格 `{1e-4, 1e-3, 1e-2, 1e-1, 1, 10}`。每个 outer fold 只用 B1 作 leave-one-source-animal-out 内层 CV 选一次 λ，随后 B1/BH/BQ 共用同一 λ；动物等权 CV loss 最小，精确并列取较大 λ。
- 缺失 source sign ⇒ 该预测/fold 为 unknown；未出现的类别不被置零、也不建类别。零加权范数连续列定义 scale=1、系数固定 0。
- 汇总沿用 target 的 record→anchor→unit→AN→animal 层级；unsupported 不记零。

## 4. 执行命令与真实状态

以下为当时实际执行命令与状态；已接受的 card artifacts 不再用 `--overwrite` 重跑，安全复现/独立核对命令见 README。

```bash
.venv/bin/python -m unittest experiments.toyoshima_predictive_state_round.test_predictive_state_core
# 8 tests, OK（当时；最终套件 14 tests）

.venv/bin/python experiments/toyoshima_predictive_state_round/run.py card1 --phase smoke
# exit 0；仅 4 只动物，接线/序列化证明，不是科学结果

.venv/bin/python experiments/toyoshima_predictive_state_round/run.py card1 --phase full --overwrite
# exit 0；76 folds（首次 full 亦为 exit 0，重跑用于加入诊断字段），结果卡 1 正式输出

.venv/bin/python experiments/toyoshima_predictive_state_round/audit/replay_card1_qr.py
# exit 0；status=passed
```

最终 full 产物 `card1_results.json` sha256 `730a7f5d159487566fe4b53b82f4f875b0e3e83990939ddfea87ea668cf356bd`；运行环境 Python 3.11.17 / NumPy 2.4.6，单线程 CPU。

独立 QR/augmented-LS 复算 76 folds × 3 models = 228 个解：

- 最大 `β_scaled` 差 `3.19e-16`
- 最大 prediction 差 `3.89e-16`
- 最大 episode loss 差 `3.33e-16`
- unit loss 复算差 `0`
- λ 选择不一致 `0`；B1/BH/BQ outer fit 使用同一 λ 的不一致 `0`
- target weight 和不为 1 的 fold `0`

## 5. 覆盖

| 项目 | 数量 |
|---|---|
| target slots | 76 |
| 旧 scored units | 62 |
| 旧 unsupported units | 14（保持 unsupported，不补零） |
| 新执行 folds | 76 |
| 新 scored units | 62 / 62 |
| tuning-unsupported folds | 0 |
| 三模型 fit 状态 | 228/228 `ok` |
| 新 old-domain paired units | 62 |

λ 分布（76 folds）：`1e-4: 11`、`1e-2: 8`、`1e-1: 8`、`1: 3`、`10: 46`。**57/76（75%）落在网格边界**；内层第二优 λ 的 CV loss 差距 usual median 为 `0.00020235880082742795`。

> 勘误：已接受的 card 1 artifact 原字段为 `0.00020338801233216446`（upper-middle），lower-middle 为 `0.00020132958932269143`，两者均值即 usual median `0.00020235880082742795`；差 `1.029211504736515e−6`。该差异只影响诊断摘要，不进入 λ 选择/fit/prediction/primary。旧 JSON 保留为历史 artifact，不重算、不 repin；`run.py` future emitter 已改用真正的偶数 median。证据：[`review/card1.json#/arithmetic_erratum`](review/card1.json#/arithmetic_erratum)。

## 6. 主要对比（17 animal 等权；负值 = ridge BH loss 更低）

| 对比 | 均值 | 中位数 | 负/零/正动物 |
|---|---:|---:|---:|
| 新 ridge `ΔH = L_BH − L_B1` | −0.0002165683 | −0.0000439870 | 10 / 0 / 7 |
| 新 ridge `BH − BQ` | +0.0004838103 | −0.0001519244 | 9 / 0 / 8 |
| 新 ridge `BH − B0_cached`（collapse 诊断） | −0.0005967482 | +0.0000708367 | 7 / 0 / 10 |
| 旧 OLS `BH − B1`（不变，仅同域参考） | +0.0034329927 | +0.0005603873 | 8 / 0 / 9 |
| 旧 OLS `BH − BQ`（不变，仅同域参考） | +0.0000032854 | +0.0004003868 | 7 / 0 / 10 |

新旧配对域为全部 62 个旧 scored units。62 个 unit 中，旧 ΔH 与新 ΔH 同号 54 个；另有 5 个 unit 从旧正转为新负、3 个从旧负转为新正。

## 7. 绝对损失（animal 层级）

| 模型 | 新 ridge | 旧 OLS |
|---|---:|---:|
| B0（复用） | 0.0229798 | 0.0229798 |
| B1 | 0.0225996 | 0.0230012 |
| BH | 0.0223831 | 0.0264342 |
| BQ | 0.0218993 | 0.0264310 |

ridge 使 B1/BH/BQ 的绝对损失均低于旧 OLS；但这是正则化对三个模型共同的作用，本身不区分 H 的增量。BQ 仍是绝对损失最低的 cell。

## 8. 收缩与预测贡献

BH raw 系数相对旧 OLS 的比例（76 folds）：

| 连续项 | usual median | 原 artifact upper-middle | min | max | 与旧 OLS 同号 folds |
|---|---:|---:|---:|---:|---:|
| ψ_C | 0.05068754420838244 | 0.0512 | −0.4992 | 0.9998 | 61 / 76 |
| ψ_H | 0.09519411058564647 | 0.0956 | −0.0092 | 1.0509 | 75 / 76 |

上表的 usual medians 来自 review erratum `saved_coefficient_ratio_median_correction`；原 artifact 的 even-n upper-middle（0.0512 / 0.0956）保留为历史值，不重算、不 repin。`run.py` future emitter 已统一改用真 median。就 usual median 而言，ψ_H 系数约为旧 OLS 的 9.52%，个别 fold 甚至反号。BH 预测贡献的 animal 层级均值：类别项 `+0.003163`、ψ_C `−0.004346`、ψ_H `+0.000364`（ψ_H 中位 `−0.000116`，9/17 为负；此处 median 由正确 helper 计算）。这些是 signed 预测贡献；正负可在 animal 间抵消，其数值不是 H 效应的 magnitude，也不是 incremental loss attribution，因此不能仅凭 signed 均值小就推断 H 效应很小或已经 collapse。BH−B0 与非零 ψ_H 系数按有限描述保留。

## 9. 结果解释（按事先冻结的判读分支；本 cohort 已暴露，不声称正式盲法）

1. **正则化改变绝对误差。** B1/BH/BQ 的 animal 层级绝对损失都低于旧 OLS。这与“估计器/正则化选择会影响风险”相容；它不能直接识别有限样本方差分量，也不能单独归因于 H。
2. **预定 common-ridge 下出现小幅组平均 H 增量。** 新 `ΔH` 动物等权均值为 `−2.16568e−4`、中位 `−4.3987e−5`（10/17 动物为负）；`BH−B0` 均值也为负（`−5.9675e−4`）。这是该任务、该估计器下的小幅有限预测增量事实，不应因 10/17 非全赢、`BH−B0` 中位为正或个别 stratum 不赢而被否认；但也不能升级为 memory 或 causal dynamics 证据。
3. **λ 选择边界密集，构成事先冻结的不确定条件。** 57/76 folds 选在网格边界（46 个在 10，11 个在 1e−4），内层第二优差距的 usual median 为 `0.00020235880082742795`（原 artifact upper-middle `0.00020338801233216446`；见 §5 与 [`review/card1.json#/arithmetic_erratum`](review/card1.json#/arithmetic_erratum)）。按卡 1 事先规定的判读规则，应把该 estimator diagnostic 标为**不确定**，不扩大网格、不按 held-out 结果重新选 λ。这是不确定性说明，不是新的统一验收门槛，也不是 median veto。
4. **可报告的范围。** 该预定 common-ridge 下存在小幅组平均 H 增量，但 λ 边界密集、跨模型比较（`BH−BQ` / `BH−B0`）与独立泛化证据有限；不能宣称已识别 memory/causal dynamics，也不能宣称已无 H 净增益。
5. **跨模型描述。** BH 的动物等权平均 loss 仍高于 BQ（`BH−BQ` 均值 `+4.84e−4`）。BQ 是非嵌套替代表示，此描述不构成对 H primary 的否决，也不作等效性结论。
6. **旧 primary 未被覆盖或改写。** 旧 62-unit OLS 结果仍是历史主结果；本卡是并列的新估计器输出。

结论一句话：**在同一 ψ_F 任务与事先冻结的 common ridge 下，出现小幅组平均 H 增量（`ΔH` 动物等权均值 `−2.17e−4`）；但 λ 边界密集、稳定性/跨模型/独立泛化证据有限，不能称为 memory 或 causal control dynamics，也不能称为无 H 净增益。旧 OLS primary 保持不变。**

## 10. 限制

- 同一 20 records / 17 animals cohort，处理后信号的回顾性预测；不是独立复制、不是因果 input-response、不是 online forecast。
- 名义 60 s cycle 几何；ψ_F 是整块未来 F-block summary，不是单点预测。
- 无 p 值、CI、等效性检验或新验收门槛。
- 14 个 unsupported target slots 保留原状态；未补零、未更换动物/strata。
- λ 边界与内层小验证集（每只 donor 的少量 anchor）限制了收缩强度的可辨识性；按协议不扩展网格。

## 11. 卡 1 文件

- `protocol.json` — 三卡冻结协议（卡 1/2/3 均已执行；v2 为只读历史 snapshot）。
- `core.py` — 共享特征/fold/ridge/加权汇总/C-shape 特征。
- `run.py` — 唯一 CLI：`card1`、`card2`、`card3` 可执行。
- `card1_results.json` — 76 fold 完整输出、predictions、weights、λ、系数、贡献。
- `card1_receipt.json` — 命令、exit status、runtime、pins、coverage、结果哈希。
- `card1_smoke_results.json` / `card1_smoke_receipt.json` — 小规模接线证明，不是科学结果。
- `audit/replay_card1_qr.py` / `audit/card1_replay_check.json` — 卡 1 独立 QR 复算证据。
- `test_predictive_state_core.py` — 11 个针对性测试（含卡 2 的 affine/+scale 不变性、C 边界不读未来、undefined RMS）。
- `README.zh-CN.md` — 入口与状态。

卡 3 已执行；review 3/3 技术核对完成（[card3.json](review/card3.json)）。

# 卡 2 — 固定 ψ_F：scalar C / richer C-shape × 无 H / 同一个 H

**卡 2 状态：** 执行完成，review 2/3 技术核对完成（[card2.json](review/card2.json)）。以下为同一 cohort 的 exploratory 表示对照，不是独立复制或因果结论。

## 12. 范围与复用

- 严格沿用卡 1 的 old 62-unit / 207-episode 计分域、17 animal outer folds、source membership/weights、current-curvature categories、目标 `ψ_F`、记录/anchor/animal 层级和 old mask。
- B1/BH 的 predictions、unit losses、λ **逐项复制**卡 1 artifact；不重新拟合 scalar cells、不重跑卡 1、不重新选 λ。卡 1 artifact sha256 `730a7f5d…`，card1 receipt sha256 `03f37634…`。
- 新拟合仅 `C_plus = onehot(s_C)+ψ_C+z_cos+z_sin` 与 `C_plus_H = C_plus+ψ_H`，均在卡 1 每 fold 选定 λ 下拟合；continuous θ 仍为 source-weighted L2 column-scaled ridge，类别不罚，新列 scales 只由各 outer 训练 source rows 计算。
- 全部 76 slots 保留；14 个 `unsupported_target_unit` 不记零。四 cell 共同可比 62/62 units。
- 允许缓存全部 209 个 supported C block；科学计分/source donors 仍是 207 episodes / 62 units。额外 2 个 C 可观测 episode 属于 animal 23 AN0 ASER（expected records 23+24；record 24 缺 ASER 使整个 unit unsupported），不进入计分或 donor。

## 13. 冻结 C-shape 特征

对每个三周期 C block 的 exact half-open bounds：

- `τ_t=(t-l_i+1/2)/(u_i-l_i)`；`g_cos=cos(2πτ_t)`，`g_sin=sin(2πτ_t)`。
- 每个 g 对 `[1,t]` 的仿射 span 投影并取残差 q（用 centered t 稳定计算同一 span），再缩放到 C 内均方为 1。
- `r_t = Y_t − â_C − b̂_C t`，与 cached `s2_exact` 同一 C block affine residual。
- `z_k = mean_C(q_k(t) r_t) / sqrt(s2_exact)`。
- 不读 C 边界外帧；不换频率/window、不用 F 或 future RMS、不混 dtype/materialization；无 epsilon/impute。几何或 RMS undefined 保留 unsupported。

## 14. 执行与覆盖

以下为当时实际执行命令与状态；已接受的 card artifacts 不再用 `--overwrite` 重跑，安全复现/独立核对命令见 README。

```bash
.venv/bin/python -m unittest experiments.toyoshima_predictive_state_round.test_predictive_state_core
# 11 tests OK
.venv/bin/python experiments/toyoshima_predictive_state_round/run.py card2 --phase smoke --overwrite
# exit 0；4 animals，真实 feature+fit path，不是科学结果
.venv/bin/python experiments/toyoshima_predictive_state_round/run.py card2 --phase full --overwrite
# exit 0；76 folds
```

- 40/40 signal/label pins 一次核对通过；literal `line_1based-1` 绑定与 source plan 一致。
- 209/209 supported C features `supported`；`max |rms2_float − cached s2_float| = 2.22e−16`。
- 新拟合 152/152 `ok`；λ/category mismatch 0；ψ_C、ψ_H new-column scales 与卡 1 B1/BH 一致（0 mismatch）。
- λ 逐 fold 沿用卡 1：`1e-4: 11`、`1e-2: 8`、`1e-1: 8`、`1: 3`、`10: 46`；未重选、未扩网格。
- B1/BH predictions 414 个 target-cell 值逐项复用；`card1_scalar_H_equals_reused = true`。
- 独立 QR replay（152 个 C_plus/C_plus_H 解）：max β diff `1.28e−15`，max prediction diff `1.36e−15`，max episode-loss diff `2.01e−16`，unit-loss diff 0，B1/BH copy mismatch 0。
- 四 cell pair coverage `62/62`；每个 cell defined 62；76 slots 中 62 scored + 14 unsupported。

## 15. 主要结果（17 animal 等权；负值 = 该对比中前项 loss 更低）

| 对比 | 均值 | 中位数 | 负/零/正动物 | 解释方向 |
|---|---:|---:|---:|---|
| `scalar_H = BH − B1`（复用卡 1） | −0.0002165683 | −0.0000439870 | 10 / 0 / 7 | 卡 1 的小幅组平均 H 增量，逐位复现 |
| `rich_noH − B1 = C_plus − B1` | +0.0003167673 | +0.0003621695 | 7 / 0 / 10 | 正值 = richer C 平均更差 |
| `rich_H = C_plus_H − C_plus` | +0.0000668634 | +0.0001289949 | 7 / 0 / 10 | 正值 = 同一 H 在 rich C 上平均更差 |
| `interaction = rich_H − scalar_H` | +0.0002834318 | +0.0000078957 | 8 / 0 / 9 | 正值 = rich C 下 H 增量未变得更负 |

Animal 层级绝对损失：B1 `0.0225996`、BH `0.0223831`、C_plus `0.0229164`、C_plus_H `0.0229833`。加入两项固定 C-shape 后绝对损失升高；B1/BH 与卡 1 完全相同。

`interaction` 是描述量，不是新 primary；不以单一 animal/stratum/median 另立结论。

## 16. 解释（按事先冻结分支）

1. **richer C 的 no-H cell 没有改善。** `C_plus − B1` 均值 `+3.17e−4`，中位 `+3.62e−4`；两项固定帧内 harmonic 特征在该 ψ_F 平方损失上没有提供平均增益，方向仍混合（7/17 为负）。
2. **同一个 H 在 rich C 上也没有恢复负增量。** `C_plus_H − C_plus` 均值 `+6.69e−5`，中位 `+1.29e−4`；`interaction` 均值 `+2.83e−4`。卡 1 的小幅 scalar H 负增量（`−2.17e−4`）没有在这两个固定 C-shape 特征下加强，反而略向不利方向移动。
3. **对“scalar C 压缩使 H 看起来像补偿”的解释是削弱，而非支持。** 若 richer C 改善且 H 增量消失，才支持该候选；本卡没有观察到 richer C 的平均改善。也不能把此结果升级为“C-state 已完整”或“H 无信息”。
4. **保留 card 1 结论。** `scalar_H` 均值仍为 `−2.17e−4`，与卡 1 逐位一致；卡 2 既未否定该有限组平均增量，也未提供新的独立泛化证据。
5. **按预定停止规则**，不再扫描更多频率、局部窗口或 polynomial；不因个体/median/BQ 否决平均效应，也不把 signed 贡献均值当 importance。

一句话：**在这组固定两维 C 帧内形状特征下，richer C 与同一 ψ_H 都没有改善同一外层 ψ_F loss；卡 1 的小幅 scalar H 组平均增量仍在，但“scalar C 压缩解释 H”这一候选未被支持。结论仅限同一 cohort 的预测诊断。**

## 17. 限制

- 同一 20 records / 17 animals cohort、处理后信号、名义 60 s 几何；不是独立复制、因果 input-response 或 online forecast。
- 无 p 值、CI、等效性检验或新验收门槛；λ 沿用卡 1，未重选、未扩网格。
- 两个固定 harmonic 特征不代表完整 C 状态；其无增益不证明其他表示也无效。
- 2 个额外 supported C 仅缓存，不计分、不当 donor；14 个 unsupported slots 保留。
- signed 预测贡献可跨 animal 抵消，本卡不将其作为效应大小或增量损失归因。

## 18. 卡 2 文件与验证

- `card2_results.json` sha256 `418fc4175313afd4ebdb92db3bb90e107738870f3905b147a80ac2810128e88a`；`card2_receipt.json` 绑定同一输出。
- `card2_feature_cache.json` sha256 `ff435c536cb72297006ff22078ebae2e173cdaec14c362dd4716668e3dbe588b`（209 rows，含每 block `rms_abs_diff`）。
- `card2_smoke_results.json` / `card2_smoke_receipt.json` — 真实 feature+fit 接线证明，不是科学结果。
- 卡 2 复用绑定：`card1_results.json` sha256 `730a7f5d159487566fe4b53b82f4f875b0e3e83990939ddfea87ea668cf356bd`；card1 receipt sha256 `03f37634c1fb101fda63e973f748e7a5f969e2a1155d93ed020925998ce3a608`。
- 40/40 pins、209 features、152/152 new fits、62/62 pair coverage 均记录在 `card2_results.json`/`card2_receipt.json`。

卡 3 已执行；以下为卡 3 结果与整轮闭环，review 3/3 已完成。

# 卡 3 — 非重叠 local-invariant state 的跨动物一步/两步 affine 预测

**卡 3 状态：** 执行完成，review 3/3 技术核对完成（[card3.json](review/card3.json)；独立 reference [card3_reference.json](review/card3_reference.json)）。新 task 与旧 ψ_F MSE 不可直接比较；以下为同一 processed-observation cohort 的探索性预测诊断。

## 19. 状态、配对与域

- 主 20 records / 65 present literal traces；保留 80 record slots、76 unit slots、17 animal slots；15 个 missing-label 槽不补零。
- 从 cycle 4 起非重叠 `[4+3j, 7+3j)`（只保留完整 3-cycle block）：`S_j=(ψ_{C,j}, z_cos,j, z_sin,j)`。j=0 用旧 H0，j=1 用旧 C0，j≥2 用旧 F_{3(j-2)}；同 record/neuron 的 cached ψ、bounds、`s2_exact` 校验一致。重复 cached 角色组 64 个，0 mismatch。
- 230 个 state，全部 `ready`；每条 trace 3/4/6 states 分别 36/26/3 条。ζ 由同一 verified local-shape 函数在 exact bounds 的实际 Y 上提取；`max |rms2_float − cached s2| = 2.22e−16`。
- h1 target pairs 165、h2 target pairs 100（全部 present traces）。invalid state 不压缩 index；本数据无 invalid state，但仍保留实际 j 索引与 pair 计数。
- 76 units 中 63 个有 present record 并 scored；13 个 `unsupported_no_present_record` 保留。63 个 scored units 全部 h1/h2 可定义；其中包含 animal 23 AN0 ASER（record 23 有 label，record 24 缺 ASER），这是新 available-record 域相对旧 62-unit 域多出的 unit。
- 40/40 signal/label pins 通过；literal `line_1based-1` 绑定与 source plan 一致。

## 20. source、normalizer、CV 与模型

- source：同 AN / neuron、target animal 全部 records/ANs 排除；donor 的 available records 可独立进入权重。transition weights `1/(D_s R_a J_{r,h})`，donor→record→transition 等权；normalization distinct state blocks 按 donor→record→block 等权、ddof=0、只用 source。所有 fold 的 transition 权重和最大偏差 `2.22e−16`，normalization 权重和最大偏差 `4.44e−16`。
- outer μ/σ 为 source-only，h1/h2/T1/T2/rollout/persistence/source-target-mean 共用。Inner CV 每个 split 只用 inner-training donors 重算 μ/σ、weights；未使用 outer target。
- `T_h(z)=b_h+A_h z`，penalty 仅 `λ‖A‖_F²`，b 不罚；在 standardized state 坐标内直接施加，无额外 feature-L2。CV/report 为三分量平均 MSE。
- T1 与 direct T2 各自用六 λ 网格、source-animal LOOCV；先在 record 内均摊 transition，再在 validation animal 内等权 records，最后 validation animals 等权，选 λ；exact ties 取较大 λ；T1² rollout 复用 T1。outer fits 63/63 T1 ok、63/63 T2 ok；λ 分布 h1：`1e-4:5, 1e-2:4, 1e-1:19, 1:16, 10:19`；h2：`1e-4:3, 1e-2:2, 1e-1:21, 1:22, 10:15`。h1 边界 24/63，h2 边界 18/63。
- h2 的 T2、T1²、persistence、source-target-mean 使用同一 input `S_j`、target `S_{j+2}`、μ/σ 与 pair mask。

## 21. 覆盖与真实计数

| 项目 | 数量 |
|---|---|
| record slots / present / missing | 80 / 65 / 15 |
| unit slots / present-record units / scored | 76 / 63 / 63 |
| unsupported units | 13 `unsupported_no_present_record` |
| animals / strata | 17 / 8 |
| states / ready | 230 / 230 |
| target pairs h1 / h2 | 165 / 100 |
| source pairs（各 fold 累计） h1 / h2 | 1239 / 757 |
| h1/h2 scored units | 63 / 63 |
| T1/T2 outer fits | 63/63 ok / 63/63 ok |

## 22. 主要结果（17 animal 等权；负值 = 前项 loss 更低）

**h1（一步）**

| 量 | 均值 | 中位 | 负/正动物 |
|---|---:|---:|---:|
| T1 loss | 1.28614 | 0.81762 | — |
| persistence loss | 1.74033 | 0.89980 | — |
| source-target-mean loss | 1.54408 | 0.89791 | — |
| T1 − persistence | −0.45419 | −0.02869 | 9 / 8 |
| T1 − source mean | −0.25794 | −0.15130 | 15 / 2 |

**h2（两步，同一 paired mask）**

| 量 | 均值 | 中位 | 负/正动物 |
|---|---:|---:|---:|
| direct T2 loss | 1.77368 | 0.78115 | — |
| T1² rollout loss | 1.47109 | 0.76567 | — |
| persistence loss | 2.01541 | 1.14924 | — |
| source-target-mean loss | 1.63755 | 0.78876 | — |
| T2 − persistence | −0.24172 | +0.10848 | 8 / 9 |
| T2 − source mean | +0.13614 | −0.07197 | 9 / 8 |
| rollout − persistence | −0.54432 | +0.08092 | 8 / 9 |
| rollout − source mean | −0.16646 | −0.07830 | 10 / 7 |
| rollout − T2 | −0.30260 | −0.05151 | 11 / 6 |

loss 是三个 source-standardized state component 的平均 MSE；绝对值不与旧 ψ_F 对照。

## 23. 解释（按冻结分支；animal-equal mean 为主）

1. **h1 正式报告为有限跨动物一步递推预测效用。** T1 的 animal-equal mean 同时低于 persistence（`1.286` vs `1.740`）和 source-target-mean（`1.544`）；对 source mean 为 15/17 动物更低，对 persistence 为 9/17 更低、median `−0.029`。后者是动物异质性与尾部不对称，不是反证，也不构成新的多数/median veto。不能据此升级为稳健 population 或因果 control law。
2. **direct T2 未满足两步双基线条件。** T2 均值低于 persistence（`−0.242`），但高于 source mean（`+0.136`）；在同一 paired h2 mask 上未同时超过两个 baseline。因此不报告 direct affine 两步模型的可迁移性。
3. **T1² 正式报告为有限跨动物两步递推预测效用。** T1² 的 animal-equal mean 同时低于 persistence（`−0.544`）和 source mean（`−0.166`）；8/17 与 10/17 动物为负、对 persistence 的 median 为正，说明异质性与尾部不对称，不推翻预定 mean 结果。仍不能称稳健 population 或因果动力学。
4. **T1² 低于 direct T2 不证明真实 composition 失败。** T1² 比 direct T2 均值低 `0.303`（11/17 为负）；这可能来自有限估计、regularization，以及两 horizon 的不同样本量（target 165 vs 100、source 1239 vs 757）。本卡没有验证 `T2≈T1²` 的算子恒等式，因此正确表述是“递推在该任务有用；精确组合规律/Markov/控制律未确立”，而不是把差异判为 affine family 失败。
5. **h1/h2 分开判读。** 没有全动物/全 strata PASS；不因单个 animal 或 median 否决 mean；也不把 mean 优势升级为 memory、控制律或 online forecast。

## 24. 限制

- 只有 65 条 present traces；每条 3–6 个 state、h2 每 trace 1–4 个 pair；source transitions 稀疏，17 animals 但每层可用记录有限。
- 同一处理后信号、nominal 60 s 几何；无 measured input timing、target calibration、time-block 外推或新 acquisition。
- mean 与 median/负动物计数方向不同，按实际数值报告为异质性/尾部不对称；未另做逐只删动物的汇总均值敏感性分析，也未按 outcome 筛样本。
- 无 p 值、CI、等效性检验或新验收门槛。未检验 `T2≈T1²` 的算子恒等式；本卡结果不构成一般 Markovity 或 control law 的证据。

## 25. 卡 3 文件与验证

- `card3_results.json` sha256 `089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380`；`card3_receipt.json` 绑定同一输出。
- `card3_state_cache.json` sha256 `45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a`（230 states，含每 state cached-RMS 核对）。
- `card3_smoke_results.json` / `card3_smoke_receipt.json` — 真实 state+normalizer+inner CV+两步预测接线证明，不是科学结果。
- 卡 3 绑定 `card1_results.json` sha256 `730a7f5d159487566fe4b53b82f4f875b0e3e83990939ddfea87ea668cf356bd`；receipt `03f37634…`；协议 `dadc2f22…`。
- 独立 QR replay：126/126 outer fits 匹配，max β `4.16e−15`、prediction `5.66e−15`、episode loss `1.24e−14`，rollout 公式差 `8.88e−16`；40/40 pins、权重和偏差见上。
- 14 个单元测试通过（新增 3 个 Card 3 edge：distinct-block/record normalization+ddof0、非零常数 zero-variance unsupported、affine transpose/no-double-normalization rollout）。

# 整轮闭环：hypothesis → result → update

- **卡 1（估计器）**：在同 target/common-ridge 下出现小幅组平均 H 增量（`ΔH` 均值 `−2.17e−4`），但 λ 边界密集，稳定性/独立泛化有限；旧 OLS primary 不变。**更新：** finite estimator 是竞争解释，不能把 H 增量当作稳健 memory。
- **卡 2（C 表示）**：两个固定 C 帧内 harmonic 特征没有改善同一 ψ_F loss，也没有使 H 增量更负；`interaction` 均值 `+2.83e−4`。**更新：** “scalar C 压缩使 H 看起来像补偿”的候选被削弱；不声称 C-state 完整或 H 无信息。
- **卡 3（新 state task）**：h1 T1 与 h2 T1² 的 animal-equal mean 均优于各自 persistence 与 source-target-mean，显示有限跨动物一步/两步递推预测效用；direct T2 未同时超过两个 h2 baseline。动物方向异质、median 与 mean 不同不推翻预定 mean 结果，但不能升级为稳健 population/因果控制律；精确 composition/Markov 未确立。**更新：** 下一轮主线应基于这个低阶 observable predictor，而不是继续旧 ψ_F 的两个 harmonic 特征扩展。
- 三卡都是同 cohort 的 exploratory 诊断，前两卡的正/负结果均保留；没有统一 PASS，也没有按结果继续搜索频率/窗口/λ 的新菜单。
- **剩余问题（未执行）：** 下一轮应基于卡 3 的低阶 observable predictor，优先区分真实时间更新与稳定个体/记录特征加噪声去噪；这不要求 raw movie 或新队列才能开始，但本轮不启动第 4 卡或新菜单。

**最终状态：completed。** 三卡数值 artifact 与 protocol SHA 均未因文档/测试收尾而改变；review 1/2/3 见 [card1.json](review/card1.json)、[card2.json](review/card2.json)、[card3.json](review/card3.json)，card 3 独立 reference 见 [card3_reference.json](review/card3_reference.json)。
