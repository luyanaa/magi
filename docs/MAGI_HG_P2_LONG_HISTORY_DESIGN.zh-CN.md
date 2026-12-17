# MAGI-HG P2-Long-History 设计稿（预冻结）

> 性质：P2 系列中“长历史/多尺度自历史 + 递归低秩因子基线”对冻结 P2-Cosmoothing 共享潜态对照的只读复核研究。固定几何、固定留出单元、固定原点；只新增本任务文件，不修改冻结归档；`scored=false`，`promotion="none"`。协议：`results/magi_hg/p2_long_history_protocol.json`；实现：`experiments/magi_hg_round/p2_long_history.py`；结果：`docs/MAGI_HG_P2_LONG_HISTORY_RESULTS.zh-CN.md`。

## 1. 问题

P2-Cosmoothing 在 7 只小鼠 bin250 上报告：K=4 Poisson PLDS 掩码留出单元预测 `C3` 优于单尺度 EWMA(`C1`)与 4 滞后自历史 GLM(`C2`)；Wave1 静态因子(`C5`)与跨单元滞后因子 GLM(`C6`)也弱于 `C3`。需要检验：`C3` 的相对优势是否可由**更长/多尺度的单单元自身历史**或**确定性的递归低秩因子预测**解释？若一个预先冻结的基线族（含每单元事后取最小的 oracle 包络）仍不能缩小与 `C3` 的差距，则共享潜态的增量预测信息在固定几何上仍成立；若长历史族达到或超过 `C3`，则 `C3` 优势被解释为历史/低秩因子效应，应归档为阴性结果。

## 2. 数据、几何与冻结参照

- 动物（7 只，同一批动物、不同端点，非独立队列复现）：`CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048`。
- bin250：`dt=0.25 s`，拟合窗 440 bins（110 s），评估窗 280 bins（70 s），总 720 bins；`horizon=8 bins`（2 s），主端点 1 s = 前 4 bins；`N_GRID=200`（末格 `>=200` 为尾事件），`MC_DRAWS=256`，MC 种子 `90601+oi*7919`（仅用于归档 `C3` 参照，新臂无 MC）。
- 留出单元：与 P2/Wave1 完全相同的 12 个 `heldout`（`numpy default_rng(4242).permutation(n_units)[:12]`）；原点 `origins_r0_abs` 与 P2 cell 完全相同：`480,484,...,668`（48 个，间隔 4 bins）。
- 归档参照臂：`C0` 拟合窗均值，`C1` 单尺度 EWMA（半衰期网格 100–2000 ms），`C2` H4 直接多步 GLM（4 滞后），`C3` 掩码逐留出单元 Poisson PLDS(k=4) 滤波预测，`C4` 全数据潜在滤波，`C5/C6` Wave1 静态因子/跨单元滞后因子 GLM。所有参照风险逐位读取自冻结 cell：
  - `results/magi_hg/p2_cosmoothing_protocol.json` 与 `p2_cosmoothing_real_cells/{animal}_bin250_cell.json`（`C0..C4` 的 `risk_1s_per_heldout_unit` / `risk_2s_per_heldout_unit`）；
  - `results/magi_hg/wave1_protocol.json` 与 `wave1_cross_history_cells/{animal}_cross_history_cell.json`（`risk1_C5_per_unit` / `risk1_C6_per_unit`）。
- 参照 SHA 全部写入冻结协议 `reference_artifacts`；单元格运行前复核 P2 与 Wave1 cell SHA、留出集合与原点逐位一致，并复核 P2 `C3` 与 Wave1 `risk1_C3_ref_per_unit` 逐位一致。
- 计数面板通过 `p2.load_real_assets(animal,"bin250")` 只读加载，其内部校验 PLDS 拟合归档、拟合/评估计数归档 SHA。

## 3. 预冻结基线模型族（6 个新臂）

记号：`Yfit` 为 (440, n) 拟合窗计数；`hist_full = vstack([Yfit, Yev])` 为 (720, n) 历史面板；`Xown_L(panel)[t,i,l]=log1p(y_i(t-(l+1)))`，前 `l` 行零填充（与冻结 `mach.build_history_features` 相同）；`logdt=log(dt)`。所有 Poisson 岭回归均复用冻结 `mach.fit_poisson_ridge`（对数链接、Newton、截距不惩罚、offset=`logdt`）；非特殊说明岭系数固定 `GLM_RIDGE=1.0`。预测 NLL 使用 v3 截断语义（`n_grid=200` 末格为尾概率 `P(N>=200)`，`mu=dt*exp(clip(eta,-30,30))`），线性多步臂复用冻结 `mach.direct_multistep_nll`，递归因子臂与 Wave1 同式 `poisson_nll_capped` 实现。

### 3.1 单单元长历史/多尺度臂

1. **`L1_EWMA_long`**：因果 EWMA，每单元半衰期在扩展网格
   `{0.1,0.25,0.5,1,2,4,8,16,32} s`（9 个；前 5 个等于冻结 `HALFLIFE_GRID_MS`）上按拟合窗一步预测对数似然选择（公式与 `mach.ewma_select_halflife` 相同：`mubar=Yfit.mean(0)`，`s=mubar`，`s=alpha*y[t-1]+(1-alpha)*s`，`pred=mubar+(s-mubar)*(1-alpha)`，`ll += y[t]*log(max(pred,1e-12))-pred-gammaln(y[t]+1)`，严格 `>` 才更新，网格升序；`alpha=1-0.5**(1/hl_bins)`，`hl_bins=(hl_ms/1000)/dt`）。评分复用冻结 `p2._ewma_predict_nll_safe`（含 power-space 溢出条目的 log-space 精确修补），对 `hist_full` 计算 `S=ewma_states(hist_full, alpha, mubar)`，在原点 `r0` 用 `S[r0-1]` 预测 `r0..r0+H-1`。
   - 验证子检查 `G-REPRO`：同一选择器仅用冻结 5 点网格重算 `alpha/halflife` 并与归档 `c1_fit` 比较；同一评分路径重算 `C1` 留出单元 1s 风险并与归档 P2 `C1` 比较。
2. **`L2_H4L16`**：冻结 H4/C2 的直接多步岭 Poisson 扩展至 `lags=16 bins`（4 s）；每留出单元 j、每个 `h=0..7` 在拟合行 `t=0..T-h-1`（零填充与 C2 完全一致）、目标 `y_j(t+h)` 上拟合并用 `offset=logdt`、`ridge=1.0`；评分用 `hist_full` 的 `Xown_16[r0]`。核对子检查 `G-REPRO`：以同实现 `lags=4` 重拟合并重算留出风险，与归档 P2 `C2` 比较。
3. **`L3_H4L32`**：同上，`lags=32 bins`（8 s）。
4. **`L4_MSGLM`**：多尺度自身历史 GLM，特征维度 8：`[Xown_4(panel)[t,j,0..3] | anom_h(t,j), h in {0.5,2,8,32}s]`，其中
   `anom_h(t,j) = log((S_h(t-1,j)+0.5)/(mubar_j+0.5))`，`S_h` 为固定半衰期 `h`、初值 `mubar` 的因果 EWMA 状态序列；`t=0` 时用 `S_h(-1)=mubar`（anomaly=0）。拟合：仅在 `Yfit` 上计算上述特征，每留出单元 j、每个 `h` 在行 `t=0..T-h-1` 拟合目标 `y_j(t+h)`，`ridge=1.0`、`offset=logdt`；评分：在 `hist_full` 上用同一 `mubar` 与半衰期重算特征，在原点 `r0` 取 `t=r0` 的 8 维特征。

### 3.2 递归低秩因子臂（无共享潜态滤波/MC）

统一：在 `Yfit` 的居中 `log1p` 计数上做 rank-4 PCA（复用 `wave1.fit_pca_basis`：`mu` (n,), `B` (n,4)），全历史因子 `F(t)=x(t)@B`；对留出单元 j 采用与 Wave1 C5/C6 完全相同的 exact leave-one-out 因子序列
`F_loo_j(t)=F(t)-x_j(t)*B_j`（`x_j(t)=log1p(y_j(t))-mu_j`）。在拟合窗 LOO 因子序列上拟合确定性高斯 VAR 递归（截距不惩罚、系数岭 `VAR_RIDGE=1e-6`）：

- **`R1_RLF_AR1`**：VAR(1)：`F_s = c + F_{s-1} B_1 + eps`，拟合行 `s=1..T-1`（即目标索引 1..439）；从原点前历史 `F_{t-1}` 递归 `h+1` 步得到 `Fhat_{t+h}`。
- **`R2_RLF_AR4`**：VAR(4)：`F_s = c + sum_{l=1..4} F_{s-l} B_l + eps`，拟合行 `s=4..T-1`；从 `[F_{t-1},F_{t-2},F_{t-3},F_{t-4}]` 递归 `h+1` 步得到 `Fhat_{t+h}`。

解码器：每留出单元 j、每 `h` 用特征 `[Xown_4[t,j] | Fhat_{t+h}]`（8 维）岭 Poisson 回归预测 `y_j(t+h)`；训练行 `t=p_lag..T-h-1`（`p_lag=1` 或 `4`，避免缺少 VAR 初始历史）；岭系数用与 Wave1 C5/C6 相同的前后两半内层 CV 在 `RIDGE_GRID=(1,10,100)` 选择（半区 NLL `mu - y*eta` 最小，平局取先出现者），再用全训练行最终拟合。评分：在 `hist_full` 上重算 `F_loo_j`，从原点前 `p_lag` 个因子快照递归 `h+1` 步，取 `Xown_4[r0,j]` 与预测因子拼成特征；直接多步 Poisson NLL（无预测分布 MC、无过程噪声积分）。PCA 基由拟合窗全单元计数估计（与 Wave1 C5/C6 同一披露：共享表示估计含留出单元的拟合窗计数；LOO 只移除其在因子序列中的线性贡献）。

## 4. 端点与统计口径

对每个新臂 `A`、动物 `a`，令 `risk1_A(u)` 为留出单元 `u` 在 48 原点、前 4 bins 上的平均预测 NLL（nats/bin）；`risk2_A(u)` 为前 8 bins 平均。归档参照逐单元风险来自冻结 P2/Wave1 cell。

- 逐动物主端点：`E_arm(a) = mean_{u in 12 heldout} (risk1_A(u) - risk1_C3(u))`；正值表示 `A` 比 `C3` 差，负值表示 `A` 更好。逐单元差异中位数与均值同时记录，主统计量是 12 个留出单元均值。
- 家族包络（oracle 上界诊断）：`env(u)=min_{A in {L1..L4,R1,R2}} risk1_A(u)`，`E_env(a)=mean_u (env(u)-risk1_C3(u))`；另记 `env_arm(u)` 与逐单元结果。该包络按留出单元事后取最小，不是可部署模型，仅用于“整个预冻结基线族是否仍无法追上 C3”的保守检验；同时报告各单臂非 oracle 结果，避免只依赖包络。
- 次要参照：`E_arm_vs_C2(a)`, `E_arm_vs_C1(a)`, `E_arm_vs_C5(a)`, `E_arm_vs_C6(a)`（同式，`risk1_A - risk1_ref`）；2s 端点 `E_arm_vs_C3_2s(a)` 与 2s 包络；逐 lag 平均 NLL 曲线；各臂相对拟合窗基线改善。
- 队列汇总：7 只动物上逐动物端点值取中位数、均值、正/负动物数、min/max、exact 单侧 Wilcoxon 符号秩检验 p 值（对 `E` 正值检验），并保留逐动物表。参照 `CEILING=2e-4` nats/bin（与 Wave1 一致）。
- 预冻结判读分支（主端点 `E_env`，7 动物队列）：
  - `latent_survives_long_history`：`median_a E_env(a) >= +2e-4` 且 `>=5/7` 动物 `E_env(a)>0`；
  - `long_history_family_outperforms_c3`：`median_a E_env(a) <= -2e-4` 且 `>=5/7` 动物 `E_env(a)<0`；
  - `mixed_or_inconclusive`：其余情况。
  单臂描述标签（不作主分支）：`outperforms_c3`（队列 median `E_arm <= -2e-4` 且 `>=5/7` 负）、`closes_c3_gap`（队列 median `E_arm <= +2e-4`）、`c3_better_by_margin`（队列 median `E_arm >= +2e-4` 且 `>=5/7` 正）、否则 `mixed`。所有分支仅研究性描述，`scored=false`，`promotion="none"`。

## 5. 门禁

- **G-PROTO**：协议 SHA 在每个 cell / aggregate / validate 重算并匹配冻结常量；schema、动物、几何、`scored=false`、`promotion="none"`、`execution_revisions=[]` 校验。
- **G-DATA**：`p2.load_real_assets` 内部 SHA 校验；协议 `reference_artifacts` 全部路径 SHA 复核；P2 cell 与 Wave1 cell 的留出集合、48 原点逐位一致；P2/Wave1 `C3` 参照逐位一致。
- **G-REF**：参照 `C0..C6` 每动物 12 个留出单元风险数组形状/有限性/留出索引一致；P2 `C3` 与 Wave1 `risk1_C3_ref_per_unit` max abs diff 为 0。
- **G-REPRO**：`L1_EWMA_long` 选择器在冻结 5 点网格上的 `alpha/halflife` 与归档 `c1_fit` 最大差 `<=1e-12`，重算 C1 留出风险与归档 P2 `C1` 最大差 `<=1e-12`；同实现 `lags=4` 的 H4 拟合/评分与归档 P2 `C2` 最大差 `<=1e-12`。
- **G-FIN**：6 个新臂所有预测 NLL/拟合参数有限；记录各臂 Newton `converged=False` 计数（不以此单独拒绝，但全部披露）。
- **G-CAUSAL**：对每个新臂取原点索引 `[0,24,47]`，将面板在 `r0` 及之后计数替换为 `(y*5+13)%997`，在扰动面板上重算特征/预测、对**原始**目标观测计算 NLL，与未扰动基线 NLL 比较；要求全部最大绝对差 `==0.0`（逐位因果不变）。原点到 `r0-1` 的特征与预测只依赖 `r0` 之前计数；拟合仅用 `Yfit`。
- 归档与提交：新 cell/score/validation JSON 允许提交；新实验**不写、不提交 `.npz`**；不修改任何冻结文件、不重跑冻结协议脚本、不修改既有 cell 归档。

## 6. 输出文件与实现

- 协议：`results/magi_hg/p2_long_history_protocol.json`（由 `scripts/magi_hg_p2_long_history_freeze_protocol.py` 冻结；本设计稿 SHA 写入协议）。
- Runner：`experiments/magi_hg_round/p2_long_history.py`，CLI：`check`、`animal-cell <animal>`、`aggregate`、`validate`。
- Cell：`results/magi_hg/p2_long_history_cells/{animal}_long_history_cell.json`（7 个；含逐单元 risk1/risk2、逐 lag/原点均值、拟合元数据、参照风险、读数值、门禁结果）。
- 汇总：`results/magi_hg/p2_long_history_score.json`；复核：`results/magi_hg/p2_long_history_validation.json`。
- 结果稿：`docs/MAGI_HG_P2_LONG_HISTORY_RESULTS.zh-CN.md`（头部含协议 SHA、设计稿、脚本、协议/cell/score/validation 路径与结果表）。

## 7. 非目标与披露

- 不重跑 bin50、不做潜维扫描、不做 H5N/潜态+历史嵌套、不做仿真校准、不做跨动物池化、不做模型推广或选择。
- 同一批 7 只动物的不同端点；不宣称独立队列复现。
- P2/Wave1 参照为归档值，不重新运行其 MC/EM；新臂确定性精确 NLL/岭回归；C3 参照的 MC 预测分布来自冻结 P2 cell（`N_GRID=200, 256 draws`）。
- `E_env` 是每留出单元事后取最小的 oracle 包络，存在选择乐观偏差；单臂队列中位/符号检验同时报告。
- 长历史半衰期扩展至 32 s，但拟合窗 110 s 只覆盖约 3.4 个最长半衰期；长滞后 32 bins=8 s；两者对慢漂移的覆盖有限，结论限定在本冻结网格与几何。
- 递归因子臂为确定性均值 VAR 递归 + 直接岭 Poisson 解码，不等同于随机 PLDS 滤波或完整贝叶斯因子预测分布；其阴性不能排除其他随机低秩因子模型。
