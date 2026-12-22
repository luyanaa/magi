# MAGI-HG 解析联合矩、条件发射辨识与 P1 准入设计（AMEI v1）

## 0. 目的、边界与历史错误

本设计接续 `docs/MAGI_HG_STOCHASTIC_TAIL_COVARIANCE_AUDIT_DESIGN.zh-CN.md`（STCA v1），只做四件事：

1. **只增不改地审计并修正 P1-NB 的 NB 下尾 CDF / 随机化 PIT 公式缺陷**，保留 STCA v1 冻结结果、原始错误 PIT 数值与裁剪证据。
2. **P0-1**：实现解析联合矩参考核心（J0/J1/J2/J3），以解析矩而非更大 MC 作为高精度参照。
3. **P0-2**：实现发射族 × NB 离散度的严格因子消融 E0–E5、`r_min` 下界扫描、仅训练/验证选择、滞后一阶相关与 H 步累积协方差，并把条件评分与自由生成严格分层。
4. **P1 准入闸门**：只有 P0-1、P0-2、P0-3（修正后 P1-NB 审计）全部通过，且固定参数 Softplus-NB 状态空间模型满足边际预测、解析联合矩、自主长程生成、参数可辨识四项验收后，才允许开始 P1 拟合。本轮先冻结准入协议；若 P0 结果不满足，P1 明确记为 HOLD，不把条件模型冒充生成模型。

所有动物仍是同一批历史小鼠，跨 endpoint / 维度并不独立：

`"All six animals are the same historical mice across endpoints/dimensions; this is not independent cohort replication."`

真实六鼠联合漂移拟合继续禁止：所有新 JSON 必须保持 `real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`。不得静默修改 Bridge v1、NRC v1、旧 P0 产物、STCA v1 冻结协议/设计/评分/验证或任何旧 FAIL 状态。新输出全部写入新的 `results/magi_hg/amei_v1_*.json`。所有浮点必须有限；拒绝 NaN/Inf。

### 0.1 已证实的 NB CDF / PIT 缺陷

参数化：`Y | λ ~ NB(r, mean=λ)`，`p = r/(r+λ)`，PMF 为 `Γ(y+r)/(Γ(r)Γ(y+1)) p^r (1-p)^y`。STCA v1 的 `nb_logpmf` 与 SciPy 一致到机器精度；缺陷只在下尾 CDF 路径：

- 错误公式（`stca_v1_nb.py`，`nb_mixture_predictive_stca` 与 `nb_pit_stats_stca`）：
  `CDF_prev(y) = betainc(r, y, λ/(λ+r))`（补参数误用）。
- 正确公式：
  `CDF_prev(y) = P(Y ≤ y-1) = I_{r/(r+λ)}(r, y) = betainc(r, y, r/(r+λ))`（`y>0`；`y=0` 时为 0）。
- 随机化 PIT：`U* = CDF_prev(y) + U·p(y)`，`U ~ Uniform(0,1)` 独立确定种子；**任何合法值在裁剪前必须满足 `0 ≤ U* ≤ 1`**。

STCA v1 归档 P1-NB 的 `pit_raw_max` 在四个面板为 1.006997、1.064374、1.070442、1.058896，`pit_clipped_count` 分别为 6、225、307、306；错误公式与 `np.clip` 掩盖了合法性破坏。AMEI v1 必须并排保存“历史错误公式 + 原始裁剪统计”与“修正公式 + 未裁剪合法性统计”，并独立用 SciPy `nbinom.cdf`、Beta 函数公式、高精度 mpmath 求和三方互验。

## 1. 解析联合矩参考核心（P0-1）

### 1.1 记号

Bridge 预测滤波给出每个起点与视野的 latent Gaussian 均值、协方差 `P_h` 及解码器 `W,b`；观测线性预测：
`η_{h,i} = b_i + W_i^T m_h`，
`u_{h,i} ~ N(0, v_{h,i})`，跨时/跨神经元协方差由滤波协方差传播 `P_{h,k}` 决定：
`K_{(h,i),(k,j)} = sqrt(s_i s_j) · W_i^T P_{h,k} W_j`。

S2：`lm = log(dt)+η`，`v_eff=v`，`s=1`。
S3：`lm = log(dt)+η - 0.5(s-1)v`，`v_eff=s·v`，`K` 按 `sqrt(s_i s_j)` 缩放。

令潜在强度 `λ` 的边际均值 `μ`、二阶矩 `m2=E[λ²]`、跨单元协方差 `C^λ_{ab}=Cov(λ_a,λ_b)`。则计数联合矩：

- 对角（同单元）：`Var(Y_a)=C^λ_{aa}+E[λ_a]+m2_a/r_a`（Poisson 取 `1/r=0`）。
- 非对角：`Cov(Y_a,Y_b)=C^λ_{ab}`。
- H 步累积：`Cov(N_i,N_j)=Σ_{h=1}^H Σ_{k=1}^H Cov(Y_{h,i},Y_{k,j})`；均值 `E[N_i]=Σ_h μ_{h,i}`。

### 1.2 四个参考级别

- **J0 MC2048**：冻结的 `run_joint_sim_stca` 风格 Monte Carlo（2048 draws）作为历史基线，只作对照，不当作高精度真值。
- **J1 解析 PLN（Exp-Poisson）**：`μ_a=exp(lm_a+0.5 v_a)`；`Cov(Y_a,Y_b)=δ_{ab}μ_a + μ_a μ_b expm1(K_ab)`。该式对任意线性投影高斯隐变量精确；必须与 J0 在 MC 误差内一致，并验证 `Cov(N_i,N_j)` 直接求和等式。
- **J2 二维自适应积分（Softplus-Poisson / Softplus-NB）**：
  - `λ=dt·softplus(a+u)`，截距 `a` 由条件均值匹配 `E[λ]=μ_E0=dt·exp(η+0.5v)` 求出（记录匹配误差与夹取次数）。
  - 一维 GH 求 `E[λ]`、`E[λ²]`（对角 NB 附加项）；相关二元高斯 `(u_a,u_b)` 用二维 Gauss-Hermite 张量积求 `E[λ_a λ_b]`，结合相关矩阵 `ρ=K_ab/sqrt(v_a v_b)`。
  - 主阶数 q=24/32，校验阶数 q=48/64，并与 SciPy `integrate.dblquad` 在代表点上互验；记录相对收敛误差。使用张量积向量化，避免把 Softplus 线性化。
- **J3 重要性采样（稀有尾参照）**：对 `P(Y≥k)` 及双单元 `P(Y_a≥k_a,Y_b≥k_b)` 采用高斯指数倾斜提议分布，计算自归一化权重、ESS、标准误与 95% 区间；与 J2/自适应积分互验，专用于稀有尾交叉检查。

### 1.3 验收

- J1 与归档 STCA P0-C MC2048 的 S_cond/S_pooled/T_cond 相对差异在预注册 MC 容差内；解析分解 `S_pooled=S_cond+C_mu` 精确。
- J2 阶数收敛误差、dblquad 互验误差、对称性、半正定性（容许 `-1e-8` 数值下界）全部通过；Softplus 均值匹配误差 ≤1e-8。
- J3 与参考尾概率在 3 SE 内一致，ESS 不低于预注册阈值。
- 真实数据比较覆盖所有 6 只动物（J1），Softplus 二维矩至少在优先级动物 `CSH_ZAD_029`、`KS094` 上完成；所有输出记录 `no_mc2048_truth` 声明。

## 2. 条件发射 × 离散度因子消融（P0-2）

### 2.1 模型定义

统一在 S2 基准臂的 Bridge 解码/隐高斯场上做**条件预测分布**评分；所有模型匹配同一条件均值 `μ_E0=dt·exp(η+0.5v)`，不利用测试 Fano 选择任何参数。

- **E0 Exp-Poisson**：`λ=dt exp(η+proj)`，`Y|λ~Poisson(λ)`（当前 Bridge 发射族）。
- **E1 Softplus-Poisson**：`λ=dt softplus(a+proj)`，`a` 由逐单元均值匹配求解，`Y|λ~Poisson(λ)`。
- **E2 Exp-NB（训练估计离散度）**：与 E0 同均值；每个 animal×probe 的 `r_i` 仅在训练窗口 `S3_TRAIN_ORIGINS` × `S3_TRAIN_HORIZON` 上通过混合 NB 对数似然一维极大化估计，边界命中显式记录，评估与自由生成冻结该 `r_i`。
- **E3 Softplus-NB（训练估计离散度）**：与 E1 同均值；逐 probe 的 `r_i` 同样仅在训练窗口 MLE，截距用训练场独立求均值匹配。
- **E4 mean-matched NB（`r_min` 下界扫描）**：与 E0 同条件均值，逐单元同一组候选中固定 `r=r_min`；候选预注册为 `r_min ∈ {0.001, 0.01, 0.05, 0.1, 0.5, 1}`。扫描表报告每个候选的训练与评估条件指标；代表 `r_min` 仅由训练窗口混合 NLL 选择，禁止用测试 Fano/KS 选择。
- **E5 Softplus-NB（`r_min` 下界扫描）**：与 E1 同均值，`r=r_min` 候选同上，代表值同样仅由训练 NLL 选择。

`r_min` 选择规则：对每个候选值，在训练窗口计算每个 animal×probe 的混合 NB 预测 NLL，按预注册等权平均（动物×probe 等权，不按样本量加权）汇总；选择训练平均 NLL 最小者，逐候选值与选择结果全部写入工件。测试窗口只用于报告。

### 2.2 条件评分指标

所有模型报告：混合预测平均 NLL（总体、H4/H8、逐 horizon/逐 probe）、尾概率阈值 `{10,20,50,100,200}` 的预测 vs 经验尾频、修正 CDF 下的随机化 PIT（原始合法性、均值、方差、KS、裁剪前计数；不允许靠裁剪合法）、条件均值匹配误差、H 步累积协方差（`S_cond`、`C_mu`、`S_pooled` 与经验协方差比较，含相对 Frobenius/trace ratio）、逐 probe 滞后一阶相关（经验 vs 模型解析相关），以及累积协方差矩阵对称/PSD 检查。Softplus 族的二阶矩由 P0-1 的 J2 核提供；改变 `r_min` 只改变对角 NB 项 `Eλ+Eλ²/r`，因此可复用无离散度潜在交叉协方差并在闭合式中更新。

### 2.3 自由生成分层

自由生成**只对固定参数、起点无关的平稳模型**执行：E0/E1/E2/E3，以及 E4/E5 在训练选出的代表 `r_min` 上。使用平稳 latent 转移 `A,Q,P_inf`、平稳均值匹配截距/每个 animal×probe 固定 `r_i`，进行 16 条独立轨迹、每条 280 步，种子与条件评分种子前缀严格分离。比较对象为训练窗口之后、未被训练使用的连续 280 bin（bin 440..719）经验序列；仅用于评估，不参与参数选择。报告逐 probe 均值/方差相对误差、尾频、lag-1 自相关、90% 中心区间覆盖与 clip 计数。禁止把 E4/E5 的逐单元条件 `r` 解释为生成模型参数；逐单元截距也没有进入自由生成。

### 2.4 验收

`FACT-COMPLETE`（六模型与全部候选齐全）、`FACT-FINITE`（有限、PIT 原始合法）、`FACT-MATCH`（均值匹配）、`FACT-IDENT`（对称/PSD/分解恒等式/边界审计）、`FACT-SELECT`（训练选择记录且无测试 Fano 选择字段）、`FACT-LAYER`（条件与自由生成字段、种子、参数分离）全部通过；结果优劣不预设赢家，不能用条件评分冒充生成模型。

## 3. P0-3：修正后 P1-NB 审计

1. 独立数值单元验证：`r ∈ {0.05,0.1,1,10,100}` 与多组 `λ,y`；三方比较 SciPy `nbinom.cdf`、Beta 公式、高精度 mpmath 求和；验证 `F(y)-F(y-1)=p(y)`、`P(Y≥y)=1-F(y-1)`、随机化 PIT 在裁剪前落在 `[0,1]`。
2. 重算 P1-NB：在保持 STCA v1 原评分 JSON 字节不变的前提下，重跑确定性 P1-NB 拟合与预测，使用相同 `U` 种子与修正 CDF，记录修正 PIT；若所有原始 PIT 合法则 `pit_clipped_count=0`。
3. 历史错误对照：新工件显式复制归档的原始 P1-NB PIT 数值与裁剪计数、错误公式定义、差异摘要；不删除、不改写、不“修正”旧分数文件。
4. 验收：`NB-UNIT`（三方数值、恒等式、合法性）、`NB-PIT`（修正后 raw PIT 全部合法、PIT KS/均值/方差报告）、`NB-PRESERVE`（旧文件 SHA 与旧值逐字段相同）。

## 4. P1 Softplus-NB 状态空间模型准入

目标模型（仅当上述闸门全部通过才允许进入）：
`z_{t+1}=A z_t + ε_t`，`λ_{t,i}=dt·softplus(c_i^T z_t+b_i)`，`Y_{t,i}|z_t ~ NB(λ_{t,i}, r_i)`，`r_i` 仅在训练数据估计并在测试起点冻结。不得用旧 P1 拟合函数作为独立正确性参照。

准入四项全部通过方可启动：
1. 边际预测（混合 NLL/尾/PIT，修正 CDF）；
2. 解析联合矩（P0-1 J2 对累计/跨时协方差、lag-1 相关）；
3. 自主长程生成（固定参数自由生成指标、尾与协方差，不能用条件场替代）；
4. 参数可辨识（训练/验证剖面、`r` 边界、`A/Q/b` 敏感性）。

本轮若 P0 任一闸门失败，P1 状态记为 `HOLD`，只输出准入检查表与失败原因，不执行新 P1 拟合。所有新 JSON 顶层保持冻结声明、设计/协议 SHA、`all_finite`、`frozen_checks`，采用原子写入。

## 5. P1-FREEGEN 失败诊断结论（只读复核）

针对 `results/magi_hg/amei_v1_p1.json` 中 `P1-FREEGEN=false` 的 `UCLA034`、`ZM_2241`、`CSH_ZAD_029`，在不修改冻结 P1 参数、阈值与历史产物的前提下完成只读复核。结论：**失败是固定参数 Softplus-NB 平稳状态空间模型的真实规格局限，不是实现缺陷；未发现需要修复的代码错误。** `P1-FREEGEN` 保持 `false`，顶层 P1 状态保持 `HOLD`，不启动真实面板联合拟合或评分，`promotion` 保持 `none`，不放宽 `freegen_lag1_abs_max=0.25`。

### 5.1 公式、模拟器与固定参数核验

- `_stationary_k4` 的平稳滞后协方差形式为 `Cov(z_h,z_k) -> C Cov(z_h,z_k) C^T`。独立 latent Monte Carlo 与 `softplus_core` 的 lag-1 理论值最大绝对差不超过 `4e-4`；独立 `dblquad`/高阶 GH 与 `temporal_cond_cov` 的跨时协方差互验误差约为 `1e-8`。
- 固定参数的拟蒙特卡洛自由生成 lag-1 与同一平稳 Softplus-NB 理论值一致：六只动物的逐 probe 平均绝对差为 `0.01–0.018`，最大绝对差不超过 `0.045`。因此模拟器、协方差传播与 lag-1 公式没有转置、方向或索引错误。
- Bridge 只读重建参数自洽：`Q_calc` 与 `Q_raw` 的最大差为 `4.4e-16`（实际未触发 floor），`Q_calc` 与 `Pinf` 均正定（最小特征值分别约为 `0.094–0.400`、`0.240–0.514`）；Lyapunov 残差 `A Pinf A^T + Q_calc - Pinf` 约为 `1e-16`；`A` 的谱半径为 `0.713–0.949`；归档解码器的 `plugin_W/plugin_a` 复现误差不超过 `1.6e-8`，且 `m6_plds` 的转移方向确认为 `z_{t+1}=A z_t + ε_t`。

### 5.2 六只动物的 lag-1 证据

下表各列为 12 个 probe 上的平均绝对 lag-1 差（B.PROBES 顺序），测试窗口为 bin 440..719，训练窗口为 bin 0..439：

| 动物 | P1-FREEGEN | 正式 `lag1_abs_mean` | 理论 Softplus-NB vs 测试 | 理论 Softplus-NB vs 训练 | 同 A/Q/C 的 exp-link 诊断 vs 测试 |
|---|---:|---:|---:|---:|---:|
| UCLA034 | false | 0.310 | 0.311 | 0.322 | 0.141 |
| ZFM-02373 | true | 0.218 | 0.217 | 0.180 | 0.117 |
| ZM_2241 | false | 0.386 | 0.377 | 0.357 | 0.232 |
| ZM_2240 | true | 0.219 | 0.218 | 0.276 | 0.124 |
| CSH_ZAD_029 | false | 0.259 | 0.254 | 0.318 | 0.191 |
| KS094 | true | 0.215 | 0.210 | 0.254 | 0.179 |

三个失败动物除 lag-1 外的自由生成均值、方差、尾频、协方差 PSD 与 `nb_p_clip_count=0` 均通过；其 `lag1_abs_max` 分别为 `0.424`、`0.809`、`0.653`（该字段为非闸门诊断值）。所有六只动物的理论 Softplus-NB lag-1 与测试经验 lag-1 的平均绝对差均高达 `0.210–0.377`；阈值为 `0.25`，因此 `KS094`、`ZFM-02373`、`ZM_2240` 的“通过”只是测试差异略低于阈值，并不表示该模型复现了 lag-1。训练窗口的失配同样为 `0.180–0.357`，排除了仅由测试窗口漂移或抽样噪声造成的解释。

### 5.3 机制与处置

- Bridge 的 `plugin_W` 是在 exp-link（对数线性）Poisson 模型下拟合的解码器；P1 将同一 `C` 放入 Softplus 发射，仅用平稳均值匹配重新求截距 `b`。在固定 `A/Q/C` 下，潜在投影的平稳 lag-1 自相关为 `diag(C Pinf A^T C^T)/diag(C Pinf C^T)≈0.38–0.92`，说明 latent 动态本身具有明显的时序依赖；同一 `A/Q/C` 的 exp-link 平稳诊断也确实给出更高的计数 lag-1（上表最右列）。
- Log-link 下线性预测的局部斜率随均值增长；Softplus 下局部斜率受 `dt≈0.25` 上界饱和。为匹配较高计数均值，P1 的均值匹配截距显著偏大（`UCLA034` 最大 `b=48.527`，`ZM_2241` 最大 `b=30.227`，`CSH_ZAD_029` 最大 `b=17.436`），导致 `dt·softplus(b+C z)` 对 latent 变化的响应被强烈压缩，率方差相对于 Poisson/NB 观测噪声过小，生成的计数 lag-1 接近零。
- 训练窗口 MLE 固定了 `r_i`，不能在评估阶段调节。诊断性地令 `r→∞`（去除 NB 过离散）后，`UCLA034` 与 `ZM_2241` 对测试的理论平均绝对差仍为 `0.304` 与 `0.372`；`CSH_ZAD_029` 降至 `0.226`，但其正式 `r_i` 与 `b_i` 已在协议中冻结，不能据测试结果改动。
- 因此本轮不修改任何 AMEI 代码、参数、阈值或历史产物；保留 `P1-FREEGEN=false` 与 `P1 status=HOLD`。若未来要修复该模型，需要在新的协议中重新拟合 Softplus 解码器/离散度或改用与 Bridge 解码器一致的 exp-link 平稳模型，而不是对当前准入结果做后验调参。
