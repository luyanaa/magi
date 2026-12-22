# MAGI-HG `Z-External-E3` 预注册设计｜ZAPBench 几何与噪声归因

> **状态**：预注册冻结前设计文档（100% 离线，零访问 `03 taxis`）  
> **治理标志**：`scored=false`，`promotion="none"`，`rule_level_transfer_only=true`，`independent_animals=1`，`hnu1_deferred=true`，`taxis_accessed=false`，`taxis_deferred_until_final_rule_freeze=true`，`network_downloads=0`，`e1_preserved=true`，`e2_borealis_preserved=true`，`mceg2_preserved=true`  
> **基线提交**：`a4bf299`（`exp/magi-v2-sync-objective`，已推送归档 `etgi_v2_mceg2_*`）  
> **命名说明**：使用 `z_external_e3_zapbench_v1`，避免与已冻结的 Borealis 22 鱼实验 `z_external_e2_timeshift_v1_*` 及 ZAPBench 首轮规则迁移 `z_external_e1_zapbench_v1_*` 冲突。

---

## 1. 研究动机与强制边界

在 `Z-External-E1`（`z_external_e1_zapbench_v1`）中，我们发现：
1. 冻结对角噪声缩放 `A3` 在全部 `32/32` 切片显著击败 `A0`（`k=38`、`k=24`、`spon_joint_nll` 与 `probe_proj_innov_energy` 全胜且 `log_psd_rmse` 零退化），**但 `29/32` 切片触及冻结网格上限 `scale_mult = 10.0`**；
2. 仅 `8/32` 切片出现 `n_pos > 0`（`primary/b180` 仅 `05 position`），使 `HZ2`（`B1/B2` 连续降权）在 `all_8` 下呈现 7 个并列零差；
3. `A1` 前缀选道在 `sensitivity/b120` 尾窗全面转差；
4. 尚未与公平对齐的直接读出（Ridge）、空间/时间相关噪声模型（收缩相关 `R` 与 AR(1) 有色噪声）及不同空间聚合尺度/非空间负对照进行受控比较。

**强制边界**：
- 数据源严格锁定本地缓存 `~/Library/Caches/magi-zapbench/` 的 8 个开发条件（`00 gain, 01 dots, 02 flash, 04 turning, 05 position, 06 open loop, 07 rotation, 08 dark`），**`n_animals = 1`**（`dt = 0.9141 s`，`Tg(elavl3:H2B-GCaMP7f)`）。
- 8 个条件来自同一条幼鱼，Wilcoxon `p` 仅作描述性参考，主判定以跨几何、跨切片、跨主/尾窗的方向一致性（`wins/8`、`wins/32`）与效应量级为准。
- **严禁访问 `03 taxis [3078, 3735)`，严禁任何网络下载**；在审阅本轮结果并冻结最终候选规则前不开启 `Taxis-Holdout`（Stage 2B）。
- 零修改任何历史冻结文件。

---

## 2. 上游锁定指纹（SHA-256）

- 8 份 Z-MAP 家长 JSON（与 `z_external_e1_zapbench_common.PINNED_PARENT_SHAS` 完全一致）
- `z_external_e1_zapbench_v1`：
  - `protocol.json`: `60e67e01b07c12bd38b9c0c95dfcae4187b32e61aba978e1fa58a5975c2b5c37`
  - `results.json`: `5fb828ea78aa64696f074ec4fea06f304495c00189bfbf2852859f2bcd78a635`
  - `validation.json`: `dbd14705c1af7d7caafeb2b4e6d7bb62dfacabe4a2f574066d7ddaca99343a9b`
  - `score.json`: `b373a5c123d071abd43e9402faa0d5a866f7a58edd4b7a70af1f352691f985e4`
- `etgi_v2_mceg2`：
  - `protocol.json`: `8c8fa5f6ccc486f1ce45cf00f4c953d32a49944b3d51bc6e949b24f7059b3d97`
  - `results.json`: `9cd734c9c400d0bbd9768d2b03f756ad217bc9b88607c1b3d92a8b4c2a6278c9`
  - `validation.json`: `a3feed09c373ca48e2e25a604f7b04268048aa852211fdb3dc6b2f0ce89891b6`
  - `score.json`: `a0b716cff99e1ee1d1178bc082a25a5a4243c8084f032eaac73d752c6f1ea444`
- 本地缓存：`z1-20240930-dev/manifest.json`（`contract_sha256=1dfb065d3ec61ce18b6fe41141b1cf3cc5794b57b25a4761f84ebeac01168fb0`）、`z1-20240930-independent-probes.npz`、`segmentation-20240930.json` 及 8 份开发条件 `.npy` / 探针 `.npz` 阵列 SHA。

---

## 3. 六大实验模块（`M1–M6`；第 7 项 `Taxis-Holdout` 明确延后）

复用与 `Z-External-E1` 相同的 LOCO（留一条件）先验、前缀 `[0, 60)` 严格因果标准化、`primary_b180_m16` / `sensitivity_b120_m16` 切片、主评估窗 `[180, 360)`（`gap30=[210, 240)` → `[240, 270)`）与零重拟合尾评估窗 `[300, 540)`（`spon=[60, 240)`、`gap30=[90, 120)` → `[120, 150)`）。

### `M1`：`A3-Grid`（扩展缩放网格与开环渐近极限诊断）
- 扩展对角缩放网格：`A3_EXT_SCALE_GRID = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 250.0, 1000.0)` × `alpha ∈ (0.0, 0.25, 0.5, 1.0)`。
- 在全部 `32` 切片（`2` 几何种子 × `8` 条件 × `2` 预算）上评估：
  - 固定 `sm` 曲线（`alpha=0.0` 全网格，以及 `A3_ext` 选中 `alpha` 下全 `sm` 网格）；
  - 严格因果前缀 CV 选出的 `A3_ext`（`k ∈ (4, 8, 16, 24, 32, 38)` 主窗及 `(24, 38)` 尾窗）与冻结上限 `A3_cap10`（精确复现 `E1`）；
  - 理论渐近参照 `A_openloop`（`sm → ∞`，等价于纯开环零观测先验）。
- 记录：`online_r_real`、`gap30_r_real`、`spon_joint_nll`、`spon_cov90`、`probe_proj_innov_energy`、`omega_diag_excess_frac_gt0`、`innov_lag1_diag_abs_mean`、`effective_gain_fro = ||C_held K||_F`、以及 `A3_ext` 是否在 `1000.0` 边界饱和还是取得内部最优点。

### `M2`：`A3-Factorial`（缩放强度 × 通道降权 `4 × 3` 正交析因 + 解耦对照）
- 在 `32` 切片、`k=38`（主窗与尾窗）上运行：
  - 缩放骨干因子：`S1_unscaled`（`A0`: `sm=1, alpha=0`）、`S2_moderate`（`sm=2, alpha=0.5`）、`S3_e1_cap10`（冻结 `E1 A3`, `sm ≤ 10`）、`S4_a3_ext`（`M1 A3_ext`, `sm ≤ 1000`）。
  - 通道降权因子：`W0_equal`（`B0`）、`W1_inv1`（`B1`）、`W2_inv2`（`B2`），基于对应骨干的因果前缀 `om_diag_pos` 计算。
  - **解耦前置对照 `W1_pre_om`**：将 `A0` 原始前缀通道权重 `w_B1(A0)` 叠加至 `S3_e1_cap10` 与 `S4_a3_ext`，直接检验在后验 `A3` 已把 `n_pos` 压成 `0` 时，跨通道异质性权重是否仍具边际增益。

### `M3`：`R-Structure`（同尺度公平噪声结构对照：对角、收缩相关、低秩、AR(1) 时间相关与联合时空）
- 在 `32` 切片、`k ∈ (24, 38)`（主窗与尾窗）上，**所有缩放臂共享 `A3_EXT_SCALE_GRID`**：
  - `R0_A0`：`r_d1 I`（零缩放基线）；
  - `R1_Diag_Iso`：`sm * r_d1 I`（`alpha=0`）；
  - `R2_Diag_Het`：`A3_ext`（异方差对角 `D_r`）；
  - `R3_Shrink_Corr`：边缘尺度与相关结构分解 $R = \mathrm{sm}\cdot D_r^{1/2}[(1-\gamma)I + \gamma\operatorname{Corr}(S_{\mathrm{emp}})]D_r^{1/2}$，`γ ∈ (0.1, 0.25, 0.5, 0.75, 0.9)`，`D_r` 继承自 `R2` 未缩放 `alpha` 混合对角阵；
  - `R4_LowRank_Scaled`：修复 `E1 A4` 缺少整体尺度的问题（`rank ∈ (2, 4, 8)`、`α ∈ (0.25, 0.5, 1.0)`、`sm ∈ A3_EXT_SCALE_GRID`）；
  - `R5_AR1_Colored`：精确增广状态 `(d+k)` 卡尔曼滤波，$y_t = C x_t + v_t,\ v_t = \Phi v_{t-1} + \eta_t$，$\tilde A = \operatorname{blkdiag}(A, \Phi)$，$\tilde Q = \operatorname{blkdiag}(Q, \Sigma_\eta)$，$\tilde C_{\mathrm{obs}}=[C_{\mathrm{obs}}, I_k]$，$\tilde C_{\mathrm{held}}=[C_{\mathrm{held}}, 0]$，$\tilde R = 10^{-6} I_k$。从 `A0` 前缀 `[10, tr_end)` 估计 $\hat\phi_j = \operatorname{clip}(\hat\rho_{1,j}, 0, 0.95)$，扫描 $\beta_\phi \in (0.25, 0.5, 0.75, 1.0)$ × `sm ∈ A3_EXT_SCALE_GRID`，置 $\Sigma_{\eta,jj}=(1-\phi_j^2)\Sigma_{v,jj}$（严格 SPD，精确保持边缘平稳方差与 blackout 衰减）；
  - `R6_AR1_ShrinkCorr`：采用保正定构造 $\Sigma_\eta = D_\eta^{1/2}[(1-\gamma)I + \gamma\operatorname{Corr}(S_{\mathrm{emp}})]D_\eta^{1/2}$（其中 $D_{\eta,jj}=(1-\phi_j^2)\Sigma_{v,jj}$），避免 $\phi_i \neq \phi_j$ 时 Lyapunov 非正定陷阱。固定 `R2` 的 `alpha`，在前缀验证集上扫描 `γ ∈ (0.25, 0.5, 0.75)` × `β_φ ∈ (0.25, 0.5, 0.75, 1.0)` × `sm`。

### `M4`：`Spatial-Scale`（空间聚合尺度与几何划分对照，含非空间随机负对照）
- 在 `8` 个条件、`primary_b180_m16`（主窗与尾窗）上比较 `5` 套纯几何（`activity_free=true`，锚/探针交集 `=0`）划分：
  1. `G_km_38_19_s1`（复用 `main_38_19` `primary`，`kmeans2` `38+19`，`k ∈ (4,8,16,24,32,38)`）；
  2. `G_km_19_10`（粗 2×：`kmeans2` `19` 锚 + `10` 探针，`d=45`，`k ∈ (4,8,12,16,19)`）；
  3. `G_km_76_19`（细 2× 锚：`kmeans2` `76` 锚 + **严格复用 `G_km_38_19_s1` 的 19 探针标签**，`d=111`，`k ∈ (8,16,24,38,56,76)`）；
  4. `G_axis_grid_38_19`（3D k-d 递归中位数切分等细胞数轴对齐空间盒 `38` 锚 + **严格复用相同 19 探针标签**，`k ∈ (4,8,16,24,32,38)`）；
  5. `G_rand_38_19`（非空间负对照：确定性随机置乱 4096 锚细胞均分为 `38` 个混合区 + **严格复用相同 19 探针标签**，`k ∈ (4,8,16,24,32,38)`）。
- 每套划分评估 `A0, A3_cap10, A3_ext, R3_Shrink_Corr, R5_AR1_Colored, DR1_Ridge_Prefix_Lag1, DR3_Ridge_LOCO_Prefix_Lag1`。

### `M5`：`Ridge-Fair`（共同目标与共同信息公平对比）
- 在 `32` 切片、`k ∈ (8, 16, 24, 32, 38)`（主窗与尾窗）上对比：
  - **4 个直接读出**（因果前缀 `[0, b)` CV 正则 `(0.1, 1, 10, 50, 200, 1000, 5000)`）：`DR1_Ridge_Prefix_Lag1`、`DR2_Ridge_Prefix_Lag3`、`DR3_Ridge_LOCO_Prefix_Lag1`（向 LOCO 供体 Ridge 权重 `W_pop` 收缩，`w_pop ∈ (0.0, 0.25, 0.5, 0.75, 1.0)`）、`DR4_Ridge_LOCO_Prefix_Lag3`；
  - **5 个 SSM**：`SSM_A0`、`SSM_A3_cap10`、`SSM_A3_ext`、`SSM_R5_AR1`、`SSM_R6_AR1_ShrinkCorr`。
- 严格统一目标集与 origins：(a) 当刻同化 `online_r_real` (`h=0`)；(b) 开环多步预测 `h ∈ (1, 5, 10, 15)` MSE；(c) 30 帧断电 `blackout_during_mse`（Ridge 同时报告 `hold_last` 与 `prefix_mean` 回退）与 `post_blackout_eval_mse`（`gap30_r_real`）；(d) 共同 `(ph=5, stride=5)` origins 上的 5 步联合概率 `spon_joint_nll` 与 `spon_cov90`（Direct Ridge 对 `h=1..5` 拟合均值预测器，并在因果前缀验证 `[tr_split, b-5)` 上估计收缩 95×95 残差协方差，`η ∈ (0.1, 0.25, 0.5, 0.75, 1.0)`，SPD 下界 `1e-4`）。

### `M6`：`Route-Stability`（长前缀选道、安全边际、分半一致性与跨窗漂移归因）
- 在 `32` 切片、`k ∈ (16, 24, 32)`（主窗与尾窗）、2 套骨干（`S3_e1_cap10`, `S4_a3_ext`）上评估 7 条因果选道规则（候选库 `{std_riccati, joint_est_sync, rotating_static, consensus}`）：
  - `R_A0_std`、`R_A2_js`、`R_A1_e1_short40`（`[20,60)`, `δ=0.005`）、`R_A1_long`（`[20,b)`, `δ=0.005`）、`R_A1_strict_margin`（`[20,b)`, `δ=0.05`）、`R_A1_split_agree`（`[20,b)` 前后两半必须选出同一非 `std` 策略且两半相对增益均 `≥ 0.01`）、`R_A1_held_val`（诊断：在 `[b//2, b)` 探针目标上选择）。
- 同时对比 3 个互不重叠未来窗口（`primary [180,260)`, `tail_warmup [320,360)`, `tail_mirror [380,420)`）的跨窗一致率以及主/尾各自 Oracle best-in-bank，区分“前缀选择器噪声”与“真实非平稳路线漂移”。

---

## 4. 硬工程门控（`G1–G7`）

1. `G1_offline_pins_and_no_taxis_ok`：全部上游 JSON/文档/缓存/数组 SHA 匹配；`taxis_accessed=false`，`network_downloads=0`。
2. `G2_geometries_disjoint_and_protocol_ok`：全部 6 套划分无空分区、确定性 SHA 可复现、`anchor_probe_overlap=0`、`G_km_76_19 / G_axis_grid_38_19 / G_rand_38_19` 严格复用 `primary` 的 19 探针标签；协议正文 SHA 与严格式有限 JSON 通过。
3. `G3_math_oracles_and_e1_repro_ok`：`R5(phi=0)==R2` (`<1e-10`)、`sm=1e12==openloop` (`<1e-8`)、`R3(gamma=0)==R2` (`<1e-12`)、Ridge 5 步高斯 NLL 精确核对 (`<1e-12`)、以及 `E1` `A0`/`A3_cap10` 复现误差 `<1e-10`。
4. `G4_causal_prefix_invariance_ok`：扰动 `t ≥ b`（×3.0）后 `M1/M2/M3/M5/M6` 所有因果拟合输出逐位一致（`max_abs_err == 0.0`）。
5. `G5_context_invariance_ok`：主进程顺序与 spawn 并行逐位一致（`max_abs_err == 0.0`）。
6. `G6_spd_noise_and_finite_ok`：全部 `R` / `Σ_η` / Ridge 5 步协方差严格对称正定，全归档无 NaN/Inf/非有限 JSON token。
7. `G7_complete_grid_ok`：`main_38_19`（`16` 个 `geom×cond` 作业 / `32` 切片）与 `spatial_scale`（`32` 个 `geom×cond` 作业）无缺失、全部子模块字段完整。
