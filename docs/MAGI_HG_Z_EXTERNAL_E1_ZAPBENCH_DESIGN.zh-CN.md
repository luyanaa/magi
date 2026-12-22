# MAGI-HG `Z-External-E1` 预注册设计草案｜ZAPBench 跨数据集规则级迁移验证

> **状态**：**设计草案（未冻结、未编码、未执行；待用户审阅确认）**  
> 治理标志：`scored=false`，`promotion="none"`，`rule_level_transfer_only=true`，`zero_hyperparameter_retuning=true`，`independent_animals=1`，`hnu1_deferred=true`  
> 基线提交：`6452118`（`exp/magi-v2-sync-objective`，已归档 `etgi_v2_mceg1_*`；`M5_MultiObj` 为冻结生成候选）

---

## 1. 强制边界声明（回应 [MAGI_HG_Z_EXTERNAL_DESIGN_DRAFT.zh-CN.md](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/docs/MAGI_HG_Z_EXTERNAL_DESIGN_DRAFT.zh-CN.md) §3）

1. **数据集与迁移边界（单动物跨成像模态）**：
   - 目标数据集为 ZAPBench（`zapbench-20240930`，Lueckmann et al. ICLR 2025，`dt = 0.9141 s` 名义体积间隔，核定位 `Tg(elavl3:H2B-GCaMP7f)` 光片荧光钙成像，**`n_animals = 1`**），与 Z-MAP（Borealis v1.1，22 条鱼，1 Hz，不同品系/年龄/成像制度）无个体重叠。
   - **严禁访问官方保留集 `03 taxis [3078, 3735)`**：仅使用本地已缓存的 8 个开发条件（`gain [647]`, `dots [1771]`, `flash [654]`, `turning [1310]`, `position [589]`, `open loop [983]`, `rotation [654]`, `dark [598]`），**零网络下载**。
   - 本实验检验的是**同一幼鱼跨刺激条件的规则迁移**（cross-modality, cross-condition），不能替代多条独立鱼的同分布复现，也不构成新个体群体统计功效主张。
2. **验证层级声明（仅规则级，非实例级）**：
   - Z-MAP 的 38 锚区通道编号属于 Z-MAP 脑区语义，与 ZAPBench 单细胞 ID 之间无生物学一一映射。
   - 因此 **Z-MAP 冻结的具体通道集合与具体权重实例不可迁移**；可迁移且本实验唯一检验的对象是 `Z-P0-C1 / C2 / C5 / E2` 中冻结的**数学规则与算法形式**（零超参数重调）。
3. **失败对称性声明**：
   - 任一规则在 ZAPBench 上未复现，**不否定** Z-MAP 上已逐位验证的 C1/C5/E2 原结论，而是界定该规则在跨成像制度、跨采样率（`0.9141 s` vs `1.0 s`）及核定位钙信号条件下的外推边界。
   - 同理，单一幼鱼 8 条件间的配对统计（如 Wilcoxon / 符号检验）存在跨条件自相关（同一生物脑），p 值仅作描述性参考，主判定以方向一致性与效应量级为主。

---

## 2. 上游冻结参考与本地离线数据锁定

### 2.1 Z-MAP 冻结规则来源 SHA-256

- `results/magi_hg/z_p0_c1_mismatch_attr_v1_protocol.json`: `ad1080a49ea61a24954f62173f84b57aa5ef387f792d55272632adfc6716272d`
- `results/magi_hg/z_p0_c1_mismatch_attr_v1_results.json`: `bf9890bf10e22d6a03edf9ec649de70344cc00cec95f2e726ad8e9ba4e8063c4`
- `results/magi_hg/z_p0_c2_mismatch_selection_v1_protocol.json`: `4b8b50958849dbd8c6d8c617e9c0fa981e0ceebc60abd2a6140f21a685a000d5`
- `results/magi_hg/z_p0_c2_mismatch_selection_v1_results.json`: `42efeadb8886a6ee2472b14eef58684a6940ebe986bf9ef6a3837185256cd02e`
- `results/magi_hg/z_p0_c5_stable_routing_v1_protocol.json`: `e3042ea26fc6c578c6527cb4ea48bbab7b8a253814c48436e2f813e7734de592`
- `results/magi_hg/z_p0_c5_stable_routing_v1_results.json`: `9e535a48427e69cfd4d4a8f0ddb246ca079d8fdb03641f26c02fcd3bd8a4092f`
- `results/magi_hg/z_external_e2_timeshift_v1_protocol.json`: `c60fa9fc92d15ba0c57712217c8fe1d2f25ebc1757a31c40a52eb86060d66c90`
- `results/magi_hg/z_external_e2_timeshift_v1_results.json`: `84574e1d493abc821ccf52f5aa175b05fb89decffe113fe4486c0e0c8ae122ef`

### 2.2 本地 ZAPBench 离线缓存锁定（`~/Library/Caches/magi-zapbench/`，零下载）

- `z1-20240930-dev/manifest.json`: `1929727adb72971848e86d7cd584a3aa96bf224af7dd66e36d8a506e81c1042b`（内嵌 `contract_sha256 = 1dfb065d3ec61ce18b6fe41141b1cf3cc5794b57b25a4761f84ebeac01168fb0`；`4,096` 锚细胞 × `8` 个开发条件 `.npy`，运行时逐文件核验 manifest `array_sha256`）
- `z1-20240930-independent-probes.npz`: `9486aaf8682ad131743c1259b37fcffbe0da6131034a946a4819438f208430fb`（`512` 独立探针细胞，与 `4,096` 锚细胞**交集为 `0`**）
- `segmentation-20240930.json`: `ef8940e36096d076bec97611366bcf55e73f6db7965f1ad97453be56d252d88a`（`71,721` 个细胞 3D 质心，100% 覆盖上述全部 `4,096 + 512` 细胞 ID）

---

## 3. 纯几何 3D 空间脑区聚合（零活动窥探、零交集）

为在不窥探任何钙荧光活动轨迹、不依赖缺失脑区标签的前提下构造与 Z-MAP 同构的 **`38` 锚区 + `19` 隐藏探针 = `57` 通道**面板：

- 物理坐标按 `data/zapbench.py` 发布体素尺度换算：`x_um = 0.406 * centroid_x`，`y_um = 0.406 * centroid_y`，`z_um = 4.0 * centroid_z`。
- 分别对 `4,096` 锚细胞（聚为 `38` 类）和 `512` 探针细胞（聚为 `19` 类）执行确定性 3D `kmeans2(..., iter=50, minit="++")`，每区信号取该区细胞原始荧光均值；严禁按方差/活动排序或混入跨集细胞。
- **双几何种子设计**：
  - 主几何种子 **`20261222`**（前置实测验证：38 锚区细胞数 `min=42, med=115, max=207`；19 探针区细胞数 `min=4, med=29, max=64`）。
  - 独立敏感性几何种子 **`20261223`**（完整重跑，验证结论是否依赖某一次空间划分）。

---

## 4. 留一条件（LOCO）交叉验证与镜像时钟协议

全部 8 个开发条件最短长度为 `589` 帧（`position`），因此以下窗口对全部 8 个条件严格越界安全、无填充、无重叠：

- **群体先验（LOCO）**：对目标条件 $c \in \{00,01,02,04,05,06,07,08\}$，仅使用其余 **7 个条件**构造 57 维归一化（每条件按其各自前缀 `[0, 60)` 帧独立标准化均值/标准差，防止跨条件泄漏），再沿用 Z-MAP 冻结参数拟合 D1 SSM 底座（`A_pop, Q_pop, H_pop, r_d1`）：
  - 冻结常数：`pop_ridge = 0.01`, `q_shrinkage = 0.5`, `q_ridge = 1e-4`, `spectral_radius_cap = 0.995`, `obs_noise_d57 = 1e-4`, `scaling_prefix = [0, 60)`。
- **目标条件因果适配与双评估窗**（以帧计，`dt_nom = 0.9141 s`）：
  - 主切片 **`primary_b180`**：前缀适配 `[0, 180)`（`≈ 164.5 s`）。
  - 敏感切片 **`sensitivity_b120`**：前缀适配 `[0, 120)`（`≈ 109.7 s`）。
  - **主评估窗（同纪元远端）**：连续窗 `[180, 360)`（`180` 帧）；`gap30` 断电窗 `[210, 240)` → 评估 `[240, 270)`；`origins` 步长 `5`、`horizon = 15`。
  - **零重拟合尾评估窗（镜像 `Z-External-E2`）**：冷启动观测块 `[300, 540)`（`240` 帧，含 `[300, 360)` `60` 帧暖机）；主目标窗 `[360, 540)`；`gap30` 断电窗 `[390, 420)` → 评估 `[420, 450)`；使用前缀 `[0, 60)` 冻结标准化与前缀中心化常数，**严禁尾段重标准化或重拟合**。

---

## 5. 冻结 Z-MAP 规则零调参迁移（双轨道）

### Track 1：`Z-P0-C1` 失配归因（在 `k_grid = [4, 8, 16, 24, 32, 38]` 上）

固定由 `std_riccati` 得到的 38 锚区嵌套序，严格在因果前缀 `[0, b)` 内（前半 `[0, b//2)` 拟合、后半 `[b//2, b)` 选择）校准以下冻结臂：
- `A0`：冻结 D1 高斯基线（`r_d1 * I_38`）。
- `A3`：对角 $R$ 收缩放大（`alpha ∈ {0.0, 0.25, 0.5, 1.0}`，`scale_mult ∈ {1.0, 2.0, 5.0, 10.0}`）。
- `A4`：低秩+对角相关 $R$（`ranks ∈ {2, 4, 8}`，`alpha ∈ {0.1, 0.25, 0.5, 0.75, 1.0}`）。
- `A5a / A5b`：对角 / 低秩局部 $H$ 校准（`a5a_ridge ∈ {10, 50, 200, 1000, inf}`，`a5b_ridge ∈ {50, 200, 1000, 5000, inf}`，`h_delta_cap_fro = 2.0`）。
- `A6`：低秩潜动力学 $\Delta A$（`ranks ∈ {4, 8}`，`a6_ridge ∈ {100, 500, 2000, inf}`）。
- 直接线性读出参考：`A7a_direct_ridge_prefix`、`A7_oracle_in_sample_ref`（用于区分“锚区无信息”与“模型增益放大失配”）。
- 完整记录创新超额协方差 $\Omega_t$（对角超额均值/正项占比、非对角 RMS、lag-1 时间自相关）与投射到 19 探针的创新能量 $\frac{1}{19}\mathbb{E}\|H_p K_t e_t\|^2$。

### Track 2：`Z-P0-C2 / C5 / E2` 稳定主动观测与连续降权（基于 `A3` 对角 $R$ 底座，零重拟合尾段复验）

全部复用 `z_p0_c5_stable_routing_model.py` 与 `z_p0_c2_mismatch_selection_model.py` 冻结公式：
- **`C5-A0`**（T-Select）：冻结 `std_riccati` 嵌套序（`k_grid = [16, 24, 32, 38]`）。
- **`C2-mis_full`**（T-Select）：失配感知贪心 `greedy_mismatch_nested_order(mode="mis_full", lambda_m=1.0, lambda_f=0.0)`。
- **`C5-A2`**（T-Select）：`joint_est_sync`（`alpha = 0.5`）。
- **`C5-A1`**（T-Select）：政策库 `{std_riccati, joint_est_sync, rotating_static}` + 前缀验证窗 `[20, 60)` 一步预测 MSE 选择 + `delta_rel = 0.005` 回退。
- **`C5-C1`**（T-Select）：`B=50` 次 `±1%` ω 扰动 Bootstrap 共识序（记录 `stab_jaccard` 与 `stab_consensus_loo`）。
- **`C5-B0 / B1 / B2`**（T-Utilize，全 38 通道单点，`k_eff = sum(w_j)`）：
  - `B0`: $w_j = 1$；`B1`: $w_j = 1/(1 + \omega_j/\omega_{\mathrm{med}})$；`B2`: $w_j = 1/(1 + \omega_j/\omega_{\mathrm{med}})^2$。
  - 沿用 C5 `om_med` 正项中位数回退并同时记录字面 38 通道中位数 `om_med_literal_38ch` 与 `n_pos`。
- 全部 8 臂同时在**主评估窗 `[180, 360)`** 与**零重拟合尾窗 `[360, 540)`** 上评估（含 `online_r_real`, `gap30_r_real`, `online_r_bayes`, `online_delta_mismatch`, `NLL`, `Cov90`, `PSD`, `dropout_p=0.2` × 3 seeds）。

---

## 6. 预注册假说（`HZ1–HZ4`）与硬工程门控（`G1–G6`）

### 6.1 科学迁移假说（对称报告，主几何 `20261222` 主切片 `primary_b180`，敏感几何 `20261223` 与 `sensitivity_b120` 独立复核）

- **`HZ1`（C1 核心迁移：`A3` 对角 $R$ 放大抑制高覆盖恶化）**：检验 `k=38` 下 `A3` 相对 `A0` 是否降低 `online_r_real` 且不牺牲 `k=24`（同时报告 8 条件胜率、配对均值差与 `A5a/A5b/A6` 对照，以及 `A7_oracle` 单调性）。
- **`HZ2`（C5/E2 核心迁移：`B1` 连续降权优于等权 `B0`）**：显式采用 C5/E2 教训后的**双口径报告**（全体 `8` 条件 + 正失配条件 `n_pos > 0`；明确记录并列数 `n_ties`），检验 `B1 - B0 < 0` 方向占比是否复现 Z-MAP（`>= 6/8` 非零对，且主窗与尾窗同向）。
- **`HZ3`（E2 教训复核：前缀验证政策库 `A1` 与共识序 `C1` 的跨窗稳健性）**：检验 `A1 - A0` 在主窗与尾窗是否再次发生选择漂移/方向翻转（报告尾窗镜像前缀 `[320, 360)` 重选一致率，对应 E2 `HE4`），以及 `C1 - A0` 方向一致性与 `±1%` ω 扰动稳定性天花板（`stab_jaccard`）。
- **`HZ4`（失配稀疏性结构迁移）**：报告 38 锚区 `om_diag_pos` 正项个数、`om_med_literal_38ch`、与 `k_eff`，检验“失配过量集中在少数通道的稀疏结构”是否在 ZAPBench 单细胞聚合空间中同样出现。

### 6.2 硬工程门控（`G1–G6`，全部须通过）

1. **`G1_offline_pins_and_no_taxis_ok`**：全部 8 份 Z-MAP 家长文件与 3 份 ZAPBench 缓存文件 + 8 个开发条件 `.npy` SHA-256 精确匹配；零网络请求；`03 taxis` 未被读取。
2. **`G2_geometry_disjoint_and_protocol_ok`**：`4,096` 锚细胞与 `512` 探针细胞交集为 `0`，两个几何种子各自 `38 + 19` 分区均非空且不含任何活动数据输入；协议体 SHA 与代码/文档 SHA 锁定一致，原始 JSON 零非有限 token。
3. **`G3_causal_prefix_invariance_ok`**：对 `t >= b` 段注入 `×3` 扰动后，全部校准参数（`A3/A4/A5a/A5b/A6`）、选道排序、连续权重、`C5-A1` 验证选择与共识序均**逐位不变（`max_abs_err == 0.0`）**。
4. **`G4_h0_context_invariance_ok`**：主进程顺序重算 2 个条件全臂全 `k` 与并行归档结果逐位一致（`max_abs_err == 0.0`）。
5. **`G5_backbone_diagonality_and_finite_ok`**：全部 `8 × 2 × 2 = 32` 切片中 `r_a3` 精确对角，`all_finite = true`。
6. **`G6_complete_grid_ok`**：完整归档 `8 条件 × 2 切片 × 2 几何种子` 的 Track 1 与 Track 2（主窗 + 零重拟合尾窗）全部指标，零缺失。
