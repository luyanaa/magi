# M8-RW-PLDS 真实数据强单元可用性验证设计

状态:协议已冻结。协议文件 `results/magi_hg/m8_rwplds_real_protocol.json`,SHA-256 = `3f40130e7fdc910415a2407b7246b986d4a45601edaeb7acec0e1ca3199d59b7`。本文件为动机、筛选规则、网格、端点与判据记录。`scored=false`,`promotion="none"`。

## 1. 动机(决策问题)

M8-RW-PLDS 2-cell 可辨识性仿真(`docs/MAGI_HG_M8_RWPLDS_2CELL_IDENT_RESULTS.zh-CN.md`,protocol `7ef5bb13…c2c9a`)结论:

- RW 型慢漂移仅在**强单元 + 高计数**体制(|c|≈0.8, μ̄≈3.0, n=2, T=440, dt=0.25)下与 ≤0.98 慢 OU 可区分(RW vs OU0.98 AUC:F-FREE 0.947 / F-CAP 0.933;vs OU0.95 0.973 / 0.943);与 0.995 不可区分(AUC 0.640 / 0.600);典型弱单元(|c|≈0.3, μ̄≈0.7)不可用(|corr| 0.30)。
- 强信号格涨落轨道恢复 |corr| 中位 0.967;谱帽不是障碍(F-CAP 与 F-FREE 几乎一致,差异仅在 hit_cap);T=1760 时 q̂ 收缩 4.3×,q̂ 不能当新息方差;水平结构性不可辨。
- 真实数据上的 PLDS 拟合存在谱帽/近单位/不收敛现象(见 §6 预探测:PL033 F-CAP 150 迭代不收敛 â=0.993)。

本阶段问题不是再辨别真值,而是**在真实数据的强单元子集上量化拟合器实际可用性**:拟合是否健康(收敛/贴帽/有限)、参数落在哪一档、跨初值/跨单元子集/跨时间窗/跨分辨率/跨长度是否稳定、潜在轨道是否可复现、held-out 一步预测是否优于无潜态与既有基线。

## 2. 数据与冻结筛选规则

**队列**:既有 7 动物 bin250 面板(`hv3.COHORT`):CSH_ZAD_025, PL050, KS043, UCLA048, DY_016, PL033, DY_009。bin250 几何 = dt=0.25(250ms 仓),fit 440 仓(110 s)+ eval 280 仓(70 s);bin50 几何 = dt=0.05,fit 2200 仓 + eval 1400 仓;两者同单元同计数总量,bin250 = bin50 连续 5 仓块和(协议构建时逐动物逐位断言,`bin50_to_bin250_exact_block_sum=true`)。

**强单元规则(预冻结,在任何拟合前)**:

- 载荷来源:`artifacts/magi_hg/m6_1_decomposition_v1_sens/bin250/{animal}_armP_fit.npz` 的 `C`(bin250 k=4 P-arm 冻结拟合,n_units×4),其 SHA 与 `artifacts/magi_hg/m6_1a/bin250/{animal}_m61a_fitmeta.json` 的 `plds_fit_sha256` 一致。
- 均率来源:bin250 `fit_counts` 列均 `mu_u`(每 250ms 仓均计数)。
- 联合分:`w_u = ||C_u||_2^2 * mu_u`;主阈值 `w_u >= 1.0`;子集 `S_a` 按 unit id 升序。
- 锚点:仿真强格 |c|=0.8, μ̄=3.0 → w=1.92;|c|=0.8, μ̄=0.7 → 0.448;|c|=0.3, μ̄=3.0 → 0.27;|c|=0.3, μ̄=0.7 → 0.063。阈值 1.0 对应「强载荷 + 足够计数」体制。
- 单元子集对半划分:按 `(-w, unit_id)` 排序,偶序号→A、奇序号→B(确定性)。
- 说明:强单元子集的 bin250 k=4 载荷非秩 1(SVD top-1 右奇异份额 0.41–0.67),k=1 拟合是共享标量因子近似,单因子解释须连同各单元 |C|/mu 明细一起读。

| 动物 | bin250 nU | 入选 n | split A/B | Σw | 入选 unit ids |
|---|---|---|---|---|---|
| CSH_ZAD_025 | 56 | 12 | 6/6 | 22.75 | 2,3,5,16,17,33,34,40,45,48,50,52 |
| PL050 | 34 | 19 | 10/9 | 74.59 | 1,4,6,8,9,11,15,17,19,22,23,24,25,27,28,29,30,32,33 |
| KS043 | 43 | 4 | 2/2 | 18.56 | 0,1,8,29 |
| UCLA048 | 43 | 6 | 3/3 | 14.97 | 2,6,16,18,25,30 |
| DY_016 | 113 | 15 | 8/7 | 25.89 | 19,22,26,27,29,31,34,52,54,59,63,86,94,95,107 |
| PL033 | 31 | 5 | 3/2 | 19.47 | 6,10,13,27,28 |
| DY_009 | 70 | 12 | 6/6 | 26.57 | 2,7,10,15,19,22,30,35,38,45,48,49 |

合计 73 个入选单元。每动物 w 明细、|C|、mu、k=4 上下文(|eig A| 等)完整写入协议 `strong_unit_rule.per_animal`。

**数据 SHA**:协议记录每个动物 4 个计数 npy 与 1 个 armP_fit npz、1 个 fitmeta JSON 的文件 SHA-256,及计数矩阵 `int64 little-endian tobytes` 的 `*_y_sha256`。执行时每次加载重算校验;G-DATA 独立重算全部。

## 3. 网格(冻结,140 cells)

拟合器:`m6_plds.fit_plds(Y, k=1, dt, "poisson", cfg, rng)`;臂:

| 臂 | 配置 |
|---|---|
| F-CAP | `max_iterations=150, rel_tol=1e-5, spectral_cap=0.995`(冻结默认) |
| F-FREE | `max_iterations=300, rel_tol=1e-5, spectral_cap=0.0`(不施加帽) |

`fit_seed` 由 `int(sha256('fit|{grid}|{animal}|s{seed_idx}').hexdigest()[:12], 16) % 2**31` 派生,与臂无关(F-CAP/F-FREE 配对同初值)。`hit_cap = spectral_cap>0 and abs(a_hat - spectral_cap) < 1e-9`。

| 网格 | 内容 | cells |
|---|---|---|
| main(主) | bin250 fit [0,440),子集 S_a,seed_idx ∈ {0,1,2},两臂 | 7×2×3=42 |
| split_unit | bin250 fit [0,440),S_a 的 A/B 半,seed 0,两臂 | 7×2×2=28 |
| split_time | bin250 [0,220) 与 [220,440) 两半窗,子集 S_a,seed 0,两臂 | 7×2×2=28 |
| long_t | bin250 fit+eval 拼接 [0,720)(180 s 连续),子集 S_a,seed 0,两臂 | 7×2=14 |
| bin50 | bin50 fit [0,2200)(110 s),dt=0.05,同一批 units S_a,seed 0,两臂 | 7×2=14 |
| pred | main seed0 拟合的 held-out 一步预测评分(eval 280 仓),两臂 | 7×2=14 |

合计 **140 cells**。bin50 与 bin250 同单元同总量,是 5× 分辨率/同墙钟长度参照,不需要 m8 长窗的 unit 映射,也不依赖 m8 wheel gate。

## 4. 端点(预冻结)

逐 cell 记录:`a_hat, q_hat, hit_cap, converged, em_iterations, fit_loglik_laplace, finite, params(A,Q,C,b,mu0,V0), z_hat(T)`。

| 端点 | 定义 | 判读 |
|---|---|---|
| **E-HEALTH** | main 42 cell 的 converged/em_iterations/hit_cap/finite/ll | 拟合器在真实数据是否稳定收敛,是否贴帽 |
| **E-AQ** | 逐动物×臂,3 种子 a_hat/q_hat 的 median/min/max 与 `distance_to_cap`;a_hat 中位数分档:fast < 0.90,moderate_ou [0.90,0.965),slow_ou [0.965,0.985),near_unit ≥ 0.985(锚定仿真强信号 E-ATT:F-FREE a_hat 中位 0.8→0.578, 0.95→0.931, 0.98→0.969, 0.995→0.987, 1.0→0.991) | 参数落档;不把 q̂ 当新息方差;不声称近单位可分 |
| **E-CAPDIFF** | 同种子配对 main cell:F-CAP − F-FREE 的 Δa、Δq、Δll;贴帽计数 | 谱帽是否约束真实数据拟合 |
| **E-SEED** | 逐动物×臂,3 种子 z_hat 的两两去均值 Pearson,取最小绝对值;max Δa_hat | 初值抖动下轨道与参数是否稳定 |
| **E-TRACK** | split_unit:rho_split = |corr(z_hat(A), z_hat(B))|(440 仓,符号任意);另记 A/B 与全子集 s0 轨道的 |corr| | 轨道是否由共享因子/多单元支持而非单单元噪声 |
| **E-TIME** | split_time:a_w1, a_w2, |Δa|, q_w2/q_w1, 每仓 ll | 前后半窗参数稳定性 |
| **E-T720** | long_t vs main seed0:Δa, q 比, corr(z_hat_720[:440], z_hat_440) | 拉长窗 q 收缩与参数漂移 |
| **E-RES50** | bin50 vs main seed0:a_50、由 a_250 的 OU 采样预言 a_250^0.2、|Δa|;q 预言 q_250(1−a_50²)/(1−a_250²) 与比值;平稳方差 q/(1−a²) 一致性;corr(5 仓块均 z_50, z_250);C 向量相关;median(b_50 − b_250 − log 5)(应≈0) | 5× 细分辨率下同一潜态的尺度一致性 |
| **E-PRED** | pred 网格:评价窗 280 仓、1 步、N_GRID_MAX=200、MC_DRAWS=256;四个预测器:K1(本臂拟合 + 子集 fit+eval 因果滤波)、S0(fit 窗均率齐次 Poisson)、EWMA(冻结半衰期选择 + 因果状态)、K4-FULL(bin250 冻结 k=4 全 panel 参数,全 panel 历史滤波,pmf 限子集单元);NLL = `-log(pmf[u, min(y,200)])`,末格为尾事件;记 mean_nll、per-unit/per-bin、Δvs 各基线、K1<S0 的仓比例、预测均值比 ΣE_pred/Σy | 拟合潜态是否有 held-out 预测增益 |

预测器约定:

- 一步因果:预测 eval 第 j 仓用滤波到 j−1 仓的后验,`_propagate_gaussian(·, horizon=1)` 后 `_pmf_from_gaussian`(Poisson 混合,MC 256)。
- MC 种子:`int(sha256('pred|{animal}|{label}|j{j}').hexdigest()[:12], 16) % 2**31`,label ∈ {K1-CAP, K1-FREE, K4-FULL};S0/EWMA 精确无 MC。
- K1/K4 预测均值:`dt·exp(b_u + C_u m_pred + 0.5 C_u P_pred C_uᵀ)`;S0:`dt·rate`;EWMA:`mubar + (S_{j-1} − mubar)(1−α)`。
- pred cell 的 K1 拟合与 main seed0 逐位一致性记录在 `main_seed0_bitwise_match`。

## 5. 可用性判据(预冻结,主臂 F-CAP)

| 判据 | 内容 |
|---|---|
| **U1-FIT** | main 42 cell:finite 比例 = 1.0 且 converged 比例 ≥ 0.90 |
| **U2-SEED** | F-CAP:seed_min_abs_corr ≥ 0.80 于 ≥5/7 动物 |
| **U3-TRACK** | F-CAP:rho_split ≥ 0.80 于 ≥5/7 动物 |
| **U4-PRED** | F-CAP:Δ(K1 − S0) < 0 于 ≥5/7 动物 |
| **U5-TIME** | F-CAP:|a_w1 − a_w2| ≤ 0.05 于 ≥5/7 动物 |
| U6-RES50(参考) | F-CAP:|a_50 − a_250^0.2| ≤ 0.02 于 ≥5/7 动物(不影响裁决) |
| U7-T720(参考) | F-CAP:|a_720 − a_440| ≤ 0.05 于 ≥5/7 动物(不影响裁决) |
| U8-CAP(描述) | hit_cap 次数与配对 |Δa|(无阈值) |

**裁决规则**:U1–U5 全过 → `usable_within_scope`;U1 过且 U2–U5 中 ≥3 项过 → `partially_usable`;其余 → `not_usable`。无论裁决为何,非收敛/贴帽 cell 如实归档不丢弃;本阶段输出 `scored=false, promotion="none"`,不是 promotion 证据。

## 6. 预探测(设计依据,非结果)

在冻结协议前以探测种子(`fit_plds` 默认 `jitter` 初值)对 w≥1.0 子集做的摸底(种子 ≠ 协议 `fit_seed`,数字仅用于成本/行为设计):

| 动物/分辨率 | 臂 | 耗时 s | conv | 迭代 | ll | â | q̂ |
|---|---|---|---|---|---|---|---|
| PL050 bin250 (19u) | F-CAP | 0.5 | True | 15 | -16014.64 | 0.94289 | 0.11173 |
| PL050 bin250 (19u) | F-FREE | 0.58 | True | 18 | -16014.83 | 0.94201 | 0.11319 |
| KS043 bin250 (4u) | F-CAP | 0.32 | True | 9 | -3391.7 | 0.88863 | 0.19906 |
| KS043 bin250 (4u) | F-FREE | 0.37 | True | 9 | -3391.2 | 0.88239 | 0.20861 |
| PL033 bin250 (5u) | F-CAP | 5.2 | **False** | 150 | -6433.94 | 0.993 | 0.01536 |
| PL033 bin250 (5u) | F-FREE | 5.61 | True | 159 | -6434.55 | 0.99446 | 0.01238 |
| PL050 bin50 | F-CAP | 8.33 | True | 49 | -34978.43 | 0.99432 | 0.01125 |
| PL050 bin50 | F-FREE | 1.61 | True | 7 | -34927.37 | 0.9004 | 0.18885 |
| KS043 bin50 | F-CAP | 3.89 | True | 22 | — | 0.9698 | 0.05908 |
| PL033 bin50 | F-CAP | 24.75 | False | 150 | — | 0.995 | 0.00115 |
| PL033 bin50 | F-FREE | 16.53 | True | 96 | — | 0.9985 | 0.00326 |

预探测确立:(a) 单拟合 bin250 ≤6 s、bin50 ≤25 s,140 cells 并行分钟级;(b) 真实数据即出现近单位/贴帽/不收敛(PL033),端点必须记录 converged/iterations/hit_cap/距离帽的距离;(c) bin50 与 bin250 的 â 不同量纲(dt 5×),只通过 a_250^0.2 与平稳方差对照解读。

## 7. 验收门(预冻结)

| 门 | 内容 |
|---|---|
| G-DATA | 逐动物重算 fitmeta/npz/panel 文件 SHA 与 Y SHA;bin50→bin250 块和一致;由冻结 C 与 fit_counts 重算 w、强单元集、对半划分与协议一致;逐 cell 重算 Y 的 SHA/shape/sum 与 cell 记录一致 |
| G-FIN | 全部拟合参数/z_hat 有限;pred pmf 行和误差 < 1e-9;全部 NLL/Δ/均值比有限;非收敛 cell 记录归档 |
| G-REPRO | 3 个确定性 cell(含 1 个贴帽非收敛 main、1 个 split_time、1 个 pred)在全新进程独立重跑,拟合字段与预测 mean_nll/Δ 逐位一致 |
| G-PROTO | 协议文件 SHA 等于钉死常量;140 cell JSON 的 `protocol_sha256`/`protocol_recalculated_sha256` 均一致;`aggregate` 重算与落盘 score JSON 完全一致(除时间戳) |

## 8. 成本与边界

- 运行:4–5 个并行 worker 分钟级(预探测推算);内存小(最大 bin50 2200×19)。
- 不做:新拟合器/新参数化(只验证冻结拟合器);2D 多因子辨识;任何 promotion/scored 结论;m8 长窗 unit 映射(用 bin50 同数据替代)。
- 输出:`results/magi_hg/m8_rwplds_real_cells/*.json`(140)、`results/magi_hg/m8_rwplds_real_score.json`、`results/magi_hg/m8_rwplds_real_validation.json`、中文结果报告 `docs/MAGI_HG_M8_RWPLDS_REAL_RESULTS.zh-CN.md`。
