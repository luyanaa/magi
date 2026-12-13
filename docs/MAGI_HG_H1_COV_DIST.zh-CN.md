# MAGI-HG H1-Cov-Dist｜联合密度与边缘校准冲突的分布与方向谱机制检验（MSC01/02）

[预冻结协议](../results/magi_hg/h1_cov_dist_v1_protocol.json) · [执行锁](../results/magi_hg/h1_cov_dist_v1_execution_lock.json) · [单次运行器](../experiments/magi_hg_round/h1_cov_dist.py) · [离线审计器](../experiments/magi_hg_round/h1_cov_dist_audit.py) · [单测](../tests/test_magi_hg_h1_cov_dist.py) · [实测归档](../results/magi_hg/h1_cov_dist_v1_results.json) · [审计回执](../results/magi_hg/h1_cov_dist_v1_audit.json)

## 核心裁决

在 `sub-MSC01`、`sub-MSC02`（40 个 OpenNeuro ds000224 冻结对象、`3,085,721,295` 字节、`/tmp` 单次流式提取后逐扫描删除、零原始信号落盘、`scored=false`、`promotion=none`、`retrospective=true`）全部 **12 个目标日**（`ses-func05..10`）上，全参数仅由受试者自身 `ses-func01..04` 留一日交叉验证因果拟合，并**对称**同时应用于 `corr_own` 与 `corr_swap`：

1. **主要结论：此前 `H1-Cov-Cal` 揭示的“等比例方差膨胀（`gauss_cal_q90`）覆盖率升至 92.30% 却显著恶化联合 NLL（`+0.096682 nat`）”之冲突，并非不可调和的固有上限，而是源于方向特征值谱压缩过度（各向异性失配）与多维重尾特性，而非标量时变异方差。**
2. **方向谱幂律校准（`dir_spec_cov90` / `dir_spec_mle`：$Q_{\mathrm{spec}} = U \operatorname{diag}(c \lambda^\gamma) U^\top$）获得全局最低联合 NLL，同时解决覆盖率缺口并放大个体相关匹配优势：**
   - 在 `corr_own` 上，`dir_spec_cov90` 将联合 NLL 从高斯未校准 `1.046445` 压低至 **`1.000622`**（等权配对差 **`-0.042401`**，`MSC01: -0.039743`、`MSC02: -0.045060`），同时将 90% 边缘覆盖率由 `83.08%` 提升至 **`92.98%`**（`+0.0966`）并降低 Energy（`16.4899` vs `16.5522`）与协方差 RMSE（`0.46767` vs `0.47610`）。
   - 在特征值谱校正下，个体相关匹配优势 `corr_own - corr_swap` 由高斯的 `-0.028250` 扩大至 **`-0.041553`**（`MSC01: -0.034269`、`MSC02: -0.048838`），并在 Energy（`-0.03833`）与协方差误差（`-0.02280`）上取得同步净胜。
   - **边界透明披露**：基线 CV 中 `corr_own` 的谱指数 $\gamma$ 在两名受试者均触及预注册区间上界 `[0.4, 1.6]` 的 **`1.6`**（`local` 上分别为 `1.1971` 与 `1.2452`），反映主方向相对小噪声特征方向需要显著高于线性混合的特征值动态范围。
3. **多元 Student-$t$（`student_t_mle` / `student_t_cov90`）同样打破密度–覆盖率互斥**：
   - 基线因果估计自由度 $\nu_{\mathrm{MLE}} \approx 12.27$（MSC01）/ $21.46$（MSC02）；`corr_own__student_t_cov90` 同步实现更低 NLL（**`-0.014636`**，`1.033681`）、更低 Energy（**`-0.03980`**，`16.4846`）、更高 90% 覆盖率（**`92.30%`**）与更低协方差 RMSE（**`-0.05971`**，`0.40845`）。在纯 `local` 基座上，`student_t_mle` 同样稳定降低 NLL（**`-0.022809`**）。
4. **局部时变波动率假设（`hetero_local`）效果微弱且不稳定**：基于上下文尾部 6 帧与全窗 26 帧新息方差比的对数尺度调制在 `corr_own`（`-0.001330`）与 `local`（`+0.002176`）上近乎中性甚至略微恶化 Energy 与覆盖率，不支持将单纯标量时变异方差作为主要冲突机制。

---

## 一、全矩阵评分总览（12 目标日等权汇总与三项主结构对比）

| 基础协方差 | 分布 / 校准族 | 联合 NLL (↓) | Energy Score (↓) | 空间 Variogram (↓) | 时间 Variogram (↓) | 90% 覆盖率 (目标 90%) | 协方差矩阵 RMSE (↓) |
|---|---|---:|---:|---:|---:|---:|---:|
| `local` | `gauss_raw` | 1.124242 | 16.5605 | **0.83199** | **0.60247** | 83.08% | 0.46709 |
| `local` | `gauss_cal_q90` | 1.164098 | 16.4672 | 0.88124 | 0.66723 | 92.30% | 0.39752 |
| `local` | `student_t_mle` | **1.101801** | 16.5180 | 0.83168 | 0.61076 | 86.67% | 0.44221 |
| `local` | `student_t_cov90` | 1.102835 | 16.4874 | 0.87375 | 0.65859 | 92.30% | 0.39515 |
| `local` | `hetero_local` | 1.124235 | 16.4565 | 0.83480 | 0.60347 | 86.12% | 0.45009 |
| `local` | `dir_spec_mle` | 1.130888 | **16.4523** | 0.85828 | 0.66616 | 91.49% | 0.35226 |
| `local` | `dir_spec_cov90` | 1.130945 | 16.4653 | 0.86869 | 0.68135 | 92.65% | **0.34744** |
| `corr_own` | `gauss_raw` | 1.046445 | 16.5522 | **0.83329** | **0.60247** | 83.08% | 0.47610 |
| `corr_own` | `gauss_cal_q90` | 1.142270 | **16.4603** | 0.88284 | 0.66723 | 92.30% | 0.41021 |
| `corr_own` | `student_t_mle` | 1.029311 | 16.6495 | 0.84568 | 0.61216 | 81.82% | 0.48289 |
| `corr_own` | `student_t_cov90` | 1.033681 | 16.4846 | 0.87643 | 0.65988 | 92.30% | **0.40845** |
| `corr_own` | `hetero_local` | 1.044003 | 16.6055 | 0.84591 | 0.60440 | 80.87% | 0.48838 |
| `corr_own` | `dir_spec_mle` | 1.001956 | 16.5011 | 0.85383 | 0.72488 | 93.20% | 0.47401 |
| `corr_own` | `dir_spec_cov90` | **1.000622** | 16.4899 | 0.85024 | 0.71759 | 92.98% | 0.46767 |
| `corr_swap` | `gauss_raw` | 1.080456 | 16.5540 | **0.83417** | **0.60247** | 83.08% | 0.48346 |
| `corr_swap` | `gauss_cal_q90` | 1.163094 | **16.4624** | 0.88095 | 0.66723 | 92.30% | 0.42118 |
| `corr_swap` | `student_t_mle` | 1.065565 | 16.6513 | 0.84454 | 0.61216 | 81.82% | 0.48748 |
| `corr_swap` | `student_t_cov90` | 1.069246 | 16.4876 | 0.87482 | 0.65988 | 92.30% | **0.41949** |
| `corr_swap` | `hetero_local` | 1.082312 | 16.6071 | 0.84476 | 0.60440 | 80.87% | 0.49342 |
| `corr_swap` | `dir_spec_mle` | 1.053267 | 16.5063 | 0.83881 | 0.73328 | 92.78% | 0.48465 |
| `corr_swap` | `dir_spec_cov90` | **1.052778** | 16.4950 | 0.83623 | 0.72398 | 92.55% | 0.47590 |

---

## 二、配对关键对照（按受试者 6 日差中位数再等权）

| 对照 | `MSC01` NLL 差 | `MSC02` NLL 差 | 等权 NLL 差 | 等权 Energy 差 | 等权 Coverage90 差 | 等权 Cov RMSE 差 |
|---|---:|---:|---:|---:|---:|---:|
| `corr_own__gauss_cal_q90` vs `corr_own__gauss_raw` | +0.130458 | +0.062907 | +0.096682 | −0.09001 | +0.0919 | −0.05815 |
| `corr_own__student_t_mle` vs `corr_own__gauss_raw` | −0.028858 | −0.009356 | −0.019107 | +0.09508 | −0.0124 | +0.00468 |
| `corr_own__student_t_cov90` vs `corr_own__gauss_raw` | −0.023501 | −0.005770 | **−0.014636** | **−0.03980** | **+0.0919** | **−0.05971** |
| `corr_own__hetero_local` vs `corr_own__gauss_raw` | −0.003819 | +0.001160 | −0.001330 | +0.05333 | −0.0223 | +0.00827 |
| `corr_own__dir_spec_mle` vs `corr_own__gauss_raw` | −0.036030 | −0.045343 | −0.040687 | −0.00630 | +0.0994 | +0.00421 |
| `corr_own__dir_spec_cov90` vs `corr_own__gauss_raw` | **−0.039743** | **−0.045060** | **−0.042401** | **−0.01968** | **+0.0966** | −0.00318 |
| `corr_own__gauss_raw` vs `corr_swap__gauss_raw` | −0.025664 | −0.030835 | −0.028250 | −0.00416 | +0.0000 | −0.00716 |
| `corr_own__student_t_cov90` vs `corr_swap__student_t_cov90` | −0.029815 | −0.032972 | −0.031393 | −0.00431 | +0.0000 | −0.01199 |
| `corr_own__dir_spec_cov90` vs `corr_swap__dir_spec_cov90` | −0.034269 | −0.048838 | **−0.041553** | **−0.03833** | +0.0040 | **−0.02280** |

---

## 三、单次执行与离线审计核验

离线审计命令 `python -m experiments.magi_hg_round.h1_cov_dist_audit` 已在纯离线沙盒内全部通过，并生成[审计回执](../results/magi_hg/h1_cov_dist_v1_audit.json)：
- **数据源与零落盘核验**：40/40 GET 正文 SHA-256 与冻结 [H1-Cov 档案](../results/magi_hg/h1_cov_v1_results.json) 完全逐字节一致；20/20 去 NSS 脑区时间矩阵摘要与冻结[执行锁](../results/magi_hg/h1_cov_v1_execution_lock.json) 完全一致；`day_rows=12`、`scored=false`、`promotion="none"`。
- **稠密 Cholesky 数值交叉验证**：在所有 12 个目标日构造独立 `400x400` 稠密路径协方差与 Cholesky 分解核对三角形新息白化法，`max_dense_nll_diff_gauss = 4.44e-16`、`max_dense_nll_diff_student_t = 4.44e-16`；单测中零均值/非零均值折叠-$t$ 解析期望对 `scipy.integrate.quad` 误差 `<= 1e-10`。
- **对称基线参数合规核验**：`calibration` 仅存在 `local` 与 `corr_own` 两组键，`corr_swap` 严格复用接受者自己的 `corr_own` 基线拟合参数，零 `ses-func05..10` 信息泄漏。
