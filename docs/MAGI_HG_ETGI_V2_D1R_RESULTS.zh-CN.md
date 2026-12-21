# MAGI-HG ETGI v2 D1-R Phase 1 结果报告（`d=1 Exp-Poisson` 恢复机制隔离）

**状态**：Phase 1 已冻结运行、独立验证并评分；`scored=false`、`promotion="none"`、`p1_authorized=false`、`p2_authorized=false`、`v1_preserved_failed=true`、`d1_preserved_failed=true`；未运行 Phase 2、未修改任何既有 `v1/P0/D1` 文件、未执行 git commit/push。

---

## 1. 总门与合规摘要

来自 [etgi_v2_d1r_score.json](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/results/magi_hg/etgi_v2_d1r_score.json) 与 [etgi_v2_d1r_validation.json](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/results/magi_hg/etgi_v2_d1r_validation.json)：

| 门控 | 结果 | 说明 |
|---|---|---|
| `V1-PRESERVE` / `P0-PRESERVE` / `D1-PRESERVE` | **PASS** | `v1`（11 项）、`P0`（15 项）、`D1`（4 项，含历史 FAIL）SHA-256 全部未变 |
| `D1R-PROTOCOL` | **PASS** | `protocol_sha256`、`design_sha256`、`plan_sha256` 与全部常量严格匹配 |
| `D1R-COMPLETE` | **PASS** | R0 全项 + 精确 `310/310` 唯一拟合记录（`R1=10, R2=40, R3=120, R4=60, S1_T=40, S1_M=40`） |
| `D1R-R0-ORACLE` | **PASS** | `mpmath` 50 位、PyTorch float64 autograd、FD、网格收敛、规范不变性、MC 矩全通过 |
| `D1R-NUMERIC` | **PASS** | `310/310` 拟合 `ok=true`（Laplace 全部通过统一 Mode 误差证书，Grid 全部 `max_boundary_mass <= 1e-6`，零 `RuntimeWarning`，零 `grid_widened`）；`309/310` `optimizer_success=true`（唯一例外见第 5 节） |
| `D1R-VALIDATION` | **PASS** | `15/15` 独立复算校验通过，`errors=[]`，`raw_nonfinite_count=0`，总耗时 `80.51s` |

协议指纹：`protocol_sha256 = a59aa94f4413d1b841b496469214c7eaa96dabce4825cec113a28d12c69cf8ce`，`design_sha256 = af2c091901ea2fa2ff14ec007af9e7131ffdacd100283d22e77cbb5ea14ecada`。

---

## 2. R0 数值与精确参考预言机（全项通过）

- **`mpmath` 50 位精度核验 Mode 误差证书**（3/3 PASS）：
  - `hi_snr_unit`（5 iter）：`mode_z_max_err = 1.85e-16`，`obj_abs_err = 5.37e-15`，`true_f_gap = 9.29e-31`，`nd_err = 1.67e-30`，`step_inf = 3.33e-16`，`scaled_grad = 2.13e-16`。
  - `d1_sparse_unit`（4 iter）：`mode_z_max_err = 8.50e-17`，`obj_abs_err = 9.42e-14`，`true_f_gap = 2.96e-32`，`nd_err = 4.29e-32`，`step_inf = 1.16e-16`，`scaled_grad = 5.96e-17`。
  - `stiff_q1e4_canon`（2 iter）：`mode_z_max_err = 3.95e-19`，`obj_abs_err = 1.61e-14`，`true_f_gap = 1.37e-33`，`nd_err = 6.20e-35`，`step_inf = 9.23e-20`，`scaled_grad = 6.22e-20`。
- **解析梯度校验（3/3 PASS）**：
  - PyTorch float64 autograd vs Numba 解析 Laplace 梯度：`canonical_c0_stat` `4.11e-15`，`unit_pinf_stat` `3.32e-15`，`unit_pinf_r4_N5` `4.11e-14`（阈 `1e-7`）。
  - Laplace 中心 FD 相对误差：`2.13e-8` 至 `5.99e-8`（阈 `1e-5`）。
  - Grid Fisher 恒等式解析梯度 vs 中心 FD 相对误差：`4.25e-9` 至 `2.37e-8`（阈 `1e-6`）。
- **网格收敛与规范不变性（2/2 PASS）**：
  - `161 / 251 / 401` 节点逐 cell 似然差：`hi_snr = 0.00e+00`，`d1_sparse = 9.47e-17`；`max_boundary_mass` 均 $\le 4.27\times 10^{-26}$。
  - 双规范严格观测等价：`lap_gauge_diff` 为 `4.55e-13` / `2.27e-13`，`grid_gauge_diff` 为 `0.00e+00` / `1.71e-13`。
  - 独立 $Q\to 0$ 退化核验（`hi_snr canonical_c0, T=50`）：`Q=0.360, 0.090, 0.010, 0.001` 下 `delta_lap` 单调趋零（`+1.586e-1, +8.609e-2, +7.355e-3, +1.463e-4`），证实零常数偏移错误。
- **200,000 样本蒙特卡洛闭式矩校验（2/2 PASS）**：
  - `hi_snr`（平稳均值 `[2.447, 3.299, 2.432]`，潜态方差占比 `40.9%–64.9%`）：`mu_rel=0.0039`, `cov0_rel=0.0137`, `lag_z <= 2.65`, `lag_rb_rel <= 0.0148`。
  - `d1_sparse`（平稳均值 `[0.245, 0.121, 0.537]`，潜态方差占比 `2.0%–9.6%`）：`mu_rel=0.0062`, `cov0_rel=0.0045`, `lag_z <= 1.78`, `lag_rb_rel <= 0.0470`（原始 Poisson lag-4 相对误差为 `0.6643`，直接体现了低 SNR 下即使 20 万样本原始滞后 4 估计也被散粒噪声主导）。

---

## 3. 核心科学发现：D1 的真正主因被彻底拆解

### 发现 A：修复 Mode 证书 + 稳定性约束 + 自然尺度初值后，数值与优化问题几乎完全消失
- `310/310` 拟合全部通过严格数值证书，零 Hessian 失败、零指数溢出、零 `Q->1e-4` 坍缩；
- **R3 的 120 条拟合中 `boundary_hits = 0/120`！**
- 一旦去掉原 D1 的爆炸扰动、宽盒界和无稳定约束 `A`，**`canonical_c0` 与 `unit_pinf` 两种规范在 `truth`/`local` 初值下收敛至完全同一最优点**（`max |A_hard - A_truth| <= 2.9e-8` 覆盖全部 `hi_snr` 与 `d1_sparse canonical_c0`；仅 `d1_sparse unit_pinf hard` 下因符号翻转出现 2 个多模态局部极小值：`s=200 laplace` `-365.103 vs -364.823`、`s=204 grid` `-395.802 vs -395.064`）。

### 发现 B：低计数稀疏区间下，Laplace 存在**不随样本量 $T$ 或轨迹数 $N$ 消失的系统性渐近不一致偏差**（最重大发现）

在完全相同的数据与初值上直接对比 **Laplace MLE** 与 **精确 1D Grid MLE**（`unit_pinf`，`local` 初值，各 5 seeds 中位数）：

| 条件（真值） | 引擎 | `A` 中位（偏差） | `C_0` 中位 | `b_0` 中位 | `A_abs` | `C_rel` | `sV` | `sC` | `V0->1e-4` |
|---|---|---|---|---|---|---|---|---|---|
| **`hi_snr` `S1_T T=5000`** (`A=0.800, C_0=0.750, b_0=2.000`) | Grid | `0.7980` (`-0.002`) | `0.748` | `2.005` | `0.011` | `0.021` | `0.097` | `0.059` | — |
| | Laplace | `0.7947` (`-0.005`) | `0.749` | `2.004` | `0.009` | `0.019` | `0.099` | `0.060` | — |
| **`d1_sparse` `S1_T T=5000`** (`A=0.500, C_0=0.600, b_0=-0.200`) | Grid | **`0.4932`** (`-0.007`) | **`0.593`** | **`-0.194`** | **`0.018`** | **`0.168`** | **`0.051`** | **`0.024`** | — |
| | Laplace | **`0.3246`** (`-0.175`) | **`0.825`** | **`-0.349`** | **`0.175`** (**9.7×**) | **`0.321`** | **`0.135`** | **`0.074`** | — |
| **`hi_snr` `R4 N=50`** (`A=0.800, V_0=0.400, \mu_0=0.700`) | Grid | `0.8041` (`+0.004`) | `0.754` | `2.003` | `0.004` | `0.010` | `0.063` | `0.048` | `0/5` |
| | Laplace | `0.8011` (`+0.001`) | `0.755` | `2.003` | `0.006` | `0.012` | `0.070` | `0.053` | `0/5` |
| **`d1_sparse` `R4 N=50`** (`A=0.500, V_0=0.450, \mu_0=0.600`) | Grid | **`0.5003`** (`+0.000`) | **`0.597`** | **`-0.199`** | **`0.017`** | **`0.066`** | **`0.034`** | **`0.020`** | **`0/5`** |
| | Laplace | **`0.3320`** (`-0.168`) | **`0.818`** | **`-0.320`** | **`0.168`** (**9.9×**) | **`0.339`** (**5.1×**) | **`0.163`** | **`0.087`** | **`5/5`** |

**路径 $\Delta_{\mathrm{Laplace}}(\theta) = \ell_{\mathrm{Lap}}(\theta) - \ell_{\mathrm{ref}}(\theta)$ 直接给出因果铁证**（`t=0` 真值 → `t=1` $\hat\theta_{\mathrm{Lap}}$，5 seeds 中位数）：
- `R3 hi_snr`：`[+0.572, +0.565, +0.597, +0.627, +0.652]`（几乎平坦，斜率仅 `+0.080` nats）；
- `R2 d1_sparse`（固定真值动力学仅拟合 $C, b$）：`[+0.586, +0.627, +0.687, +0.931, +1.216]`（陡升 **`+0.630` nats**）；
- `R3 d1_sparse`（联合拟合 $A, C, b$）：`[+0.586, +0.833, +1.131, +1.476, +1.863]`（陡升 **`+1.277` nats**）。

这证明：尽管每时间步基线 $\Delta_{\mathrm{Laplace}}(\theta^\star)/(NT)$ 在两个锚点几乎相等（`hi_snr` `+2.82e-3` 至 `+2.91e-3`、`d1_sparse` `+2.89e-3` 至 `+2.92e-3` nats/step），但在高 SNR 下它对 $\theta$ 几乎是常数（垂直平移不移动最优点）；而在低计数稀疏区（`~0.25 spikes/bin`），它对 $(A, C, b)$ 存在陡峭的虚假梯度，系统性地**拉低 $A$（约 `-0.17`）、抬高 $C_0$（约 `+37%`）、压低 $b_0$（约 `-0.13` 至 `-0.15`）并诱发 `V0` 坍缩（`d1_sparse N=50` 中 Laplace `5/5` 贴 `1e-4`，Grid `0/5`）**。

更值得注意的是：在 `S1_T d1_sparse T=5000` 下，Laplace 靠放大 $C_0$ 与压低 $b_0, A$ 补偿了静态边缘矩，使得平稳恢复门竟然也达到 `5/5`（`sM=0.045, sV=0.135, sC=0.074, causal_joint_nll_abs_gap=0.0011`），但其核心动力学参数 $A$ 偏低 **35%**（`0.3246` vs `0.5000`）。

### 发现 C：R0–R4 Oracle Ladder 与三分解完整定位（`T=200, M=3`）

- **R1（真实潜态已知，Convex Poisson GLM 统计地板）**：
  - `hi_snr`：`5/5` 达标（`C_rel=0.056, b_rel=0.019, sM=0.049, sV=0.108, sC=0.063, lag1=0.080`）。
  - `d1_sparse`：**即使给定真实潜态 $z_{1:T}$**，仍然 **`0/5`** 达标（`C_rel=0.191, b_rel=0.171, sM=0.185, sV=0.181, sC=0.093, lag1=0.375`）——定量确认原 D1 的 `T=200, M=3` 低计数配置本身低于统计恢复下限。
- **R2（隐藏潜态、固定真值动力学，`unit_pinf`）**：
  - `hi_snr`：Grid 与 Laplace 均 `3/5` 达标（`C_rel`: `0.061` vs `0.065`，`sV`: `0.200` vs `0.221`），`truth`/`local` 初值完全一致。
  - `d1_sparse`：均 `0/5` 达标，且 Laplace 已出现明显推断偏差（`C_rel`: Grid `0.389` vs Laplace `0.550`，`sV`: `0.199` vs `0.307`）。
- **R3 三分解中位数（`unit_pinf, local`）**：
  - `hi_snr`：`E_stat(A)=0.0207`, `E_inf(A)=0.0031`, `E_opt(A)=0.0000`；`E_stat(C)=0.0695`, `E_inf(C)=0.0025`, `E_opt(C)=0.0000`（统计误差占绝对主导，Laplace 偏差仅为统计误差的 1/7 至 1/28）。
  - `d1_sparse`：`E_stat(A)=0.3329`, `E_inf(A)=0.2033`, `E_opt(A)=0.0000`；`E_stat(C)=0.4358`, `E_inf(C)=0.4325`, `E_opt(C)=0.0000`（**统计误差与 Laplace 推断偏差同量级，优化误差为 0**）。
- **R4（多轨迹初态恢复，`unit_pinf, local`，`N=1, 10, 50`）**：
  - `hi_snr`：CRLB 在 `N=1` 不可逆（`min_eig=-0.233`），`N=10` 恢复可逆（`std(mu0)=0.283, std(log_sigma_V0)=0.318`），`N=50` 收紧至 `(0.117, 0.152)`；`V0->1e-4` 坍缩率在 Laplace 下由 `N=1: 5/5` 降至 `N=10: 1/5` → `N=50: 0/5`（Grid 全程 `0/5`），`init` 严格达标率由 `0/5` 升至 `2/5`（`stat` 升至 `5/5`）。
  - `d1_sparse`：Grid 下 `N=1→10→50` 使 `A_abs` 从 `0.166→0.059→0.017`、`stat` 从 `0/5→5/5→5/5`、`V0->1e-4` 为 `0/5`，但即便在 `N=50` 下 `CRLB std(log_sigma_V0)=0.506`（仍偏宽，Grid 中位 `V0=0.0003`）；而 Laplace 在 `N=50` 下仍 **`5/5` 坍缩到 `1e-4`** 且 `A` 偏差达 `-0.168`。
- **S1 单轴 Scaling（`unit_pinf, local`）**：
  - **`S1-T`**（固定 `M=3`）：随 $T=200\to 1000\to 5000$，Grid 下 `hi_snr` `A_abs`: `0.021→0.008→0.011`, `C_rel`: `0.070→0.040→0.021`, `recS`: `3/5→2/5→5/5`；`d1_sparse` Grid `A_abs`: `0.333→0.066→0.018`, `C_rel`: `0.436→0.301→0.168`, `recS`: `0/5→2/5→5/5`（而 Laplace 停留在 `A_abs=0.175, C_rel=0.321` 的系统偏差平台上！）。
  - **`S1-M`**（固定 `T=200`）：增大 $M=3\to 8\to 16$ 显著压低 **`d1_sparse` 的 `A_abs`**（Grid：`0.333→0.114→0.040`；Laplace：`0.314→0.116→0.053`），**甚至显著缩小了 Laplace 推断偏差**（因每个时间步累计更多计数，单步后验更接近高斯！`M=16` 下 `A_abs` Laplace `0.053` vs Grid `0.040`！）。但固定 `T=200` 下 $M$ 增大也使参数量增多，各神经元单独的 `b/C` 估计方差受单条 200 帧采样波动限制，`sM/sV` 最大相对误差仍 `>0.30`（`recS=0/5`），印证“加观测神经元解决可观测性与 Laplace 高斯化，加时长 $T$ 解决单个神经元统计一致性”。

### 发现 D：真实因果预测 NLL 与旧单变量静态 NLL 的对照
- `causal_joint_nll_abs_gap` 在 `d1_sparse`（`R3` Grid `0.0052`、`S1_T T=5000` Laplace `0.0011`）上同样极小——即使 $A$ 偏低 `-35%`、$C_0$ 偏高 `+37%`——证明**即便升级为严格因果时序联合 NLL，低计数区间下依然存在“预测近乎等价、潜态动力学参数严重失真”的真实分离**，不再只是旧单变量静态 NLL 的假象。

---

## 4. 异常记录审计（透明披露）

- `310` 条记录中唯一 `optimizer_success=false` 记录为 `S1_T|d1_sparse|unit_pinf|local|N=1|T=5000|M=3|s=203|grid`：`scipy L-BFGS-B` 返回 `ABNORMAL:`（`nit=16, nfev=51, kkt=4.33e-5, n_eval_failures=0, bmass=2.21e-23`），但其似然已高于真值 `+2.589 nats`（与同组 `s=202` 的 `+2.080 nats` 一致），且参数准确（`A=0.482, C=[0.637, 0.469, -0.335]`，最大相对误差 `0.113`）。属于 `L-BFGS-B` 在 `ftol=1e-14` 接近极值时的正常线搜索早停，无数值或边界异常。

---

## 5. 对 Phase 2 的建议（待用户拍板）

Phase 1 已将 `d=1 Exp-Poisson` 的全部核心机制彻底查清，**可以授权设计 Phase 2，但建议按以下发现调整优先级**：

1. **高计数 / 高观测覆盖（`M >= 16` 或 `hi_snr`）与低计数稀疏（`d1_sparse, M=3`）必须分道建模**：**不要再用纯一阶 Laplace MLE 在低计数稀疏神经脉冲上宣称动力学参数可恢复**（已证明即使 $T=5000$ 或 $N=50$ 仍存在约 `-35%` 的系统性 $A$ 偏差与 `V0` 坍缩）；低计数场景应优先考虑 **高阶近似（如 AGHQ / Laplace+二阶修正 / SMC/粒子 MLE / 变分或小维网格）**，或明确标定有效计数阈值（`hi_snr` 或大 $M$）作为 Laplace 合法适用域。
2. **Phase 2 扩展建议**：
   - 将 `hi_snr` 与 `d1_sparse` 双锚点延续到 **`d=2`、`Exp-NB`**（重点隔离 `r` 与潜态方差耦合，并用 **AGHQ/MC 参考**替代 1D 网格检验 `d=2` 下的推断偏差）；
   - 对 **`softplus_nb / gain_softplus_nb / exp_linear_nb`**（R5），先在模式求解期分离 **Fisher/Gauss-Newton 步** 与仅在精确 $H\succ 0$ 处计算 $\log\det H$ 的验收逻辑，显式测绘非对数凹区域的不可行边界。
3. **本轮停止边界**：等待用户审阅本报告后，再决定 git commit/push 与是否启动 Phase 2。
