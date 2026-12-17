# MAGI-HG P2 多维漂移（Multidimensional Drift）设计（2-cell 仿真 → 250 ms 真实强单元子集 → 7 动物 panel）

状态：设计稿冻结候选；`scored=false`，`promotion="none"`。本文件先于任何真实数据拟合写定；所有门限与分支判据在此冻结并逐字写入 `results/magi_hg/p2_multidimensional_drift_protocol.json`。冻结后不得修改；所有输出 JSON 必须携带 `scored=false`、`promotion="none"`。

## 0. 问题与边界

P2 检验：在 250 ms bin 计数上，**跨单元共享的 2 维潜态（d=2）截距漂移**是否可由 2-cell 最小结构辨识，以及真实 7 动物强单元子集更支持 OU 均值回复还是随机游走（RW）截距漂移。

- 主模型：共享潜态 $z_t\in\mathbb{R}^2$，观测 $y_{j,t}\sim\mathrm{Poisson}(dt\cdot\exp(b_j+(C z_t)_j))$，$dt=0.25$，$j=1,\ldots,n$；$b_j$ 为静态截距。
- 动态双对照：
  - **OU2**：$z_{t+1}=a z_t+\epsilon_t$，$\epsilon_t\sim N(0,Q)$，$a\in(0,0.999)$，稳态初值 $z_0\sim N(0,V_0)$，$V_0=Q/(1-a^2)$。
  - **RW2**：$z_{t+1}=z_t+\epsilon_t$，$\epsilon_t\sim N(0,Q)$，$a\equiv1$，$z_0\sim N(0,10^{-8}I_2)$。
  - 两者共享 $Q=\mathrm{SPD}_2$（下三角 Cholesky 参数化）与 $C$ 固定规则；RW2 比 OU2 少 1 个参数（$n+3$ vs $n+4$）。
- 不做：外部验证/新队列、k=1 RW-PLDS 的重复或扩张、已有归档结果重解释、任何 scored/promotion、真实数据上的阈值后调。M8 的 k=1 RW-PLDS 真实结果已被判 `not_usable`；本轮是独立的 d=2 结构化模型，不覆盖也不修补该归档结论。
- 与 P1 的关系：P1 Joint Stochastic Realization 是 6 鼠 k=4 联合随机实现；P2 是其后的新问题，不复用 P1 端点或门限。

## 1. 数据、队列与披露

### 1.1 7 动物 panel（固定顺序）

`animals_order = ("CSH_ZAD_025", "DY_009", "DY_016", "KS043", "PL033", "PL050", "UCLA048")`。该顺序与冻结模块 `p2_cosmoothing.ANIMALS` 逐项一致，并在协议中显式冻结、在 `check` 中校验。

- 主分辨率：250 ms；fit 窗 `[0,440)`（110 s），eval 窗 `[440,720)`（70 s）；总 720 bins。
- 计数、fitmeta、冻结 k=4 P-arm PLDS 拟合、SHA 全部复用既有归档，不重新下载、不重新拟合 k=4；协议逐动物记录 `fit_counts_path/eval_counts_path/fitmeta_path/plds_fit_path` 及 SHA-256，执行时逐项重算校验。
- **强单元子集**：逐字复用 `results/magi_hg/m8_rwplds_real_protocol.json` 的 `strong_unit_rule`（阈值 $w_u=\|C_{4,u}\|_2^2\cdot\bar\mu_u\ge1.0$，其中 $\bar\mu_u$ 为 fit_counts 列均值、$C_{4,u}$ 为冻结 k=4 PLDS 的 `C` 行）。冻结脚本从原始 npz/npy 重算 $w_u$、`units`、`n_selected`，必须与 M8 冻结列表逐项一致；runner 与 validate 再次校验。
- **真实 d=2 载荷矩阵 $C$ 的冻结规则**：对每只动物取强单元对应的冻结 k=4 载荷子矩阵 $C_{4,S}\in\mathbb{R}^{m\times4}$，做 SVD $C_{4,S}=U S V^\top$，取前 2 个左奇异向量 $U_{:,0:2}$ 组成 $C\in\mathbb{R}^{m\times2}$，逐列做符号规范化（绝对值最大分量为正）使 $C^\top C=I_2$。协议保存每只动物的 $C$ 数值与 SHA；不估计 $C$、不接触 eval 窗、不改变冻结 k=4 产物。该规则把真实 d=2 共享潜态限定在冻结 k=4 载荷的主 2 维子空间内；由于 $C$ 列正交固定，$Q$ 在该规范下唯一，且 $Q$ 的特征值、$a$、对数似然与预测分布在载荷子空间的正交换基下不变。禁止把仿真 2-cell 的 $C=I_2$ 照搬到 $n>2$ 的真实强单元。

### 1.2 披露与不可声称事项（逐字写入协议）

- 7 动物 panel 与 P2 Co-Smoothing 使用同一组 7 只公开 IBL Brain-Wide Map 动物；**不是独立队列复现**，也不是新实验室队列。
- P2 panel 与 P1 Joint 6 鼠队列 `("ZM_2240","ZFM-02373","UCLA034","ZM_2241","CSH_ZAD_029","KS094")` 无交集；但同属公开 IBL Brain-Wide Map release。P1 外部复现使用同一 6 只动物，P2 不复用其 T4 结果作为证据。
- `m3_ibl_short_replication_v1_protocol.json` scope 原文披露：`"No new laboratory or external-cohort claim"`。P2 不构成新增实验室或外部队列声明。
- M4 source audit 边界：`results/magi_hg/m4_ibl_source_audit_v1_protocol.json` 为只读元数据/AP 配对审计（不同 6 只 rank 31–36），不是 P2 数据、不是对齐验证，也不进入 P2 分析。
- 不做外部验证；不声称跨物种、跨实验室、在线发布时钟或独立复制。

## 2. 模型与拟合器（冻结）

### 2.1 生成/发射模型

对计数矩阵 $Y\in\mathbb{N}^{T\times n}$，$C\in\mathbb{R}^{n\times2}$ 固定且 $C^\top C=I_2$：

- 潜态先验：OU2 为 $z_0\sim N(0,V_0)$、$z_{t+1}=a z_t+\epsilon_t$、$V_0=Q/(1-a^2)$；RW2 为 $z_0\sim N(0,10^{-8}I_2)$、$z_{t+1}=z_t+\epsilon_t$。
- 发射：$y_{t,j}\mid z_t\sim\mathrm{Poisson}(dt\exp(b_j+(Cz_t)_j))$。
- $Q$ 参数化：$L=\begin{pmatrix}e^{l_{00}}&0\\l_{10}&e^{l_{11}}\end{pmatrix}$，$Q=\mathrm{sym\_floor}(LL^\top,10^{-8})$。不用 $\mathrm{trace}(Q)$ 作不变量（对一般 gauge 变换不不变）；仿真 $C=I_2$ 固定，真实报告 $Q$ 特征值与矩阵均按冻结规范记录。

### 2.2 目标函数与优化

- 目标 = 负 Laplace 近似边际对数似然。E 步只读调用冻结 `m6_plds._laplace_estep(Y, params, "poisson", dt, z_init=warm, max_newton=60, tol=1e-9)`，优化时使用上一评估的 `mode` 作 warm-start；参数为 `{A:a I_2, Q, mu0:0, V0, C, b}`。
- 优化器：`scipy.optimize.minimize(method="L-BFGS-B")`，`maxiter=100`、`ftol=1e-10`、`gtol=1e-6`、`maxls=40`。
- 边界：$b_j\in[-10,12]$；$l_{00},l_{11}\in[-12,8]$；$l_{10}\in[-8,8]$；OU 的 $a\in[0,0.999]$；RW 固定 $a=1.0$。
- 初值：$X=\log((Y+0.5)/dt)$ 逐单元 11-bin 滑动均值（`valid` 卷积）得 $X_s$；$V_{obs}=\mathrm{cov}(X_s)$，$Q_{obs}=\mathrm{cov}(\Delta X_s)$；$V_{lat}=C^\top V_{obs}C$，$Q_{lat}=C^\top Q_{obs}C$；$b_0=\log(\max(\bar Y,10^{-3})/dt)-\tfrac12\mathrm{diag}(C V_{lat} C^\top)$。$Q_{init}^{RW}=\mathrm{sym\_floor}(0.5Q_{lat},10^{-6})$，$Q_{init}^{OU}=\mathrm{sym\_floor}((1+a_0)Q_{lat}/2,10^{-6})$；若两对角均 $\le10^{-5}$ 则加 $10^{-4}I_2$；取 Cholesky 得 $l$ 初值。
- OU2 主初值 $a_0=0.95$。若主初值优化返回 `success=false`，或该候选最终独立 E 步校验（`max_newton=80, tol=1e-10`，无 warm-start）`newton_converged=false`，再以 $a_0=0.5$ 运行一次 fallback 并从所有有限候选中按 `(ll, -nit)` 选最大；RW2 单初值。仍失败则如实记录最佳有限候选，门禁按 G-FIN/G-SIM 判定，不丢弃、不篡改初值规则。
- 每个候选记录：`ll`、`logdet`、`a`、`Q`、`V0`、`b`、`success`、`nit`、`nfev`、`message`、`newton_iters`、`newton_converged`、`nc_false`、`wall_s`。最终参数须经独立 E 步校验并记录有限性。
- 拟合只用 fit 窗 $Y[:440]$；eval 窗 $Y[440:720]$ 只用于预测评分，绝不进入参数估计。

### 2.3 预测端点（冻结）

对每个已拟合臂，用全部 720 bins 调用 `m6_plds._filter_history(Y_full, params, "poisson", dt, max_newton=25, tol=1e-9, return_series=True)`，对每个 eval bin $j=440,\ldots,719$：取 `sm[j-1], sP[j-1]`，`_propagate_gaussian(..., horizon=1)` 得一步预测高斯，再用 `m6_plds._pmf_from_gaussian(mp, Pp, C, b, dt, "poisson", None, 200, 256, rng)` 得计数 PMF。NLL 按 `nll[r,j] = -log(pmf[j, min(obs,200)])`；记录 `mean_nll`、按单元均值、`pmf_rowsum_max_err`、`n_obs_capped`、有限性。预测 RNG 种子流为

`seed_stream("magi_hg.p2_multidimensional_drift.v1", "pred", cell_label, j) = int(sha256(prefix|"pred"|cell_label|j)[:12],16) % 2**31`

其中 sim 的 `cell_label` 为 `f"{truth_label}_s{seed}"`，真实为 `f"real_{animal}"`。NLL 只作描述性/次级端点（仿真显示其 RW/OU 分离弱且符号不稳定），不作为 G-SIM 或真实分支门槛。

## 3. 2-cell 可辨识性仿真（冻结）

**2-cell 定义**：最小共享结构 $n=2$ 观测单元共享 $d=2$ 潜态，$C=I_2$，两单元同均值率。用于检验 d=2 结构化拟合器在 $n=2$ 强信号格能否辨识 OU vs RW 与 $a$；这是真实大 $n$ 分析的必要条件，不是充分条件。

### 3.1 真值生成器（逐位冻结）

- 固定：$T=720$，$dt=0.25$，$C=I_2$，$R$ 为旋转角 $\pi/6$ 的二维旋转矩阵，$V_{ss}=R\,\mathrm{diag}(0.5,0.15)\,R^\top$，$\mu=3.0$，$b_1=b_2=\log(\mu/dt)=\log(12)$。
- `S_OU2`（参数 $a$）：$Q=(1-a^2)V_{ss}$；$z_0=L_V\xi_0$，$L_V=\mathrm{chol}(V_{ss})$；逐 $t$ $z_{t+1}=a z_t+L_Q\xi_t$，$L_Q=\mathrm{chol}(Q)$；$\xi\sim N(0,I_2)$。
- `S_RW2`：$a=1.0$，$Q=R\,\mathrm{diag}(0.002,0.0005)\,R^\top$；$z_0=0$；逐 $t$ $z_{t+1}=z_t+L_Q\xi_t$。
- 观测：$Y_{t,j}\sim\mathrm{Poisson}(dt\exp(\mathrm{clip}(b_j+z_{t,j},-30,30)))$。
- 抽样顺序固定：`rng=np.random.default_rng(seed)`；先构造 $Q$（及 OU 的 $z_0$ 抽样），再逐步抽 $t=0..T-2$ 的 $2$ 维标准正态，最后一次性抽 $Y$。数据 SHA 为 `sha256(np.ascontiguousarray(Y.astype(np.int64)).tobytes())`。
- 种子固定：`SIM_SEEDS=(101,202,303)`；真值标签与 $a$：

| 真值标签 | 动态 | $a_{\text{true}}$ | 角色 |
|---|---|---:|---|
| `S_OU2_080` | OU2 | 0.80 | 边界/敏感性（快均值回复） |
| `S_OU2_090` | OU2 | 0.90 | **主门（primary）** |
| `S_OU2_095` | OU2 | 0.95 | **主门（primary）** |
| `S_OU2_098` | OU2 | 0.98 | 边界/敏感性（近单位根） |
| `S_OU2_0995` | OU2 | 0.995 | 边界/敏感性（预期与 RW 不可分） |
| `S_RW2` | RW2 | 1.00 | **主门（primary）** |

共 18 个数据集（6 真值 × 3 种子；主门 9 个：`S_OU2_090`、`S_OU2_095`、`S_RW2` 各 3 种子；边界 9 个），每数据集 OU2/RW2 两臂，共 36 次拟合。边界格全部如实归档，但不作为过门条件。

### 3.2 仿真端点

逐数据集：
- `ll_ou`, `ll_rw`（最终 Laplace 对数似然），`delta_ll = ll_ou - ll_rw`（正=OU 相对 RW 的 LL 优势；与 AIC 差 $\Delta AIC = 2\Delta LL-2$ 对应，$\Delta LL>1$ 等价于 OU 在 AIC 下占优）；
- `a_hat_ou`（OU2 拟合的 $a$）、`Q_ou`、`Q_rw`（特征值/矩阵）、`b_hat`；
- `nll_ou`, `nll_rw`，`delta_nll = nll_rw - nll_ou`（正=OU 预测更好，仅描述）；
- 收敛/有限性/PMF 行和/耗时。

### 3.3 仿真校准门（冻结，真实拟合前写定）

**G-SIM-PRIMARY**（全部满足才 `sim_gate_pass=true`）：

1. **G-SIM-FIN**：全部 18 数据集 × 2 臂的最终 LL/参数有限；最终独立 E 步 `newton_converged=true`；预测 `mean_nll` 有限且 `pmf_rowsum_max_err <= 1e-9`。
2. **G-SIM-OU-LL**：6/6 主门 OU 数据集（`S_OU2_090`、`S_OU2_095` × 3 种子）满足 `delta_ll > +1.0`（AIC 占优）。
3. **G-SIM-RW-LL**：3/3 主门 RW 数据集（`S_RW2` × 3 种子）满足 `delta_ll < 0.0`（无 OU 证据且方向正确）。
4. **G-SIM-OU-A**：6/6 主门 OU 数据集满足 `|a_hat_ou - a_true| <= 0.10`。
5. **G-SIM-RW-A**：3/3 主门 RW 数据集满足 `a_hat_ou >= 0.98`。
6. **G-SIM-OPT**：9/9 主门数据集的 OU2 与 RW2 两臂最终优化 `success=true`。

门限全部于此冻结；此后不得因真实数据或新仿真结果修改阈值。若主门失败，`sim_gate_pass=false` 如实归档，真实 animal-cell 仍可按流程执行但 `all_gates_pass` 必为 false，且不得解释为支持结论。边界真值 `0.80/0.98/0.995` 的失败/不可分行为只作敏感性披露，不进入门限。

## 4. 真实 7 动物端点与冻结分支判据

逐动物拟合并记录：
- OU2 与 RW2 的 `ll`、参数、收敛/有限性/耗时；
- `delta_ll = ll_ou - ll_rw`；
- 预测 `nll_ou`, `nll_rw`, `delta_nll = nll_rw - nll_ou`, `pmf_rowsum_max_err`, `n_obs_capped`；
- `a_hat_ou`、`Q_ou`/`Q_rw` 及其降序特征值、`b_ou`/`b_rw`。

逐动物方向判据（冻结）：

- `ou_favored`：`delta_ll > +1.0`（等价 ΔAIC 偏向 OU）；
- `rw_favored`：`delta_ll < -1.0`（等价 ΔAIC 偏向 RW）；
- `indistinguishable`：`-1.0 <= delta_ll <= +1.0`。

7 动物 panel 分支（冻结，互斥完备）：

- **B1** `ou_mean_reversion_supported_panel`：`n_ou_favored >= 4` 且 `median(delta_ll) > +1.0` 且 `n_rw_favored <= 1`；
- **B2** `rw_drift_supported_panel`：`n_rw_favored >= 4` 且 `median(delta_ll) < -1.0` 且 `n_ou_favored <= 1`；
- **B3** `drift_dynamics_not_resolved`：其余情况。

该分支只描述同一 7 动物 panel 内 2D OU vs RW 的相对证据，不是独立队列复现、不是外部验证、不是生物学机制证明。预测 NLL 与 `Q` 特征值作为次级/描述性结果报告，不进入分支判据。

## 5. 门禁与验收

真实聚合与验证必须满足：

- **G-PROTO**：协议文件 SHA 等于 runner 中钉入的常量；设计稿 SHA、7 panel 顺序、协议所有常量与字段匹配；所有 `reference_artifacts` SHA 全匹配；`scored=false`、`promotion="none"`。
- **G-DATA**：7 个 animal cell 文件齐全；每只动物的 counts/fitmeta/PLDS 源 SHA、强单元列表、$C_2$ 与协议逐项一致；仿真 18 cell 数据 SHA 重生成逐位一致。
- **G-SIM**：`sim-gate` 全部通过（`sim_gate_pass=true`）。
- **G-FIN**：所有 14 个真实臂拟合与预测有限、最终 E 步 `newton_converged=true`、`pmf_rowsum_max_err <= 1e-9`；所有需要的输出 JSON 含 `scored=false`、`promotion="none"`。
- **G-BRANCH**：每只动物方向标签与 7 动物分支按冻结规则一致，且分支属于三个冻结标签之一。
- **验收**：`aggregate` 生成真实 score，`validate` 从 cell JSON 与 sim cell JSON 独立重算 sim score / score 并核对所有数值，要求 `sim_gate_pass=true`、`all_gates_pass=true`、`all_pass=true`、`aggregate_recompute_max_abs_diff=0.0`、`score_recompute_max_abs_diff=0.0`、`delta_max_diff=0.0`。任何失败如实归档，不修改阈值、不静默剔除 cell。

## 6. 输出、命令与约束

- 新增文件（只新增；不修改既有归档/冻结代码）：
  - 本设计稿 `docs/MAGI_HG_P2_MULTIDIMENSIONAL_DRIFT_DESIGN.zh-CN.md`；
  - 结果稿 `docs/MAGI_HG_P2_MULTIDIMENSIONAL_DRIFT_RESULTS.zh-CN.md`；
  - 冻结脚本 `scripts/magi_hg_p2_multidimensional_drift_freeze_protocol.py`；
  - 协议 `results/magi_hg/p2_multidimensional_drift_protocol.json`；
  - runner `experiments/magi_hg_round/p2_multidimensional_drift.py`；
  - sim cell `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_<truth>_s<seed>.json`（18 个）；
  - sim score `results/magi_hg/p2_multidimensional_drift_sim_score.json`；
  - real cell `results/magi_hg/p2_multidimensional_drift_cells/<animal>_multidimensional_drift_cell.json`（7 个）；
  - real score `results/magi_hg/p2_multidimensional_drift_score.json`；
  - validation `results/magi_hg/p2_multidimensional_drift_validation.json`。
- 命令（仓库根，显式环境）：
  `check`、`sim-cell <truth> <seed>`、`sim-aggregate`、`animal-cell <animal>`、`aggregate`、`validate`。
- 只读导入冻结模块（`m6_plds`、`launch_contract`、`p2_cosmoothing` 等），不修改任何既有文件；不提交 `.npz`、`*.tmp`、`__pycache__`。
- 先并行跑全部 18 个 sim cells，再 `sim-aggregate` 检查 `sim_gate_pass`；然后并行跑 7 个真实 animal cells；最后 `aggregate` 与 `validate`。

## 7. 设计依据与事后修订披露

- 仿真校准门与阈值在本次真实动物拟合之前写入并冻结；此前只在**仿真数据**上做过原型调试（用于确认 Laplace 直接优化优于 EM、检查格式/收敛与边界可辨识性），未对真实 7 动物运行 P2 拟合。原型仅用于设计校准，不作为证据，不进入任何 gate。
- P1 Joint 曾在首次仿真门失败后、接触真实数据前修订 sim 门（协议 SHA `7af2c087...`，旧 `bebddfd3...`；已在其结果稿 §3 披露）。P2 不沿用任何事后修订；本文件与协议中的阈值在真实拟合后保持不变。若门失败或边界行为与预期不符，如实记录失败与边界，不回调阈值。
- 与 P2 Co-Smoothing / M8 的差异：P2 Co-Smoothing 是 k=4 拟合后的预测评估；M8 是 k=1 RW-PLDS；本 P2 用固定 k=4 载荷主 2 维子空间的 d=2 结构化漂移模型直接优化 Laplace 对数似然，不重复 k=1 分析、不修改其结论。
