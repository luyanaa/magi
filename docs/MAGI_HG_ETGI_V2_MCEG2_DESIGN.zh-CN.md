# MAGI-HG `etgi_v2_mceg2` 预注册设计｜Clean Complexity Scaling（Stage 1A）

> **状态**：预注册设计（已获用户批准推进 Stage 1A；执行期间保持只读锁定）  
> **治理标志**：`scored=false`，`promotion="none"`，`nonlogconcave_nb_deployment_authorized=false`，`hnu1_deferred=true`，`mceg1_preserved=true`，`ext1_preserved=true`，`ext6_dev7_strictly_separated=true`，`unseen_ext_new6_deferred=true`  
> **基线提交**：`d58dcd6`（`exp/magi-v2-sync-objective`，已归档 `etgi_v2_mceg1_*` 与 `z_external_e1_zapbench_v1_*`）

---

## 1. 统一科学问题与方法论升级

- **统一研究问题**：观测与发射统计几何的失配，如何改变可用信息与有效模型复杂度？
- **精细化 Task-dependent Complexity**：
  $$d^\star = d^\star(\mathcal{T}, \Delta, h, M, T, \mathcal{G}, \mathcal{R}, \epsilon)$$
  其中 $\mathcal{G}$ 为发射/观测统计几何，$\mathcal{R}$ 为估计约束。
- **核心检验**：在 `MCEG1` 消除指数发射方差爆炸混杂后，**$d^\star_{\text{pred}} \neq d^\star_{\text{gen}}$ 是否仍然稳定成立**？若分离缩小，能够定量剥离此前由发射失配造成的伪复杂度效应 $\Delta_{\text{pseudo}} = \operatorname{sep}(M_0) - \operatorname{sep}(M_k)$。
- **解析矩与 Monte Carlo 严格分工铁律**：
  - 对数正态二阶矩普通 MC 相对标准误差为 $\operatorname{RSE}_N = \sqrt{(e^{4K}-1)/N}$，达到 $\epsilon=0.10$ 所需样本量 $N_{\text{req}} = (e^{4K}-1)/\epsilon^2$（有时间自相关时有效样本量进一步缩减为 $N_{\text{eff}} = N / \tau_{\text{int}}$）。
  - **理论矩与几何安全验收一律使用闭式解析矩**（新增 lag-1/2/4/8 精确闭式自协方差与 61 点 Gauss-Hermite 精确边际零值/尾部概率）；**Monte Carlo / 阻尼牛顿防御混合 SMC 专责路径预测、多步顺序 NLL、PIT 与经验 rollout 验收**。二者绝不相互替代。

---

## 2. 严格边界与 13 层冻结 SHA 链

- **100% 离线 Stage 1A**：零网络拉取；`ext_new6`（真正未触碰的 6 只全新 IBL 小鼠）延后至 Stage 1A 审阅冻结唯一赢家后另立 Stage 1B 放行；`Z-External-E3`（斑马鱼）与 `03 taxis` 本轮不动；`HNU1-R` 维持暂缓。
- **严格队列分离**：`ext6`（`ZM_2240, ZFM-02373, UCLA034, ZM_2241, CSH_ZAD_029, KS094`）与 `dev7`（`CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048`）**绝不混池**。说明：`ext6` 已用于 `EXT1` 与 `MCEG1` 评估和候选推荐，本轮不再称为“未触碰终验集”。
- **13 层只读历史 SHA-256 链**：在 `etgi_v2_mceg1_common.py` 12 层历史链上新增锁定 `etgi_v2_mceg1_*` 四份归档 JSON：
  - `results/magi_hg/etgi_v2_mceg1_protocol.json`: `7060263ddc6763f3176712e06e003788cd1e01331a5ae497319f101d7a1c8b77`
  - `results/magi_hg/etgi_v2_mceg1_results.json`: `9aba7f8bbf175dd8bcd491f69b09a87128d24b7b87ee9df5d2aa6c13a31a0e3d`
  - `results/magi_hg/etgi_v2_mceg1_validation.json`: `cd37ff1e690bdf7bdea353653e5671a2f618033217a8847970dbec2f87b7d5ab`
  - `results/magi_hg/etgi_v2_mceg1_score.json`: `d9ec5bf9b74608297f0441feed3101f4679f719a51863969490f42f353d0f801`

---

## 3. 实验矩阵（固定 5 臂：`M0_G5, M1_K_Hard, M3_Var_Soft, M4_MeanFano_Hard, M5_MultiObj`）

沿用 `MCEG1` 全部优化、11 块 bootstrap 预算、光滑增广拉格朗日（`AL_MAX_OUTER=10`, `AL_VIOL_TOL=1e-4`, `FEAS_HARD_GATE_TOL=1e-3`）与统一速率上限（`SMC_LOG_RATE_CAP=20.0`, `P=2048/4096`, `5 CRN seeds`, `N_ROLLOUTS=200`）常数，零重调超参数。

| 模块 | 切片名 | 配置 | 拟合 / 评估规模 | 核心目标 |
| --- | --- | --- | --- | --- |
| **C1+C2** | `ext6_M8_full` | `6` 鼠 × `M=8` × `d ∈ {0,1,2,4,8}` × `5` 臂 × `2` starts | `240` 拟合 / `120` 评估 + `6` `d=0` | 完整干净 Scaling 曲线与全谱解析/SMC 审计（`ext6`） |
| **C1+C2** | `dev7_M8_full` | `7` 鼠 × `M=8` × `d ∈ {0,1,2,4,8}` × `5` 臂 × `2` starts | `280` 拟合 / `140` 评估 + `7` `d=0` | 完整干净 Scaling 曲线与全谱解析/SMC 审计（`dev7`） |
| **C3** | `ext6_M16_T8`, `dev7_M16_T8` | `6+7` 鼠 × `M=16` × `d ∈ {1,2,4,8}` × `{M0_G5, M5_MultiObj}` × `2` starts | `208` 拟合 / `104` 双 `T8` 评估 | 严格嵌套 `Y_M8 == Y_M16[:, :8]` 共同目标 `T8`（仅评神经元 `0..7`）：拆解 `M8→T8`、`M16_obs8→T8`（纯表征增益）与严格因果 `M16_obs16→T8`（表征 + 在线新增观测增益） |
| **C4** | `synth_recovery` | `2` 制度（`interior_feasible`, `boundary_bursty`）× `d ∈ {1,2,4}` × `T ∈ {440, 1760}` × `M=8` × `5` 臂 × `4` 多初值 | `240` 拟合 | 检验约束是否在内点真值处引入系统偏差，以及在边界爆发真值下是否改善 4 初值离散度与消除幻象极值 |

合计：**`968` 拟合**、**`364` 真实动物评估**（另含 `13` 静态 `d=0` 基线）。

---

## 4. 新增精确闭式解析审计公式

1. **精确闭式 lag-$\ell$ 自协方差（$\ell \in \{1, 2, 4, 8\}$）**：
   对平稳高斯潜态 $z_t \sim \mathcal{N}(0, P_\infty)$ 与条件独立 NB 发射，记 $K^{(\ell)} = C (A^\ell P_\infty) C^\top$。因 $\ell \ge 1$ 时发射计数噪声跨步条件独立：
   $$\operatorname{Cov}(Y_{t+\ell, i}, Y_{t, j}) = \operatorname{Cov}(\lambda_{t+\ell, i}, \lambda_{t, j}) = \mu_i \mu_j \operatorname{expm1}\!\left(K^{(\ell)}_{ij}\right)$$
   同步报告矩阵相对 Frobenius 误差 `lag_cov_frob_rel_eval` 与对角自相关 MAE `lag_acf_mae_eval`。
2. **61 点 Gauss-Hermite 精确边际零值与尾部概率**：
   对平稳 $\eta_j \sim \mathcal{N}(b_j, K_{jj})$，以 61 点 GH 求积计算精确边际 $P(Y_j=0)$ 与 $P(Y_j \ge k)$（$k \in \{5, 10, 20\}$），零 MC 噪声，用于与条件 SMC / 经验 rollout 交叉核对。
3. **MC 精度审计指标**：
   除 `max_RSE_50k` 与 `max_log10_rse_50k` 外，新增 $\epsilon = 0.10$ 所需样本量 `max_log10_n_req_eps010`（及 $\le 10^{15}$ 时的 `max_n_req_eps010`）。

---

## 5. 预注册假说（`HM1–HM4`）与硬工程门控（`G1–G7`）

- **`HM1`（干净几何下的复杂度分离）**：分别在 `ext6` 与 `dev7` 上报告 5 臂 `d=0,1,2,4,8` 汇总曲线、逐鼠 `d*_nll1` / `d*_nll8_seq` vs `d*_stat0` / `d*_lag1248` / `d*_pit` / `d*_tail` 分离率与伪复杂度缩减量 $\Delta_{\text{pseudo}}$。
- **`HM2`（全谱非劣效）**：CRN 配对检验 `M1/M3/M4/M5 - M0` 在解析 `lag1/2/4/8`、`PIT`（10-bin L1 / KS）、`cond/stat tail` 与 `nll1/nll8_seq` 上是否出现系统退化。
- **`HM3`（`M8/M16 → T8` 共同目标信息贡献）**：严格分离 `ext6`/`dev7`，配对分解 `(M16_obs8→T8) − (M8→T8)`、`(M16_obs16→T8) − (M16_obs8→T8)` 与 `(M16_obs16→T8) − (M8→T8)` 在 `M0_G5` vs `M5_MultiObj` 下的差异。
- **`HM4`（合成参数恢复与多初值偏差）**：比较内点可行（$K^\star \le 0.90$）与边界爆发（2 个神经元 $K^\star \in [1.8, 2.2]$, $r^\star \in [0.55, 0.85]$）两类制度下 5 臂的 `K_mat_frob_rel`、`eig_A_hausdorff`、`log_r_mae`、解析 `lag0/1/2/4/8` 相对误差与 4 初值离散度。
- **硬工程门控（`G1–G7`）**：
  1. `G1_preserve_13layer_and_data_pins_ok`
  2. `G2_protocol_and_strict_finite_ok`
  3. `G3_mceg2_oracle_all_ok`（`GL(4) <= 1e-13`、`M1–M5 AD <= 1e-10`、`FD <= 1e-7`、`lag1/2/4/8` 与 GH 尾部对比 `200,000` MC、`pack/unpack <= 1e-12`、1D Grid `H=8` 与 `M16_obs16→T8 <= 0.001`、主滤波零污染 `0.0`）
  4. `G4_count_ll_sanity_and_certs_ok`（`0` 正计数边际似然异常、`0` Mode 证书失败）
  5. `G5_complete_968_fits_and_364_evals`
  6. `G6_fitted_endpoint_torch_ad_and_feasibility_ok`（8 个实际拟合端点 PyTorch `float64` AD `<= 1e-10`；约束臂 `max_viol <= 1e-3`；Fano 约束臂 `rinf_final == 0`）
  7. `G7_def_smc_main_and_t8_stability_ok`（全部主路径与 `T8` 路径 `|4k−2k| <= 0.01`，MCEG 臂 `cap_hit_lik / mom == 0`）
