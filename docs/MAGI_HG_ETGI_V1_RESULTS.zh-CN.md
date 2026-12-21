# MAGI-HG ETGI v1 正式执行结果报告（中文）

- 报告日期：2026-12-21
- 报告路径：`docs/MAGI_HG_ETGI_V1_RESULTS.zh-CN.md`
- 冻结状态文本（原文）：`待实现及冻结；非正式 score`
- 冻结基线 commit：`7f3d0b4c4c2f218d54f75bbbae8759eb5794a372`
- 顶层标志：`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`、`amei_p1_status="HOLD"`、`amei_p1_freegen=false`
- 固定 caveat（原文）：
  - `same_mice_caveat`: `All six animals are the same historical mice across endpoints/dimensions; this is not independent cohort replication.`
  - `G_DEV_CAVEAT`: `historical six-animal test repeatedly used; development evaluation only, not independent confirmation`
  - `hold_note`: `AMEI P1 continues HOLD (P1-FREEGEN=false); HNU1, high-dimensional nonlinearity, and real joint drift remain HOLD; no promotion this round.`

## 1. 结论摘要

本轮在**重新冻结的 ETGI v1 协议**下按 stage-gated 规则从头重跑正式 A–G。与上一轮冻结协议相比，本轮设计文档新增 rationale 39（A `eval_obs` 稀疏探针零方差机制与正权重 Bayesian circular block bootstrap 修订）与 rationale 40（B 正式路径未执行分支的循环实现缺陷修复），并重新冻结 design/core/protocol SHA；**所有科学阈值、KKT 容差、恢复门、阶段门定义与 Promotions 限制均未放宽**。

- **阶段 A 正式通过**：`gates.all_ok=true`，72/72 单元完成，`all_numeric_finite=true`，`bootstrap_undefined_total=0`，`bootstrap_ci_order_violations=[]`，`correlations_complete_finite=true`；全部 A 子门为 true。`eval_obs` 的 `B=200` 个正权重重采样全部产生有限统计量，KS094 probe 19 与 ZM_2240 probe 12 不再出现零方差/undefined。
- **阶段 B 正式通过**：`b_gate.pass=true`，`gates.all_ok=true`；归档复现 0 mismatch，PIT illegal=0、clipped=0，扫描与 fresh 协方差/lag 全有限，选择结果完整记录。
- **阶段 C 正式门失败（非阻塞归档）**：C1 数值一致性、profile 完整性与条件均值有限性全部通过，J3 完整且有限（ESS `49528.59 >= 20000`）；但 C2 的 12 个 Laplace 拟合中有 **7 个未满足冻结 KKT/收敛门**（`c2_all_fits_converged_kkt=false`），因此 `c2_all_finite=false` 且 `gates.all_ok=false`。所有 12 个拟合的结果/参数数值均有限、原始 JSON 非有限 token 为 0；C2 失败是冻结预算 `C2_FIT_MAXITER=200` 与 `C2_KKT_TOL=1e-4` 下的真实非收敛，不通过增大预算、放宽阈值或删除失败拟合掩盖（与 rationale 36 一致）。
- 因此阶段 D/E/F/G 按 stage gate 生成**显式 blocked 归档**，下游 D 合成、E/F 拟合与 G 评估均未执行实质计算；`results/magi_hg/etgi_v1_c2_cells/` 已生成 C2 的 6 个单元文件（记录拟合失败状态）。
- 最终 `score.gate_pass=false`、`all_gates_true=false`、`stage_gates={A:true, B:true, C:false, D:false, E:false, F:false, G:false}`；`score.all_finite=true` 仅表示已序列化数值与原始 JSON 非有限检查通过，不代表科学门通过。**本轮无 promotion、非 score**。AMEI P1 维持 `HOLD`（`P1-FREEGEN=false`）。

上一轮协议（旧 design/protocol SHA）下 A 的 `bootstrap_complete=false` 与 75 个 undefined 记录仍保留在版本历史中（旧提交 `a3d6a132c3e21a2b7324e429cb2626cbc07dddbb`）；本轮是在 rationale 39/40 重新冻结后的新协议上重新执行的所有阶段，不是对旧失败记录的改判。

## 2. 协议冻结与历史保护

| 项目 | 值 |
|---|---|
| 设计文档 | `docs/MAGI_HG_ETGI_V1_DESIGN.zh-CN.md`（含 rationales 1–40） |
| `design_sha256` | `bc3bdfbc560a215a16a579574f1c6505c9b80b126b38eba6bf5130824eae5196` |
| `protocol_sha256`（canonical body SHA） | `c7e66e6d79619ddb60c178b6d18fb4b6028eb208ff6d0a6f489f75abfd06aa66` |
| `protocol_file_sha256` | `b50917fe7d188bd0154f9d7e3c35e6da16e23200e3405eee4502a2c74a429d48` |
| `results/magi_hg/etgi_v1_protocol.json` | 已最终重新冻结；`all_finite=true`；`frozen_checks.all_ok=true`；`design_sha_ok=true`；`protocol_canonical_body_sha_ok=true`；`protocol_sha_equals_canonical_body_sha=true` |
| ETGI core 文件 | 11 个冻结核心文件全部纳入 `frozen_checks.etgi_core_code_sha256`（含更新后的 `etgi_v1_common.py`、`etgi_v1_a_transfer.py`、`etgi_v1_b_clamp.py` 与 `magi_hg_etgi_v1_freeze_protocol.py`） |
| 历史冻结文件 | 19 个（8 个其他历史 AMEI/STCA 相关文件 + 11 个历史 FAIL 文件）；全部存在且 SHA256 匹配 |
| 历史 FAIL 门复核 | 11 个历史 FAIL 文件的声明的失败门全部严格为 `false`；`historical_ok=true` |
| Bridge/归档冻结 | `bridge_frozen_all_ok=true`；`bridge_protocol_all_ok=true`；`bridge_readonly_all_ok=true` |
| Count cache | `/tmp/magi_p0_counts_cache.npz` SHA `66feca13407f5ebab9b45bf06b6e12aec0bcfca88680072a80030d8b536046d5`（与冻结值一致） |
| 兼容性合规 | `historical_unchanged=true`、`new_files_only=true`、`no_promotion_this_round=true`、`no_silent_clip_reinterpretation=true`、`no_silent_hessian_jitter=true`、`no_threshold_change_after_final_results=true` |

未修改 AMEI v1、STCA v1、Bridge v1、NRC v1 或旧 P0 产物、结果与 FAIL 记录。阈值未放宽：`C2_FIT_MAXITER=200`、`C2_KKT_TOL=1e-4`、`D_LBFGS_MAXITER=2000`、`D/E/F_KKT_TOL=1e-3`、`D_FD_TOL=1e-4`、`EXP_LINEAR_SMOOTH_WIDTH=0.05`；D 恢复门累计阈值 `mean_rel<=0.10`、`var_rel<=0.25`、`cov_frob<=0.35`、`NLL gap<=0.03`、`min_seed_frac>=0.8` 均保持冻结值。

### 2.1 新增 rationale 摘要

- rationale 39：仅将 A 的独立 `bootstrap["eval_obs"]` 从有放回 circular moving-block 索引重采样改为保序正权重 Bayesian circular block bootstrap。参数保持 `T=280, block=20, blocks=14, B=200`，种子仍为 `etgi_seed(A_BOOT_SEED_PREFIX, animal, "eval_obs", "obs", b)`（b=0..199 全部保留）；每次抽取 `shift=rng.integers(0,T)` 与 `bw_k=rng.exponential(1.0)+A_BAYES_BOOT_WEIGHT_FLOOR`（`A_BAYES_BOOT_WEIGHT_FLOOR=1e-12`），按原循环时间顺序赋权，并用权重 `p=w/sum(w)` 的加权均值/无偏方差/协方差/相关（分母 `1-sum(p^2)`）及 lag 配对子集重归一化计算样本；artifact 增加 `method="positive_weight_bayesian_circular_block"` 与 `weight_floor=1e-12`。`A_ZERO_VAR_TOL`、CI 分位过滤、逆序 CI 与 `undefined_count` 计数规则不变，任何非有限/零方差/缺失 CI 仍使 A 门严格失败。
- rationale 40：修复 B 正式路径中仅在 A 通过后才会执行的 `scan.selected_fresh` 循环：原代码把全局 `selection` 字典误当作按动物序列 `zip(animal_scans, selection)`，导致 `TypeError: string indices must be integers`。修复为遍历 `animal_scans` 并读取同一全局 `selection[model][mode]["selected_rmin"]`；不改变选择规则、阈值、门或阻断语义。

### 2.2 随机种子与关键冻结常数

- A bootstrap：`A_BOOT_SEED_PREFIX="magi_hg.etgi_v1.a.boot|"`，`A_BOOT_B=200`，`block=20`，CI `0.95`，`A_BAYES_BOOT_WEIGHT_FLOOR=1e-12`
- B PIT：`B_PIT_SEED_PREFIX="magi_hg.etgi_v1.b.pit|"`，`B_PIT_ILLEGAL_TOL=1e-9`
- C PIT：`C_PIT_SEED_PREFIX="magi_hg.etgi_v1.c.pit|"`；J3：`C_J3_SEED=20261423`，draws `200000`，历史 ESS 下限 `20000`
- D：`D_SEEDS=(0,1,2,3,4)`，`D_BASE_SEED=20261221`；种子前缀 `D_SYNTH_SEED_PREFIX="magi_hg.etgi_v1.d.synth|"`、`D_INIT_SEED_PREFIX="magi_hg.etgi_v1.d.init|"`、`D_FD_SEED_PREFIX="magi_hg.etgi_v1.d.fd|"`、`D_TEST_SEED_PREFIX="magi_hg.etgi_v1.d.test|"`；`D_T=200`、`D_M=3`、`D_TEST_T=100`
- E：`E_RESTARTS=2`，`E_RESTART_SEED_PREFIX="magi_hg.etgi_v1.e.restart|"`；`E_SELECT_SPLIT=(0,330)`、`E_VAL_SPLIT=(330,440)`、`E_FULL_SPLIT=(0,440)`
- F：`F_FIT_MAXITER=2000`、`F_KKT_TOL=1e-3`
- G：`G_FREEGEN_SEED_PREFIX="magi_hg.etgi_v1.g.freegen|"`、`G_BOOT_SEED_PREFIX="magi_hg.etgi_v1.g.boot|"`、`G_PIT_SEED_PREFIX="magi_hg.etgi_v1.g.pit|"`、`G_EVAL_SEED_PREFIX="magi_hg.etgi_v1.g.eval|"`；`G_DEV_CAVEAT` 按冻结原文保留
- 数据窗口：6 只历史小鼠 `UCLA034, ZFM-02373, ZM_2241, ZM_2240, CSH_ZAD_029, KS094`；probes `(12,30,26,4,35,22,0,10,11,19,6,8)`；`DT=0.25`、`T_FIT=440`、`TOTAL_BINS=720`；6×12=72 单元

## 3. 正式执行命令与环境

正式阶段使用仓库 `.venv/bin/python`，固定线程环境与 RuntimeWarning 严格模式：

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.<module> formal
```

实际逐阶段模块命令与结果（阶段顺序执行，每次检查归档 gate JSON）：

| 阶段 | module 命令后缀 | 退出码 | 进程墙钟（约） | 归档 `runtime_seconds` | 阶段结果 |
|---|---|---:|---:|---:|---|
| A | `etgi_v1_a_transfer formal` | 0 | 28.1 s | 25.428334 | 正式执行；`gates.all_ok=true`；`all_finite=true` |
| B | `etgi_v1_b_clamp formal` | 0 | 110.8 s | 108.565371 | 正式执行；`b_gate.pass=true`；`all_finite=true` |
| C | `etgi_v1_c_emission formal` | 0 | 343.0 s | 340.620294 | 正式执行；`all_ok=false`（C2 收敛/KKT 门失败）；`all_finite=false`（含拟合门谓词） |
| D | `etgi_v1_d_synthetic formal` | 0 | 1.7 s | 0.0 | 显式 blocked；`blocked_by=["C"]`；未执行合成正确性 |
| E | `etgi_v1_e_fit formal` | 0 | 1.2 s | 0.0 | 显式 blocked；`blocked_by=["D"]`；未执行拟合 |
| F | `etgi_v1_f_fit formal` | 0 | 1.0 s | 0.0 | 显式 blocked；`blocked_by=["D","E","C"]`；未执行拟合 |
| G | `etgi_v1_g_eval formal` | 0 | 1.0 s | 0.0 | 显式 blocked；`blocked_by=["F"]`；未执行评估/生成 |

注：C 的 `cmd_formal` 在门失败时仍以退出码 0 写出规范归档，是否通过以归档 `gates.all_ok` 为准；本轮 C 门严格为 false。

最终评分与独立验证实际命令：

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v1_score score

PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v1_score validate
```

- `score`：退出码 0，`seconds=0.585`，输出 `GATES {'A': True, 'B': True, 'C': False, 'D': False, 'E': False, 'F': False, 'G': False}`、`GATE_PASS False ALL_FINITE True`
- `validate`：退出码 0，29 项检查全部通过、`errors=[]`（在结果报告写入后再次运行确认）

## 4. 阶段 A 正式结果（通过）

归档：`results/magi_hg/etgi_v1_a_transfer.json`（schema `magi_hg.etgi_v1.a_transfer.v1`；`protocol_sha256` 与 `design_sha256` 与新冻结协议一致）

- 单元完整性：`n_animals=6`、`n_probes=12`、`n_cells_seen=72`、`n_units_expected=72`；`complete_72=true`
- 非有限：`nonfinite_paths=[]`、`nonfinite_count=0`；`all_numeric_finite=true`；`all_finite=true`
- 数值精度与结构门：
  - `gh_cross_ok=true`：`gh_cross_max_abs_diff=9.194034422677078e-16`
  - `match_ok=true`：`match_max_abs_err=1.0302869668521453e-13`、`match_max_rel_err=2.821367974655821e-13`
  - `identity_ok=true`：`identity_max_abs_err=1.1059455573558807e-08`、`identity_max_rel_err=2.420337299972286e-14`
  - `alpha_unit_ok=true`
  - `softplus_bound_ok_poisson=true`：`bound_poisson_max_exceed=-9.163843763570004e-05`
  - `softplus_bound_ok_nb_r1=true`：`bound_nb_r1_max_exceed=-4.6640484319027944e-05`
  - `correlations_complete_finite=true`：`undefined_correlation_total=0`
  - `sample_window_v_lambda_over_vmax_count=7`（非理论门，沿用 rationale 12 仅作诊断记录）

### A bootstrap 与稀疏探针结果

- 全动物 bootstrap 门：`bootstrap_undefined_total=0`、`bootstrap_ci_order_violations=[]`、每个窗口 `B=200` 完整，`bootstrap_complete=true`。
- `eval_obs` 所有动物均记录 `method="positive_weight_bayesian_circular_block"`、`weight_floor=1e-12`、`obs_length=280`、`paired_obs=false`。
- 之前导致 75 个 undefined 的两个稀疏探针：
  - `ZM_2240` probe 12：`mean.point=0.010714285714285714`，CI `[0.0019054542393526512, 0.02083571005388794]`，`n_boot_valid=200`、`undefined_count=0`；与 probe 30 的 rho CI `[-0.09159971473274721, 0.03377562772069086]`，`undefined_count=0`；lag1 CI `[-0.02132093224445457, -0.0019092037278822937]`，`undefined_count=0`。
  - `KS094` probe 19：`mean.point=0.025`，CI `[0.008801421081554205, 0.04780025807465029]`，`n_boot_valid=200`、`undefined_count=0`；与 probe 12 的 rho CI `[-0.07706985563944961, 0.21979171866576896]`，`undefined_count=0`；lag1 CI `[-0.04763641894519418, -0.009426504356016255]`，`undefined_count=0`。

### A 门汇总

| 门 | 值 | 说明 |
|---|---:|---|
| `complete_72` | true | 72/72 单元完成 |
| `all_numeric_finite` | true | 非有限路径 0 |
| `gh_cross_ok` | true | GH 阶交叉通过 |
| `match_ok` | true | softplus-exp 均值匹配通过 |
| `identity_ok` | true | 解析恒等式通过 |
| `alpha_unit_ok` | true | alpha 单位区间通过 |
| `softplus_bound_ok_poisson` | true | 理论平稳 softplus 上界通过 |
| `softplus_bound_ok_nb_r1` | true | NB r=1 理论平稳上界通过 |
| `bootstrap_complete` | true | 200 个 `eval_obs` 正权重样本全部有限；undefined 总数 0 |
| `correlations_complete_finite` | true | 相关统计完整且有限 |
| `all_ok` | true | 全部 A 子门通过 |

## 5. 阶段 B 正式结果（通过）

归档：`results/magi_hg/etgi_v1_b_clamp.json`（`b_gate.pass=true`，`gates.all_ok=true`，`blocked_by=[]`，`all_finite=true`；`runtime_seconds=108.565371`）

- 归档 SHA：`97d7b91a40d3e1b08fa04144e9d559a85260898a06e7f537cd7db355faa6c1e1`，与冻结期望 `C.STCA_SCORE_SHA` 一致（`archive_sha_ok=true`）。
- 归档复现：`archive_comparison_ok=true`、`mismatch_count=0`、`mismatches=[]`；`not_reproduced=["joint (MC trajectory simulation; excluded by design)"]`；`reproduction_fields_complete_tol=true`、`reproduction_counts_exact=true`、`reproduction_all_finite=true`、`sensitivity_order_repro_finite=true`。
- 扫描：6 只动物全部完成，`scan_complete=true`、`scan_all_finite=true`；PIT 全扫描 `pit_illegal_count_total=0`（`B_PIT_ILLEGAL_TOL=1e-9` 门通过），`pit_clipped_count_total=0`；`fresh_covariance_lag_finite=true`。
- 训练 NLL 选择（全局 6 动物最小 unweighted train-grid mean NLL；tie-break first grid position）：
  - T2 `clamp_floor`：`rmin=0.1`（grid index 3），mean NLL `1.3687667396944256`
  - T2 `fixed`：`rmin=2.0`（grid index 6），mean NLL `1.3954932777442663`
  - T4 `clamp_floor`：`rmin=0.1`（grid index 3），mean NLL `1.367662778785825`
  - T4 `fixed`：`rmin=2.0`（grid index 6），mean NLL `1.3832948614947242`
- B 各门：`protocol_frozen=true`、`archive_sha_ok=true`、`reproduction_fields_complete_tol=true`、`reproduction_counts_exact=true`、`reproduction_all_finite=true`、`sensitivity_order_repro_finite=true`、`scan_complete=true`、`scan_all_finite=true`、`pit_illegal_zero=true`、`fresh_covariance_lag_finite=true`、`clamp_attribution_reported=true`、`all_finite=true`、`all_ok=true`。

## 6. 阶段 C 正式结果（C2 收敛/KKT 门失败）

归档：`results/magi_hg/etgi_v1_c_emission.json`（`protocol_sha256`/`design_sha256` 与新冻结协议一致；`runtime_seconds=340.620294`）；C2 单元归档目录：`results/magi_hg/etgi_v1_c2_cells/`（6 个文件）。

### C 门汇总

| 门 | 值 | 说明 |
|---|---:|---|
| `c1_profile_complete` | true | `profile_failures_total=0` |
| `c1_consistency_all_ok` | true | C1 一致性全部通过 |
| `c1_conditional_mean_finite` | true | 条件均值比较有限 |
| `j3_complete` | true | J3 完整且 `finite=true` |
| `c2_all_fits_converged_kkt` | **false** | 12 个 C2 拟合中 7 个未达到冻结 KKT/收敛门 |
| `c2_all_finite` | **false** | cell/global `all_finite` 谓词要求所有拟合 `fit_ok`（包含 KKT 收敛）且结果/参数有限；非因原始 NaN/Inf |
| `all_ok` | **false** | 由上述 C2 门失败导致 |

补充有限性事实：12 个 C2 拟合的 `all_finite_result=true`、`params_finite=true`，`failure_messages` 为空，`c2` 归档中无原始 NaN/Inf token（score `raw_nonfinite_count=0`、C2 cell `finite_ok=true`）；C 顶层 `all_finite=false` 是冻结代码中 `all_finite` 与 `gates.all_ok/c2_all_finite` 组合谓词的结果，不代表出现非有限数值。

### C1 与 J3 摘要

- C1 选中候选：`config_index=8`、`family="nb"`、`link="exp_linear"`、`tau=2.0`、`gain=null`；`mean_nll_eval128=1.3026721260437653`、`mean_nll_fit64=1.3026712438521328`；`profile_complete=true`、`profile_failures_total=0`、`consistency.all_ok=true`、`conditional_mean_vs_obs.finite=true`。
- J3：`complete=true`、`finite=true`、`ess=49528.59150778922`、历史下限 `20000.0`（`ess_floor_historical_met=true`）、`ess_fraction=0.2476429575389461`；`relative_se`：joint `0.28456942368043886`、marg_i `0.05536542018354022`、marg_j `0.03298845363049781`；`note` 保留“wide MC CI is not high-precision evidence; historical ESS floor is diagnostic only”。

### C2 拟合结果（12 个）

全部拟合均使用冻结设置 `C2_FIT_MAXITER=200`、`C2_KKT_TOL=1e-4`、`C2_FIT_GTOL=1e-4`，`gauge_mode="free"`；所有拟合 `final_eval_ok=true`、`mode_converged=true`、`gauge_ok=true`、`C_rank=4`、`all_finite_result=true`、`params_finite=true`。`mode_max_grad` 除 `ZM_2240 selected` 为 `3.367878065319019e-08` 外均 `<=1e-8`（全部拟合的 `mode_max_grad` 最大值为 `3.367878065319019e-08`；冻结 C2 门本身不单独施加 `mode_max_grad<=1e-8` 科学门，而以 `fit_ok` 的 KKT/gtol 组合门裁决）。失败项均因外层优化器未达到投影梯度门或线搜索失败：

| 动物 | 模型 | family/link | fit_ok | optimizer reason | nit | nfev | projected_grad_inf | `optimizer_gtol_reached` | mode_max_grad | objective |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| UCLA034 | selected | nb/exp_linear | false | max_iter | 200 | 222 | 0.774797590832419 | false | 2.4563906464436513e-11 | 8953.733230960828 |
| UCLA034 | baseline_exp_poisson | poisson/exp | true | gtol | 174 | 187 | 6.069157872623521e-05 | true | 1.354472090042691e-14 | 9111.46331396273 |
| ZFM-02373 | selected | nb/exp_linear | false | line_search_failed | 162 | 351 | 883376.4452610813 | false | 5.4076966238270074e-09 | 5358.184918921465 |
| ZFM-02373 | baseline_exp_poisson | poisson/exp | true | gtol | 164 | 178 | 9.147835977074692e-05 | true | 5.596634267135414e-13 | 5484.762032249307 |
| ZM_2241 | selected | nb/exp_linear | false | max_iter | 200 | 213 | 0.009405276763525983 | false | 2.7821117076776147e-09 | 6393.541912360837 |
| ZM_2241 | baseline_exp_poisson | poisson/exp | true | gtol | 126 | 132 | 7.613386389448973e-05 | true | 7.652212197228891e-14 | 6440.479481165359 |
| ZM_2240 | selected | nb/exp_linear | true | max_iter | 200 | 215 | 8.485350019782345e-05 | true | 3.367878065319019e-08 | 6448.4671604855785 |
| ZM_2240 | baseline_exp_poisson | poisson/exp | true | gtol | 185 | 198 | 7.505513727412705e-05 | true | 6.989254064393435e-09 | 6583.0946821738535 |
| CSH_ZAD_029 | selected | nb/exp_linear | false | max_iter | 200 | 211 | 0.020591440725240773 | false | 3.7763769888954357e-10 | 6331.449405688361 |
| CSH_ZAD_029 | baseline_exp_poisson | poisson/exp | false | max_iter | 200 | 212 | 0.10569089343241878 | false | 9.247186349981007e-10 | 6490.522749782155 |
| KS094 | selected | nb/exp_linear | false | max_iter | 200 | 216 | 0.3579321266013622 | false | 3.327416120413318e-10 | 5324.5119083803875 |
| KS094 | baseline_exp_poisson | poisson/exp | false | max_iter | 200 | 210 | 0.2195635255847609 | false | 9.742064932538597e-10 | 5355.232287967477 |

失败原因与冻结诊断一致：`C2_FIT_MAXITER=200` 不足以让 7 个拟合达到 `C2_KKT_TOL=1e-4`/gtol 门；ZFM-02373 selected 还触发 `line_search_failed`（且 `projected_grad_inf` 极大）。未尝试提高迭代上限、改变初值/优化器或放宽阈值；C2 失败显式保留，C 门为 `false`。

实现范围提示（rationale 35）：Laplace 引擎在 mode/fit/预测观测项中对 `exp_linear` 使用 `EXP_LINEAR_SMOOTH_WIDTH=0.05` 的 C∞ softplus 平滑替代，而 C1 解析矩与一致性以及 D/G 生成/预测使用精确 `C.link_eval`。因此 C2 的 exp-linear-NB 拟合目标属于平滑链接路径，不等同于 C1 的精确 exp-linear 发射；本轮门失败的直接表现是外层优化器未达冻结 KKT/gtol，但下一轮定位必须先用独立方向导数/一致性检查区分优化器行为与该已知概率律差异，不能把训练目标降低单独解释为精确 exp-linear-NB 的泛化优势。

## 7. 阶段 D–G 显式 blocked 归档

所有 blocked 归档均保持 `all_finite=true`（rationale 32 的 blocked 语义：仅表示已序列化数值有限），但 `gates.all_ok=false`、阶段 gate `pass=false`、`runtime_seconds=0.0`，未进行实质计算。

| 阶段 | `blocked_by` | 置位 blocked 标志 | 主要空结构/阻断字段 |
|---|---|---|---|
| D | `["C"]` | `blocked_by_c_gate=true` | `blocked_reasons=["c_gate_not_passed"]`、`results=[]`、`group_summaries={}`、`group_gates={}` |
| E | `["D"]` | `blocked_by_d_gate=true` | `e_gate.blocked_by="D"`、`animals={}`、无 `fits` 键 |
| F | `["D","E","C"]` | `blocked_by_c_gate=true`、`blocked_by_d_gate=true`、`blocked_by_e_gate=true` | `blocked_reasons=["d_gate_not_passed","e_gate_not_passed","c_gate_not_passed"]`、`fits=[]` |
| G | `["F"]` | `blocked_by_f_gate=true` | `blocked_reasons=["f_gate_not_passed"]`、`fits=[]`、`animals={}`、`bootstrap={}`、`freegen={}`、`gate_c_fixed.passed=false`、`promotion_gate={"passed":false,"scored":false,"promotion":"none"}` |

阶段 D 合成正确性、E 分割选择与 full fit、F 联合拟合、G 测试评估与 free generation 均未运行；不存在 D/E/F/G 实质结果或 G bootstrap/freegen 结果。C 门失败后的下游阻断符合预注册 stage-gate 规则（rationale 26/32/33）。

## 8. 最终 score / validation 与交付状态

### 8.1 `results/magi_hg/etgi_v1_score.json`

- schema：`magi_hg.etgi_v1.score.v1`；`protocol_sha256=c7e66e6d79619ddb60c178b6d18fb4b6028eb208ff6d0a6f489f75abfd06aa66`；`protocol_file_sha256=b50917fe7d188bd0154f9d7e3c35e6da16e23200e3405eee4502a2c74a429d48`；`design_sha256=bc3bdfbc560a215a16a579574f1c6505c9b80b126b38eba6bf5130824eae5196`
- 顶层标志：`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`、`amei_p1_status="HOLD"`、`amei_p1_freegen=false`
- 完整性与一致性：`protocol_ok=true`、`core_files_ok=true`、`historical_ok=true`、`blocked_chain_ok=true`、`frozen_ok=true`、`artifact_errors={A:[],B:[],C:[],D:[],E:[],F:[],G:[]}`、`c2_cells.c2_cells_ok=true`、`raw_nonfinite_count=0`、`nonfinite_raw_count=0`、`explicit_none_sentinel_count=7`
- 科学门：`stage_gates={A:true,B:true,C:false,D:false,E:false,F:false,G:false}`、`all_gates_true=false`、`gate_pass=false`；`upstream_gate_pass_for_chain` 与 expected blocked flags 一致（D 仅被 C 阻断；E 被 D 阻断；F 被 D/E/C 阻断；G 被 F 阻断）
- 数值有限性：`all_finite=true` 仅表示递归有限检查与原始 JSON 非有限 token 扫描通过，不代表科学门通过

### 8.2 `results/magi_hg/etgi_v1_validation.json`

- schema：`magi_hg.etgi_v1.validation.v1`；`protocol_frozen_ok=true`、`protocol_file_unchanged=true`、`design_file_unchanged=true`、`score_file_unchanged=true`、`frozen_ok=true`
- 29 项检查全部为 `true`：协议/设计/核心文件/历史保护、A–G 结构与 blocked 链、C2 cell 预期、原始非有限为零、score 各摘要重算一致、score 顶层标志与 `all_finite`、`protocol_compliance` 一致
- `all_checks_pass=true`、`errors=[]`、`all_finite=true`
- 说明：validation 的通过仅表示结构、冻结、历史保护、blocked 归档链与数值一致性检查通过，不表示 C 科学门通过；C 门仍为 `all_ok=false`，`score.gate_pass=false` 正确反映该失败。

### 8.3 产物清单

已生成并冻结/归档：

- `results/magi_hg/etgi_v1_protocol.json`
- `results/magi_hg/etgi_v1_a_transfer.json`
- `results/magi_hg/etgi_v1_b_clamp.json`
- `results/magi_hg/etgi_v1_c_emission.json`
- `results/magi_hg/etgi_v1_c2_cells/`（6 个 C2 单元归档）
- `results/magi_hg/etgi_v1_d_synthetic.json`
- `results/magi_hg/etgi_v1_e_fit.json`
- `results/magi_hg/etgi_v1_f_fit.json`
- `results/magi_hg/etgi_v1_g_eval.json`
- `results/magi_hg/etgi_v1_score.json`
- `results/magi_hg/etgi_v1_validation.json`
- `docs/MAGI_HG_ETGI_V1_RESULTS.zh-CN.md`

本轮无任何 promotion；AMEI P1、HNU1、高维非线性与真实联合漂移继续 `HOLD`。
