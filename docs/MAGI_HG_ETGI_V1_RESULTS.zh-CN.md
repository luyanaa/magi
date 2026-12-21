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

本轮按冻结协议严格执行 stage-gated 正式流程。**阶段 A 的正式门失败**：`complete_72=true`、`all_numeric_finite=true`、除 bootstrap 外的所有 A 子门均通过，但 `bootstrap_complete=false`，原因是 `eval_obs` 的 block bootstrap 中有 **75 个 undefined 样本（34 条路径）**，分布在 `KS094` 与 `ZM_2240` 的 `eval_obs.lag`/`eval_obs.rho` 统计上。该失败按设计冻结保留，未放宽阈值、未删除样本、未裁剪失败记录。

因此阶段 B–G 均按门控规则生成**显式 blocked 归档**，下游 D 合成正确性、E/F 拟合与 G 评估均未执行实质计算；不存在 `results/magi_hg/etgi_v1_c2_cells/` 目录。最终 `score.gate_pass=false`，`all_gates_true=false`；`all_finite=true` 仅表示所有归档数值与原始 JSON 令牌有限，不代表科学门通过。**本轮无 promotion、非 score**。AMEI P1 维持 `HOLD`（`P1-FREEGEN=false`）。

## 2. 协议冻结与历史保护

| 项目 | 值 |
|---|---|
| 设计文档 | `docs/MAGI_HG_ETGI_V1_DESIGN.zh-CN.md`（含 rationales 1–38） |
| `design_sha256` | `05c4a6eed0d4c0615b845e5e4cdb94d7eec501ffc67ee5575c16604238fa2e62` |
| `protocol_sha256`（canonical body SHA） | `96a6dc6a76e5766ac08a52834d2f638c66dc93c7a86214425bff2197d8294346` |
| `protocol_file_sha256` | `103c7284dc34f468108a5ea0d3441803372c0d79681e64c84c62aa4c9dbedc9a` |
| `results/magi_hg/etgi_v1_protocol.json` | 已最终重新冻结；`all_finite=true`；`frozen_checks.all_ok=true`；`design_sha_ok=true`；`protocol_canonical_body_sha_ok=true` |
| ETGI core 文件 | 11 个冻结核心文件全部纳入 `frozen_checks.etgi_core_code_sha256` |
| 历史冻结文件 | 19 个（8 个 AMEI/STCA + 11 个历史 FAIL）；全部存在且 SHA256 匹配 |
| 历史 FAIL 门复核 | 11 个历史 FAIL 文件的声明的失败门全部严格为 `false`；`historical_fails_ok=true` |
| Bridge/归档冻结 | `bridge_frozen_all_ok=true`；bridge/readonly 检查通过 |
| 兼容性合规 | `historical_unchanged=true`、`new_files_only=true`、`no_promotion_this_round=true`、`no_silent_clip_reinterpretation=true`、`no_silent_hessian_jitter=true`、`no_threshold_change_after_final_results=true` |

未修改 AMEI v1、STCA v1、Bridge v1、NRC v1 或旧 P0 产物、结果与 FAIL 记录。阈值未放宽：`C2_FIT_MAXITER=200`、`C2_KKT_TOL=1e-4`、`D_LBFGS_MAXITER=2000`、`D/E/F_KKT_TOL=1e-3`、`D_FD_TOL=1e-4`、`EXP_LINEAR_SMOOTH_WIDTH=0.05`；D 恢复门累计阈值 `mean_rel<=0.10`、`var_rel<=0.25`、`cov_frob<=0.35`、`NLL gap<=0.03`、`min_seed_frac>=0.8` 均保持冻结值。

### 2.1 随机种子与关键冻结常数

- A bootstrap：`A_BOOT_SEED_PREFIX="magi_hg.etgi_v1.a.boot|"`，`A_BOOT_B=200`，`block=20`，CI `0.95`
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

实际逐阶段模块命令与结果：

| 阶段 | module 命令后缀 | 退出码 | 进程墙钟（约） | 归档 `runtime_seconds` | 阶段结果 |
|---|---|---:|---:|---:|---|
| A | `etgi_v1_a_transfer formal` | 0 | 25.8 s | 24.577056 | 正式执行；`gates.all_ok=false`（`bootstrap_complete=false`）；`all_finite=true` |
| B | `etgi_v1_b_clamp formal` | 1 | 2 s | 0.0 | `status="blocked"`；`blocked_by=["A"]`；未执行复现/扫描 |
| C | `etgi_v1_c_emission formal` | 0 | 1 s | 0.0 | 显式 blocked；`blocked_by=["A","B"]`；未执行 C1/J3/C2 |
| D | `etgi_v1_d_synthetic formal` | 0 | 1 s | 0.0 | 显式 blocked；`blocked_by=["A","B","C"]`；未执行合成正确性 |
| E | `etgi_v1_e_fit formal` | 0 | 1 s | 0.0 | 显式 blocked；`blocked_by=["D"]`；未执行拟合 |
| F | `etgi_v1_f_fit formal` | 0 | 1 s | 0.0 | 显式 blocked；`blocked_by=["D","E","C"]`；未执行拟合 |
| G | `etgi_v1_g_eval formal` | 0 | 1 s | 0.0 | 显式 blocked；`blocked_by=["F"]`；未执行评估/生成 |

最终评分与独立验证实际命令：

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v1_score score

PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v1_score validate
```

- `score`：退出码 0，`seconds=0.510`，输出 `GATES {'A': False, ..., 'G': False}`、`GATE_PASS False ALL_FINITE True`
- `validate`：退出码 0，29 项检查全部通过（在结果报告写入后再次运行，`results_doc_present=true`）

## 4. 阶段 A 正式结果（失败门保留）

归档：`results/magi_hg/etgi_v1_a_transfer.json`（schema `magi_hg.etgi_v1.a_transfer.v1`）

- 单元完整性：`n_animals=6`、`n_probes=12`、`n_cells_seen=72`、`n_units_expected=72`；`complete_72=true`
- 非有限：`nonfinite_paths=[]`、`nonfinite_count=0`；`all_finite=true`（A 的 `all_finite` 仅绑定非有限检查，不绑定门通过）
- 数值精度与结构门：
  - `gh_cross_ok=true`：`gh_cross_max_abs_diff=9.194034422677078e-16`（worst: `UCLA034/train/softplus`）
  - `match_ok=true`：`match_max_abs_err=1.0302869668521453e-13`、`match_max_rel_err=2.821367974655821e-13`、`match_mean_abs_err_max=3.803877291125788e-14`、`match_mean_rel_err_max=1.3502716000570675e-13`；`match_solver_converged_failures=0`、`match_zero_target_count=0`
  - `identity_ok=true`：`identity_max_abs_err=1.1059455573558807e-08`、`identity_max_rel_err=2.420337299972286e-14`、`identity_failures=0`
  - `alpha_unit_ok=true`：`alpha_unit_failures=0`
  - `softplus_bound_ok_poisson=true`：`bound_poisson_max_exceed=-9.163843763570004e-05`（门通过）
  - `softplus_bound_ok_nb_r1=true`：`bound_nb_r1_max_exceed=-4.6640484319027944e-05`（门通过）
  - `correlations_complete_finite=true`：`undefined_correlation_total=0`
  - `all_numeric_finite=true`
  - 样本窗口诊断（非理论门，按 rationale 12）：`sample_window_v_lambda_over_vmax_count=7`，仅作有限样本/滤波后验诊断记录

### A 门失败项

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
| `bootstrap_complete` | **false** | **75 个 undefined bootstrap 样本 / 34 条路径**（`eval_obs` 的 `lag` 与 `rho`，涉及 `KS094`、`ZM_2240`） |
| `correlations_complete_finite` | true | 相关统计完整且有限 |
| `all_ok` | **false** | 由上述 `bootstrap_complete=false` 导致 |

A 的失败是冻结协议下的严格科学门失败：不完整 bootstrap CI 被显式保留于归档与门中，未进行样本删除、阈值修改或结果覆盖；因此按 stage-gate 规则停止下游实质计算。

## 5. 阶段 B–G 显式 blocked 归档

所有 blocked 归档均保持 `all_finite=true`（rationale 32 的 blocked 语义：仅表示已序列化数值有限），但 `gates.all_ok=false` 且 `gate` 对象的 `pass=false`；`runtime_seconds=0.0`，未进行实质计算。

| 阶段 | `blocked_by` | 置位 blocked 标志 | 主要空结构/阻断字段 |
|---|---|---|---|
| B | `["A"]` | `blocked_by_a_gate=true` | `status="blocked"`、`gates={"all_ok":false,"blocked_by_a_gate":true}`、`reproduction.animals={}`、`scan.animals=[]`、`archive_sha256=null` |
| C | `["A","B"]` | `blocked_by_a_gate=true`、`blocked_by_b_gate=true` | `c1={}`、`j3={}`、`c2={}`、`blocked_reasons` 明确；无 C2 cell 文件 |
| D | `["A","B","C"]` | `blocked_by_a_gate=true`、`blocked_by_b_gate=true`、`blocked_by_c_gate=true` | `results=[]`、`group_summaries={}`、`group_gates={}` |
| E | `["D"]` | `blocked_by_d_gate=true`、`blocked_by_c_gate=false` | `e_gate.blocked_by="D"`、`animals={}`、省略 `fits` 键 |
| F | `["D","E","C"]` | `blocked_by_d_gate=true`、`blocked_by_e_gate=true`、`blocked_by_c_gate=true` | `fits=[]`、`blocked_reasons=["d_gate_not_passed","e_gate_not_passed","c_gate_not_passed"]` |
| G | `["F"]` | `blocked_by_f_gate=true` | `gates={"all_ok":false,"blocked_by_f_gate":true}`、`fits=[]`、`animals={}`、`bootstrap={}`、`freegen={}`、`gate_c_fixed.passed=false`、`promotion_gate={"passed":false,"scored":false,"promotion":"none"}` |

阶段 A 之外的所有下游实质内容（B 归档复现与扫描、C1/J3/C2、D 合成恢复/FD/模式/KKT、E 分割选择与 full fit、F 联合拟合、G 测试评估与 free generation）均未运行；A/B/C 门在 score 中均记录为 `false`，D/E/F/G 均记录为 `false`。这符合预注册的“先前门失败则写显式 blocked 归档并停止下游”规则（rationale 26/32/33）。

## 6. 最终 score / validation 与交付状态

### 6.1 `results/magi_hg/etgi_v1_score.json`

- schema：`magi_hg.etgi_v1.score.v1`；`protocol_sha256=96a6dc6a76e5766ac08a52834d2f638c66dc93c7a86214425bff2197d8294346`；`protocol_file_sha256=103c7284dc34f468108a5ea0d3441803372c0d79681e64c84c62aa4c9dbedc9a`；`design_sha256=05c4a6eed0d4c0615b845e5e4cdb94d7eec501ffc67ee5575c16604238fa2e62`
- 顶层标志：`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`、`amei_p1_status="HOLD"`、`amei_p1_freegen=false`
- 完整性与一致性：`protocol_ok=true`、`core_files_ok=true`、`historical_ok=true`、`blocked_chain_ok=true`、`artifact_errors={A:[],B:[],C:[],D:[],E:[],F:[],G:[]}`、`c2_cells.c2_cells_ok=true`（C blocked，无 cell 文件属预期）、`raw_nonfinite_count=0`、`explicit_none_sentinel_count=7`
- 科学门：`stage_gates={A:false,...,G:false}`、`all_gates_true=false`、`gate_pass=false`
- 数值有限性：`all_finite=true`（基于递归有限检查与原始 JSON 非有限令牌扫描，不含科学门含义）

### 6.2 `results/magi_hg/etgi_v1_validation.json`

- schema：`magi_hg.etgi_v1.validation.v1`；`protocol_frozen_ok=true`、`protocol_file_unchanged=true`、`design_file_unchanged=true`、`score_file_unchanged=true`
- 29 项检查全部为 `true`：协议/设计/核心文件/历史保护、A–G 结构与 blocked 链、C2 cell 预期、原始非有限为零、score 各摘要重算一致、score 顶层标志与 `all_finite`、`protocol_compliance` 一致
- `all_checks_pass=true`、`errors=[]`、`all_finite=true`
- 说明：validation 的通过仅表示**结构、冻结、历史保护、blocked 归档链与数值一致性检查通过**，不表示 A 的科学门通过；A 门仍为 `all_ok=false`，`score.gate_pass=false` 正确反映该失败。

### 6.3 产物清单

已生成并冻结/归档：

- `results/magi_hg/etgi_v1_protocol.json`
- `results/magi_hg/etgi_v1_a_transfer.json`
- `results/magi_hg/etgi_v1_b_clamp.json`
- `results/magi_hg/etgi_v1_c_emission.json`
- `results/magi_hg/etgi_v1_d_synthetic.json`
- `results/magi_hg/etgi_v1_e_fit.json`
- `results/magi_hg/etgi_v1_f_fit.json`
- `results/magi_hg/etgi_v1_g_eval.json`
- `results/magi_hg/etgi_v1_score.json`
- `results/magi_hg/etgi_v1_validation.json`
- `docs/MAGI_HG_ETGI_V1_RESULTS.zh-CN.md`

未生成 `results/magi_hg/etgi_v1_c2_cells/`（C 被上游阻塞，符合协议）。本轮无任何 promotion；AMEI P1、HNU1、高维非线性与真实联合漂移继续 `HOLD`。
