# MAGI-HG P0-H / P0-I / P0-J：平稳均值/方差校准、直接 Laplace 目标优化与失配分解结果

> 结果报告。所有结论仅基于本轮冻结协议、冻结 cell、汇总 score 与 validation；`scored=false`、`promotion="none"`。本轮未改变任何旧冻结设计、旧协议、旧归档、旧门槛或新冻结设计/协议 SHA；真实 6 鼠 P1 联合漂移拟合保持 HOLD（`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`）。

## 0. 冻结指纹与归档文件

### 0.1 旧冻结文件（只读，SHA 未变化）

| 文件 | SHA-256 |
|---|---|
| `docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md` | `71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc` |
| `docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md` | `ffefc0be6e1ec28c8fbd71f88dc4489d1f5b09640177ddff721cf77184b8c2c6` |
| `results/magi_hg/p0defg_protocol.json` | `5ef6eed3c667826720f9f70322404afd704bab67cb8277eb3bbd58fe194d90a2` |
| `experiments/magi_hg_round/m6_plds.py` | `4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e` |
| `docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md` | `fd57b87690c2aacf8d1da6a6fe89ad707fd987872f20a60b265e449b9066555c` |
| `results/magi_hg/p0e_emission_ablation_sim.json` | `968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4` |
| `experiments/magi_hg_round/p0defg_common.py` | `8842ab473b5d2d6f6d9f5ec084aaaf461d089ab90f16d1ff7f7fbe09b3bed560` |
| `experiments/magi_hg_round/p0e_emission_ablation.py` | `c5cad296f9b6666098a6358c4bd30dec5eacb34eeb5f9d624dac33b25a4d6708` |
| `experiments/magi_hg_round/p0g_optimizer_audit.py` | `9d6a22f2d2d301628818b9be725d16758d8b287cc59bb17df93b35d979ba04fa` |
| `docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_RESULTS.zh-CN.md` | `9a0f0306bc15619539229fcd0ea0ea9188444c44569dc47850007b8ef5cf3695` |

旧 P0-A/B/C、P1 cells、P0-G/D/E/F 归档 `results/magi_hg/p0*.json` 及 cells 均保持只读，未重跑、未改写。

### 0.2 本轮冻结文件（只读，SHA 未变化）

| 文件 | SHA-256 |
|---|---|
| `docs/MAGI_HG_P0HIJ_STATIONARY_CALIBRATION_LAPLACE_MISMATCH_DESIGN.zh-CN.md` | `b1bfb309de3825e5fa6d5646360e48ba786821dfb530b80d3aaa7025df234583` |
| `results/magi_hg/p0hij_protocol.json` | `40f404958a53d09865303a5922ec3702c35fe32f53f041d584230d2a2291bacb` |

### 0.3 本轮实现、score 与 validation 文件

| 文件 | SHA-256 |
|---|---|
| `scripts/magi_hg_p0hij_freeze_protocol.py` | `0c93074e0d4328be616ec9ffce166fbc0a7b205430b4eb2bafa40a7058b8a6ed` |
| `experiments/magi_hg_round/p0hij_common.py` | `5ad1b085cf3a2f198a8d347737d9381545afe91558f28b3acac7a6bc01939212` |
| `experiments/magi_hg_round/p0h_stationary_calibration.py` | `38612a720818dbcd92bc430ee2e695b8e14310448b173c78dc2f4df83c0ee675` |
| `experiments/magi_hg_round/p0i_laplace_direct.py` | `4da5d0d3e166a53f52189e1c9a6950ae628ef528616bc776b857e4a31d86f161` |
| `experiments/magi_hg_round/p0j_mismatch_decomposition.py` | `0a6c90a7f15b56b48411bf778c3c681d028538b8878045dc543cbdf489ee25b3` |
| `results/magi_hg/p0h_stationary_calibration_score.json` | `799945f404ddd0b2377528c05fc0b798ea2fc415f2e1d728408fc5145705d628` |
| `results/magi_hg/p0h_stationary_calibration_validation.json` | `aeecaefddcc91acf118ea87a280e8ef07346808c987c458d181003fd3b9a234f` |
| `results/magi_hg/p0i_laplace_direct_score.json` | `805009e2d2243ff5a8933559bb5d0e6bf847321f00cce9392fa5eb5a81c21ef3` |
| `results/magi_hg/p0i_laplace_direct_validation.json` | `3e3e0477ab6c565400ac6bfb62e0e8f7d9f1956ddf78dae0da6f57875eb4e53e` |
| `results/magi_hg/p0j_mismatch_decomposition_score.json` | `6b3503af48d140e20b1d8e27cabeefecc0255228f8775cd3379788ce4080b862` |
| `results/magi_hg/p0j_mismatch_decomposition_validation.json` | `efc3967677b43619fbb5f9a920002f92a824e5e8c95b8abee0d02095ca1a296f` |

### 0.4 本轮 cell 文件 SHA-256

P0-H cells 路径模式：`results/magi_hg/p0h_stationary_calibration_cells/<animal>_p0h_stationary_calibration_cell.json`。

| P0-H cell | SHA-256 |
|---|---|
| `CSH_ZAD_029` | `2632c2569f8b4cbc3d713d51a73f21c667829edda30103352991b673cb4dfec7` |
| `KS094` | `cb9f6e7873b24ce188f7fc1b99ccef2662776f45f04619ab347a2f7708b69d47` |
| `UCLA034` | `0ebd6d3984fb48fd98269c60c7ea3c1b48c8b5b6d61f1faa1c4c7c10fd7be09e` |
| `ZFM-02373` | `9db5857ba7e6dd468f1f0e51bb59d2dad92b3ef9435625e384c585aefccc5a28` |
| `ZM_2240` | `b42eb586ed46135515f8672d7119d9b10e254a3c4a566596a68fbb1baf643cd8` |
| `ZM_2241` | `28f2b6de2a57697ca8f6b37e6ff87c5d5a09c271af0bed5088369cd62e6a9777` |

P0-I cells 路径模式：`results/magi_hg/p0i_laplace_direct_cells/<cell>_p0i_laplace_direct_cell.json`。

| P0-I cell | SHA-256 |
|---|---|
| `CSH_ZAD_029` | `0c19401db2fe8e6909baa39b8d058c469457abb55127539c34e4cb9b15dc98f6` |
| `KS094` | `b09e4884cfa9ff197e37f1b4469da0130e2c1110ef4901e982fc8594c2300e96` |
| `UCLA034` | `7b356ea79f3ef8e62b7dabadf52f8210418bc54cd8b116343bda5df477731186` |
| `ZFM-02373` | `fceae61a605f056fe656982ef96e15271ad454d835cfc7d5a5b62cc2a3ca9801` |
| `ZM_2240` | `d3345243026dc73751685fc6d3db21364355241279ec0fdfb20055b9d9db1c25` |
| `ZM_2241` | `56b2704b9f395ed42be406ee472187dd4590bdc147a9aa0ed890d55b571eeb8e` |
| `sim_d1` | `cefb0e0b2dc61ceee0e2aaab15deb9a3fa488262832c90a90a340f2af4383285` |
| `sim_d2` | `04b9c7f9b7f009a889335635e63631fd713c43e38823ad673ad4c5315ecdf7fb` |

P0-J cells 路径模式：`results/magi_hg/p0j_mismatch_decomposition_cells/<animal>_p0j_mismatch_decomposition_cell.json`。

| P0-J cell | SHA-256 |
|---|---|
| `CSH_ZAD_029` | `f6f5ffe26d40750e2ad4796574712ce6cfbf817336a101a5c7d7a0147d747eca` |
| `KS094` | `c73e6d884700a92c709ad1e621de5670b953a4e386bebde94d4d759dbdf29331` |
| `UCLA034` | `f7fcdec28678fcb9a85fd73717c034bfe7b394357e4451a9557dced56c7a5e39` |
| `ZFM-02373` | `d99e776b3c3b399691acbf07adb3d38a0e61ced268299e752b0ae74f1f4c71f5` |
| `ZM_2240` | `4275cb614eae61d03cad928e02787b87f088eed4f02caf714c3500a084d06403` |
| `ZM_2241` | `6bfb4b6b17593192460659d4a52a268293506413402910feab53730a9808820e` |

### 0.5 执行、验证与结论总览

| 阶段 | verdict | 门向量 | validation | 主要结论 |
|---|---|---|---|---|
| P0-H | `FAIL` | `H-PROTO=true, H-DATA=true, H-REPRO=true, H-CAL=false, H-CAUSAL=true, H-FINITE=true, H-VAR-ABS=false` | 37/37 checks true，`all_checks_pass=true` | H2 可行且通过校准，但 H4 数学不可行（5/72 探针），H-CAL=false；绝对方差门预注册阈值下 E1/E3 均无臂满足 H-VAR-ABS |
| P0-I | `FAIL` | `gates` 与 `gates_core`：`I-PROTO=true, I-DATA=false, I-GRAD-FD=false, I-FINITE=true` | 57/57 checks true，`all_checks_pass=true` | 3 只真实动物 FD 超过 `1e-4`；sim_d2 PF 参考 ESS 失败并使 `I-DATA=false`；所有 cell 的 I2 均未通过全部五门 |
| P0-J | `PASS` | `J-PROTO=true, J-DATA=true, J-FINITE=true, J-IDENTITY=true, J-FIT-CONSISTENT=true` | 39/39 checks true，`all_checks_pass=true` | 恒等分解正确；但 `primary_arms_both_temporal_dominant=false`，`next_phase_priority=[]`；不能声称 H0 与 E3_frozen 均时间主导 |

三阶段 validation 均只验证结构、冻结引用、SHA、有限性、门向量与汇总一致性，不以 `verdict=PASS` 为通过条件；P0-H/P0-I 的 `FAIL` 是如实报告的科学/优化结果。全部新 JSON 顶层 `"scored": false`、`"promotion": "none"`；P0-I score 顶层没有 `all_finite` 键，但全部 8 个 cell 的 `all_finite=true` 且 `I-FINITE=true`。

## 0.6 旧问题勘误与本轮口径披露

1. **P0-D 上尾方向 bug**：旧 P0-D 归档使用 `gammaincc(k, λ) = P(Y ≤ k-1)`，上尾方向错误；旧归档只读，未修改。本轮 P0-H/P0-I/P0-J 公共模块只以上尾 `gammainc(k, λ) = P(Y ≥ k)` 为正确定义，并在 `check` 中与直接 Poisson 求和一致性检查；`check_tail_direction` 结果 `ok=true, max_abs_diff=4.18554080283684e-14`。
2. **P0-G 收敛门放行**：旧 P0-G 的 `G-CONV` 将 `converged or line_search_exhausted` 放行；本轮 P0-I 改为五门拆分：`G-TERMINATE`、`G-MONO`、`G-STATIONARY`、`G-REFERENCE`、`G-RECOVERY`，`line_search_exhausted` 不再通过 `G-TERMINATE`。
3. **P0-F/E4 惩罚目标偏置**：带惩罚目标 $J_\lambda=\ell-\lambda R$ 上最大化会结构性偏向网格最小 $\lambda=0.01$，不能据此判定投影方差正则无效；本轮不重跑 E4，P0-H 的 H2/H4 采用显式训练窗方差约束而非 $\lambda$。
4. **旧 S-VAR 相对误差口径**：旧 P0-F `S-VAR` 仅要求相对误差 ≤ E0 +0.25，历史上 E1/E3 相对误差 `3617.0465992994486` / `2187.9814672311177` 仍通过；本轮新增绝对方差指标 `cond_var_nmae`、`cond_var_rel_floor` 与 `free_fano_abs_err`，并预注册 `H-VAR-ABS`，不回溯修改旧门槛。
5. **H4 数学不可行原因**：NB 内在方差下界为 $\lambda+\lambda^2/r$；当训练窗目标方差低于该下界时，$s$ 扫描区间 $[\log 10^{-4},\log 10^2]$ 内无符号变化，边界 $s=10^{-4}$ 仍达不到目标方差；因此 H4 探针被标记 `feasible=false`，不做伪造匹配，也不放宽阈值。
6. **P0-A 旧口径勘误**：`std_resid_sq>1` 计数为 `10/12` 而非 `12/12`；P0-A 积分解码器不可替代解码器；`phi=0.995` 为代理设置；`0.20` 保持不变，未改为 `0.201`。
7. **P0-I `I-DATA` 汇总口径**：score 的 `I-DATA` 汇总除了 `data_checks.ok`、`train_only` 外，也纳入每个 cell 的 `checks.reference_ok`；因此 sim_d2 的 PF 参考 ESS 失败会使 `I-DATA=false`，但 sim_d2 的 `data_checks_ok=true`、`train_only=true`，不是训练/评估数据污染。

---

## 1. P0-H：平稳均值/方差校准

### 1.1 设置与总体门

- 使用 P0-E 冻结 E1/E3 参数，不重新拟合；H0=E1 不校准、H1=E1 均值截距校准、H2=E1 均值+方差联合校准、H3=E3 均值校准、H4=E3 均值+方差联合校准；`E3_frozen` 为原 E3 不校准对照（不纳入主臂）。
- 训练窗只使用 bins `0..439`（440 bins、12 探针），校准后重新执行因果 Laplacian 滤波（`n_steps=668`, `max_newton=25`, `tol=1e-8`）、预测、PIT、尾部与自由生成；潜态维数保持 `k=4`。
- 预注册阈值不变：`feasible_fraction_min=0.75`、`mean_cal_rel_tol=1e-6`、`var_cal_rel_tol=1e-5`、`cond_var_nmae_tol=0.25`、`free_fano_abs_err_tol=0.50`、`param_max_abs_diff=1e-12`、`metric_max_abs_diff=1e-8`。
- 六只动物 cell 的 `checks` 一致：`protocol_ok=true, data_checks_ok=true, train_only=true, calibration_ok=false, causal_ok=true, h0_repro_ok=true, e3_frozen_param_diff=0.0, all_arms_filter_finite=true, all_finite=true`。
- H0 复现：每动物 `repro_h0.pass=true`、`param_max_abs_diff=0.0`、`max_abs_diff=0.0`，`scope_all_abs_diff` 与 `free_metric_abs_diff` 各关键指标均为 `0.0`；E3_frozen 参数最大差 `0.0`。
- 汇总 gate：`H-PROTO=true, H-DATA=true, H-REPRO=true, H-CAL=false, H-CAUSAL=true, H-FINITE=true, H-VAR-ABS=false`；`verdict="FAIL"`，`scored=false`，`promotion="none"`，`all_finite=true`。

### 1.2 各臂队列中位数（6 只动物）

| 臂 | NLL 中位 | tail_mae 中位 | tail_max_abs 中位 | cond_var_abs_err 中位 | cond_var_nmae 中位 | cond_var_rel_floor 中位 | 旧 cond_var_rel_err 中位 |
|---|---:|---:|---:|---:|---:|---:|---:|
| H0 | 1.4167911039514849 | 0.0028157702559988666 | 0.12155675940165003 | 1.5947043545004598 | 0.45936726059065613 | 0.7170749848533755 | 3617.0465992994486 |
| H1 | 1.4011000559680322 | 0.0021820715219419227 | 0.06680920160588733 | 1.756730085876425 | 0.3967369120314357 | 0.5386979824233096 | 2621.171739153403 |
| H2 | 1.3923351687494336 | 0.002142707906166312 | 0.061359646886617145 | 1.3589049400820867 | 0.300231746075489 | 0.5625383893974643 | 2501.5100477094975 |
| H3 | 1.4241929432136482 | 0.004148686059978311 | 0.06841265807502911 | 2.4655680636874866 | 0.3052122436526127 | 0.789297102920351 | 2045.8059790559712 |
| H4 | 1.4123443016491368 | 0.002340170261711533 | 0.058333443280061834 | 1.3979763086873613 | 0.30788676154489614 | 0.5991362056164008 | 2711.4721036716774 |
| E3_frozen | 1.4211430067270578 | 0.005540564089770234 | 0.11335421154923495 | 2.6362758843505367 | 0.3119267216727032 | 0.8534033825146596 | 2187.9814672311177 |

| 臂 | free_mean_rel_err 中位 | free_fano_abs_err 中位 | free_lag1_abs_err 中位 | free_cov_rel_frob 中位 | free_corr_rel_frob 中位 | PIT mean 中位 | PIT var 中位 |
|---|---:|---:|---:|---:|---:|---:|---:|
| H0 | 0.729378747598663 | 0.9775961543592258 | 0.1255787841806939 | 0.404916245057123 | 0.4203717787864776 | 0.4734472261373894 | 0.07422604271505069 |
| H1 | 0.5756139346457438 | 0.8853908309253059 | 0.12400819169495228 | 0.34608870368101585 | 0.4011762980077542 | 0.49888105188870346 | 0.07619646779961438 |
| H2 | 0.6038049241804849 | 0.49528931379843283 | 0.13646821937826864 | 0.2655188158769066 | 0.38182185222677534 | 0.5048237830784321 | 0.07780494929003579 |
| H3 | 0.5488903750587368 | 0.971396874782045 | 0.2174967518975789 | 0.46696698457804975 | 0.3974116435471088 | 0.517547852968205 | 0.07859373772512329 |
| H4 | 0.5779217998930187 | 0.5139842116848303 | 0.2597368031183536 | 0.49803867179966027 | 0.4747305560990177 | 0.5002150792702904 | 0.08053320515975187 |
| E3_frozen | 0.6123586505943353 | 0.842920319689813 | 0.2208743885410463 | 0.4950141404734537 | 0.411184789356278 | 0.5051801432396097 | 0.07542026839497759 |

| 臂 | stationary_fit_mean_rel_err 中位 | stationary_fit_var_rel_err 中位 | stationary_eval_mean_rel_err 中位 | stationary_eval_var_rel_err 中位 | calibration_feasible_fraction 中位 |
|---|---:|---:|---:|---:|---:|
| H0 | 0.39637144306593397 | 0.6013548953655561 | 0.720753922275259 | 1.1700256646080427 | 1.0 |
| H1 | 3.4638320934528455e-14 | 0.2779441913343002 | 0.5628759248247379 | 0.9761004429015706 | 1.0 |
| H2 | 2.524814528236017e-12 | 0.0009689922713676221 | 0.5605662037989192 | 0.7970955918367715 | 0.9166666666666666 |
| H3 | 9.69236465537822e-15 | 0.2966754559254984 | 0.5628759248247379 | 1.3803519771676407 | 1.0 |
| H4 | 3.2497126164387055e-12 | 0.011870222907178816 | 0.5628759248272353 | 0.824759105971671 | 0.08333333333333333 |
| E3_frozen | 0.056964248487432756 | 0.36863081407417153 | 0.6297178290486234 | 2.2102587044518134 | 1.0 |

### 1.3 H2/H4 可行性与失败原因

| 动物 | H2 feasible_fraction | H2 失败原因 | H4 feasible_fraction | H4 失败原因 |
|---|---:|---|---:|---|
| `ZM_2240` | 1.0 | 无 | 0.0（0/12） | `probe_X:below_min_variance_no_sign_change_s_lower_endpoint` |
| `ZFM-02373` | 1.0 | 无 | 0.08333333333333333（1/12） | `probe_X:below_min_variance_no_sign_change_s_lower_endpoint` |
| `UCLA034` | 0.8333333333333334 | `probe_4`、`probe_5`: `below_min_variance_no_sign_change_s_lower_endpoint` | 0.0（0/12） | `probe_X:below_min_variance_no_sign_change_s_lower_endpoint` |
| `ZM_2241` | 0.75 | `probe_6`、`probe_8`、`probe_11`: `below_min_variance_no_sign_change_s_lower_endpoint` | 0.08333333333333333（1/12） | `probe_X:below_min_variance_no_sign_change_s_lower_endpoint` |
| `CSH_ZAD_029` | 0.9166666666666666 | `probe_0:mean_tol_failed` | 0.16666666666666666（2/12） | `probe_X:below_min_variance_no_sign_change_s_lower_endpoint` |
| `KS094` | 0.9166666666666666 | `probe_9:below_min_variance_no_sign_change_s_lower_endpoint` | 0.08333333333333333（1/12） | `probe_X:below_min_variance_no_sign_change_s_lower_endpoint` |

- H2 六只动物 `calibration_pass=true`；H4 六只动物 `calibration_pass=false`。H4 全队列仅 `5/72` 探针可行，`calibration_feasible_fraction` 中位数 `0.08333333333333333 < 0.75`，因此 `H-CAL=false`。
- H4 不可行探针全部归因为 NB 内在方差下界 $\lambda+\lambda^2/r$ 高于训练窗目标方差，扫描区间内最小方差端仍无符号变化；`s` 下界为 `1e-4`，不改阈值、不伪造匹配。
- H-CAL 中 H1/H3 的均值校准中位相对误差分别为 `3.4638320934528455e-14`、`9.69236465537822e-15`；H2 均值与方差校准中位相对误差分别为 `2.524814528236017e-12`、`0.0009689922713676221`；失败由 H4 可行性门决定。

### 1.4 H-VAR-ABS 与结论

- 预注册 `H-VAR-ABS`：E1（H1/H2）与 E3（H3/H4）各自至少一个校准臂的队列中位数同时满足 `cond_var_nmae ≤ 0.25` 且 `free_fano_abs_err ≤ 0.50`；任一基模型不满足则整体 false。
- `variance_absolute_gate = {"E1":{"any_ok":false,"arms":{"H1":false,"H2":false}},"E3":{"any_ok":false,"arms":{"H3":false,"H4":false}}}`。
- 各校准臂中位数对照：H1 `cond_var_nmae=0.3967369120314357 > 0.25`、`free_fano_abs_err=0.8853908309253059 > 0.50`；H2 `cond_var_nmae=0.300231746075489 > 0.25`（尽管 `free_fano_abs_err=0.49528931379843283 ≤ 0.50`）；H3 `0.3052122436526127 > 0.25`、`0.971396874782045 > 0.50`；H4 `0.30788676154489614 > 0.25`、`0.5139842116848303 > 0.50`。
- 相对 H0，H2 改善 NLL（`1.4167911039514849 → 1.3923351687494336`）、`cond_var_nmae`（`0.45936726059065613 → 0.300231746075489`）与 `free_fano_abs_err`（`0.9775961543592258 → 0.49528931379843283`），但未达到预注册绝对门；H4 方差校准本身数学不可行。P0-H 结论为 `verdict=FAIL`，`H-CAL=false`、`H-VAR-ABS=false`，其余协议/数据/复现/因果/有限性门通过；不因失败修改阈值或结论。

---

## 2. P0-I：直接 Laplace 目标优化

### 2.1 设置、核心门与验证

- 仿真 `sim_d1`、`sim_d2`：$T=240$、$n=8$、模型 E0 Exp-Poisson，使用新 seed label `p0i_sim_v1`；初始化 `p0i_sim_init_v1`；参考推断 d=1 细网格 HMM（301/401/501 点，检查差 ≤ `0.001`），d=2 bootstrap 粒子滤波（N=20000，3 个固定种子，`ess_min_fraction=0.05`）。
- 真实面板：6 只动物、模型 E1 Softplus-Poisson、潜态维数 `k=4`、训练切片 bins `0..439`、12 探针；不运行 I3；真实参考比较为 `F(I2) ≥ max(F(I0),F(I1)) - 1e-6`。
- 预注册阈值不变：`projected_grad_tol=1e-4`、`grad_fd_tol=1e-4`（eps=`1e-5`）、`reference_tol_sim=1e-3`、`reference_tol_real=1e-6`、`mono_tol=1e-8`；恢复门 `mean_rel_tol=0.25`、`var_rel_tol=0.5`、`proj_cov_rel_tol=0.5`、`lag1_cov_rel_tol=0.5`。
- score：`schema="magi_hg.p0i.score.v1"`、`verdict="FAIL"`、`core_all_pass=false`、`i2_all_pass=false`、`protocol_ok=true`、`scored=false`、`promotion="none"`；`gates` 与 `gates_core` 均为 `{"I-DATA":false,"I-FINITE":true,"I-GRAD-FD":false,"I-PROTO":true}`。
- 全部 8 个 cell 的 `protocol_ok=true`、`data_checks_ok=true`、`train_only=true`、`all_finite=true`；score 顶层无 `all_finite` 键，但 `I-FINITE=true`。
- `I-GRAD-FD=false` 由 3 只真实动物 FD 失败造成；`I-DATA=false` 由 sim_d2 的 PF 参考检查 `reference_ok=false` 被 aggregate 纳入 `I-DATA` 造成（其数据与训练切片检查本身通过）。未放宽任何阈值。
- validation：`all_checks_pass=true`，57/57 checks true；`verdict="FAIL"` 为真实结果。

### 2.2 梯度有限差分检查（I-GRAD-FD）

| cell | fd_ok | init max grad rel_frob | init logdet rel_frob | truth max grad rel_frob | raw_chain max_rel_err (ok) |
|---|---:|---:|---:|---:|---:|
| `sim_d1` | true | 1.3627090135067327e-08 | 1.6913937869143934e-09 | 9.692752977380018e-09 | 9.391393031299433e-08 (true) |
| `sim_d2` | true | 5.2570620122087815e-08 | 7.435637704776646e-09 | 8.826856114297508e-09 | 2.1732546663145632e-08 (true) |
| `ZM_2240` | true | 1.3442285568309992e-05 | 1.236444186137208e-08 | — | 8.75464939739222e-07 (true) |
| `ZFM-02373` | false | 1.7076413351258638e-04 | 3.457448224709593e-09 | — | 1.134603835590335e-04 (true) |
| `UCLA034` | true | 1.2032535724488243e-05 | 2.3529770191782182e-09 | — | 2.0677030997862111e-04 (true) |
| `ZM_2241` | false | 2.0907528046537453e-04 | 1.1825537357137152e-09 | — | 1.7403586576487343e-05 (true) |
| `CSH_ZAD_029` | false | 4.8244794321931515e-04 | 6.327439143672291e-09 | — | 4.353165846636349e-05 (true) |
| `KS094` | true | 7.471537182021548e-05 | 2.6246854206903586e-09 | — | 4.569121513072712e-06 (true) |

失败动物按参数分解（`max_grad_rel_frob`）：`ZFM-02373` 的 V0=`1.7076413351258638e-04`（`A=6.371590320459316e-06`, `C=5.035830020797914e-06`, `Q=9.257779807217017e-06`, `V0=1.7076413351258638e-04`, `b=2.0152371140933852e-05`, `mu0=4.940594836929223e-05`）；`ZM_2241` 的 V0=`2.0907528046537453e-04`（`A=1.5236024949796686e-06`, `C=4.0879792202320295e-06`, `Q=1.8698375481242886e-05`, `b=6.660224866200625e-05`, `mu0=4.226495235319722e-05`）；`CSH_ZAD_029` 的 V0=`4.8244794321931515e-04` 与 b=`1.2975269844340778e-04` 均超过 `1e-4`（`A=4.6484925460362864e-07`, `C=9.934287806026854e-06`, `Q=1.8256569043778057e-05`, `mu0=4.372325812374282e-06`）。三鼠 V0 的解析/有限差分梯度最大绝对值分别 `0.030182566852353074` vs `0.030192586564226073`、`0.2026754234884322` vs `0.20267161744413895`、`0.21980453164819225` vs `0.21980122255627063`。诊断显示 `ZFM-02373` 在 eps=`1e-4` 时 V0 rel=`4.9683e-05`，eps=`1e-6` 时 `0.005637`，eps=`1e-7` 时 `0.005875`；收紧 `newton_tol` 到 `1e-11`/`1e-13` 仍约 `1.6866e-04`；属于极小 V0 梯度下的有限差分步长噪声，不是放宽阈值的理由。`raw_chain_init` 均 `ok=true`（tol=`1e-3`），与参数级 FD 门分开报告。

### 2.3 参考推断

- `sim_d1` 网格 HMM：`grid_points=[301,401,501]`，三网格 `logZ` 均 `-4789.844744058371`，`grid_diffs={301:0.0,401:0.0,501:0.0}`，`grid_max_diff=0.0`；每网格 `delta` 分别 `0.07395784110566708`、`0.055514489208992004`、`0.04443375283993172`；`sd_scale=0.9793142435555421`、`z_center_prior=-4.021443902897668`、`t0_mix_quadrature="gauss_hermite_64"`、`reference_points=501`、`state_sd_span=8.0`；`laplace_loglik_at_theta_ref=-4789.89616353166`，`logZ_ref=-4789.844744058371`，`laplace_error=0.05141947328866081`；`ok=true`。
- `sim_d2` bootstrap PF：`n_particles=20000`、`replicates=3`，三重复 `logZ` 为 `-4974.299808885062`、`-4973.839923954`、`-4974.395982296502`，均值 `-4974.178571711855`、标准差 `0.29719363921821895`；`min_ess_fraction=0.007678391584824522 < 0.05`，`laplace_loglik_at_theta_ref=-4974.170514265592`，`laplace_error=-0.008057446262682788`；`ok=false`。低 ESS 的 8 个时间步索引为 `[16,27,73,150,168,178,235,237]`，对应 ESS 分数 `[0.0468058,0.04810604,0.0143144,0.02387994,0.00828212,0.00767839,0.03670837,0.04904155]`；每重复 `ess_frac_below_min=0.03333333333333333`（8/240），`ess_mean_fraction≈0.3188–0.3190`；属于高观测信息量下的粒子退化，不是数据污染，也不放宽 `ess_min_fraction=0.05`。

### 2.4 仿真结果

#### 2.4.1 目标、终止、梯度、参考与门

| cell / 臂 | F_initial | F_final | iterations / nit | converged / success | min_step_delta | neg_steps | projected grad inf | F_ref - F_arm | 五门 `{G-MONO,G-RECOVERY,G-REFERENCE,G-STATIONARY,G-TERMINATE}` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sim_d1` I0 | -4806.236563064747 | -4796.866056718892 | 34 | false | -0.2200491375197089 | 31 | 14.334095289807326 | 6.969893187231719 | false, true, false, false, false |
| `sim_d1` I1 | -4806.236563064747 | -4792.97901714923 | 4 | false | 0.0 | 0 | 30.66013051352109 | 3.0828536175695263 | true, true, false, false, false |
| `sim_d1` I2 | -4806.236563064747 | -4789.89616353276 | nit 113, nfev 127 | true | 2.2737367544323206e-11 | null | 1.0139375107078858e-4 | 1.0995790944434702e-09 | true, true, true, false, true |
| `sim_d1` I3 | -4991.742917966277 | -4789.89616353166 | nit 140, nfev 174 | true | 9.094947017729282e-13 | null | 1.9861372384966103e-05 | 0.0 | true, true, true, true, true |
| `sim_d2` I0 | -5119.8060482250685 | -5000.785960785515 | 34 | false | -0.6236414832756054 | 26 | 21.379273296272057 | 26.615446519923353 | false, true, false, false, false |
| `sim_d2` I1 | -5119.8060482250685 | -5119.8060482250685 | 1 | false | 0.0 | 0 | 87.61439318743298 | 145.63553395947656 | true, true, false, false, false |
| `sim_d2` I2 | -5119.8060482250685 | -4974.1955120160555 | nit 200, nfev 211 | false | 6.79865315760253e-05 | null | 0.4567183157339174 | 0.02499775046362629 | true, true, false, false, false |
| `sim_d2` I3 | -5247.448768256676 | -4974.170514265592 | nit 500, nfev 527 | false | 1.9518665794748813e-08 | null | 0.0017374756078201853 | 0.0 | true, true, true, false, false |

- `sim_d1`：I2 终止信息 `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH`，`nit=113`、`nfev=njev=127`、`min_step_delta=2.2737367544323206e-11`、`proj=1.0139375107078858e-4 > 1e-4`，因此即使 `success=true` 且参考差 `1.0995790944434702e-9 <= 1e-3`，`G-STATIONARY=false`。I3 四起点均成功，选中 `jitter_b`（`F=-4789.89616353166`、`nit=140`、`proj=1.9861372384966103e-05`），参考差 `0.0`，五门全 true。I0 轨迹复现 `trace_ok=true`、`trace_param_max_abs_diff=0.0`。
- `sim_d1` I1 最后提议 `proposal_delta=-0.25630912295855524`，`alpha=0.0`、`accepted=false`，早停于 4 次迭代；其 `param_stationary_direct_grad_max=35.07973629108624`。
- `sim_d2` I2 在 `maxiter=200` 达到 `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`（`success=false`、`nfev=njev=211`、`proj=0.4567183157339174`）；从 I2 最终参数继续 500 次迭代仅到 `F=-4974.170512978864`，仍触及 `maxiter`、`proj≈0.003976`，最大梯度分量索引 31=`0.45672`、14=`0.41494`、35=`0.29357`，为平坦病态谷而非实现异常。I3 在 `maxiter_ref=500` 下 `success=false`，但 `F_ref=-4974.170514265592`、`proj=0.0017374756078201853`、参考差 `0.0`，因此 `G-REFERENCE=true`、`G-STATIONARY=false`、`G-TERMINATE=false`。
- `sim_d2` I1 最后提议 `proposal_delta=-4.1764282074937`，`alpha=0.0`、`accepted=false`，`iterations=1`、`F` 不变；`param_stationary_direct_grad_max=152.85984431205327`（I0 为 `154.648216877996`）。
- 仿真 I3 四起点：

| cell | 起点 | F_final | nit | success | projected grad inf |
|---|---|---:|---:|---:|---:|
| `sim_d1` | common_init | -4789.896163532759 | 114 | true | 1.014263768410273e-04 |
| `sim_d1` | jitter_a | -4789.896163531813 | 122 | true | 1.4551805673534358e-04 |
| `sim_d1` | jitter_b | -4789.89616353166 | 140 | true | 1.9861372384966103e-05 |
| `sim_d1` | truth | -4789.896163531793 | 137 | true | 8.68583254138855e-05 |
| `sim_d2` | common_init | -4974.17061798924 | 500 | false | 0.011610302089093416 |
| `sim_d2` | jitter_a | -4974.170514265592 | 500 | false | 0.0017374756078201853 |
| `sim_d2` | jitter_b | -4974.17053744982 | 500 | false | 0.0036221399811050907 |
| `sim_d2` | truth | -4974.170738315915 | 500 | false | 0.021145863447556756 |

#### 2.4.2 恢复指标（四阈值均通过；`G-RECOVERY` 仅仿真适用）

| cell / 臂 | mean_max_rel_err | var_mean_rel_err | proj_cov_rel_err | lag1_cov_rel_err | recovery ok |
|---|---:|---:|---:|---:|---:|
| `sim_d1` I0 | 0.24733509771297738 | 0.15743461846427464 | 0.09207199489399909 | 0.12217932006947048 | true |
| `sim_d1` I1 | 0.06555011992537148 | 0.08685457436400734 | 0.12108855984635317 | 0.15055114602742145 | true |
| `sim_d1` I2 | 0.03774394451069569 | 0.11964560427839474 | 0.25120579137947147 | 0.2664991167706493 | true |
| `sim_d1` I3 | 0.03774376011626741 | 0.11964557633508022 | 0.2512056138083401 | 0.2664990618539305 | true |
| `sim_d2` I0 | 0.08442806661076736 | 0.16685164097372257 | 0.23640930072896071 | 0.4283584103393935 | true |
| `sim_d2` I1 | 0.06851286260839204 | 0.34306852006974026 | 0.3727589863307308 | 0.3642442283924779 | true |
| `sim_d2` I2 | 0.06220782147405161 | 0.07783158306016622 | 0.12079759086691133 | 0.11985736861017882 | true |
| `sim_d2` I3 | 0.06052182824207597 | 0.07739309069412947 | 0.12290086956551026 | 0.12003580669708906 | true |

### 2.5 真实 6 鼠结果

真实面板 `reference_inference={applicable:false, ok:true, reason:"I3 exact marginal reference is simulation-only (d=1,2)"}`；真实参考仅比较 `I2` 与 EM 臂，`I0/I1` 的参考差为 `report_only=true`，`G-REFERENCE=null`，`G-RECOVERY=null`（无真值）。

| 动物 | F_init | I0 F_final | I0 iterations / converged / neg / min_delta | I1 F_final | I1 iterations | I2 F_final | I2 nit / success | I2 min_step_delta | I2 F_I2 - max_EM |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|
| `ZM_2240` | -8126.5889361943055 | -6965.916621731299 | 34 / false / 23 / -26.24681469348434 | -6814.0278803245665 | 5 | -6589.836990178313 | 200 / false | 0.021530070807784796 | 224.19089014625388 |
| `ZFM-02373` | -6227.486814363531 | -5946.143966525396 | 34 / false / 20 / -278.7169706160021 | -5821.045146086343 | 4 | -5453.262396663379 | 200 / false | 0.0010727028002293082 | 367.7827494229641 |
| `UCLA034` | -10674.949423697013 | -9513.721400159859 | 34 / false / 14 / -49.2032415202375 | -9282.506196602599 | 13 | -9078.30485519971 | 200 / false | 0.0021190973857301287 | 204.20134140288792 |
| `ZM_2241` | -9007.481532243646 | -6798.432856933413 | 34 / false / 21 / -10.942201859206762 | -6700.230790176886 | 8 | -6327.148186431244 | 200 / false | 0.0409964226446391 | 373.0826037456427 |
| `CSH_ZAD_029` | -9127.028645580922 | -6987.820851894435 | 34 / false / 32 / -38.78518873189569 | -6741.24222308108 | 5 | -6468.301804923017 | 200 / false | 0.0029517536640923936 | 272.94041815806304 |
| `KS094` | -6113.648309625442 | -5821.01768597141 | 34 / false / 14 / -140.88978514573864 | -5678.3009493682885 | 7 | -5320.159026249384 | 200 / false | 0.0004583919935612357 | 358.14192311890474 |

| 动物 | I0 projected grad inf | I1 projected grad inf | I2 projected grad inf | I2 optimizer nit / nfev / njev / message | FD init max grad rel_frob |
|---|---:|---:|---:|---|---:|
| `ZM_2240` | 1076.9535863261856 | 297.1727146601341 | 2.390527349388493 | 200 / 226 / 226 / `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` | 1.3442285568309992e-05 |
| `ZFM-02373` | 4762.921561127311 | 180.22988996157622 | 1.4020600692888412 | 200 / 214 / 214 / `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` | 1.7076413351258638e-04 |
| `UCLA034` | 3182.902780978331 | 276.19724377623027 | 1.453421596634072 | 200 / 207 / 207 / `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` | 1.2032535724488243e-05 |
| `ZM_2241` | 1259.4349017963314 | 1160.8691012406023 | 9.237082620696931 | 200 / 214 / 214 / `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` | 2.0907528046537453e-04 |
| `CSH_ZAD_029` | 2068.2151791932224 | 615.7985786184446 | 0.5647664774844667 | 200 / 211 / 211 / `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` | 4.8244794321931515e-04 |
| `KS094` | 849.8660421535806 | 242.35324816179715 | 0.08792888301129016 | 200 / 213 / 213 / `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT` | 7.471537182021548e-05 |

- 真实 6 鼠 `F_final` 中位数（score `real_medians`）：I0 `-6882.174739332356`、I1 `-6720.736506628983`、I2 `-6397.72499567713`。所有动物 I2 均 `G-REFERENCE=true`（`F_I2 - max_EM` 为 `224.19089014625388` 至 `373.0826037456427`，远大于 `-1e-6` 的下限要求）；I0/I1 的 `G-REFERENCE` 不参与判定。
- 真实 6 鼠 arm 门汇总：I0 全部 `G-MONO=false, G-STATIONARY=false, G-TERMINATE=false`（`iterations=34, converged=false, A_sigma≈0.995`）；I1 全部 `G-MONO=true, G-STATIONARY=false, G-TERMINATE=false`（`converged=false`、`negative_delta_steps=0`）；I2 全部 `G-MONO=true, G-REFERENCE=true, G-STATIONARY=false, G-TERMINATE=false`（`nit=200, success=false`）。
- 真实 cell `checks`：`ZM_2240`、`UCLA034`、`KS094` 为 `ok=true, fd_ok=true, reference_ok=true`；`ZFM-02373`、`ZM_2241`、`CSH_ZAD_029` 为 `ok=false, fd_ok=false`（其余 `protocol_ok=true, data_checks_ok=true, train_only=true, all_finite=true, reference_ok=true`）。仿真 `sim_d1` 全部检查 true；`sim_d2` 为 `ok=false, reference_ok=false, fd_ok=true`，原因是 PF ESS 门失败。

### 2.6 P0-I 结论

- `verdict=FAIL`：`I-PROTO=true`、`I-FINITE=true`、`data_checks_ok/train_only=true`，但 `I-GRAD-FD=false`（三只真实动物 V0 及 CSH_ZAD_029 的 b 超过 `1e-4`）与 `I-DATA=false`（aggregate 纳入 sim_d2 PF `reference_ok=false`）。所有 `I2` 均不满足全部门：`sim_d1` 为 `G-STATIONARY=false`（`1.01394e-4` 略超 `1e-4`）；`sim_d2` 为 maxiter、`G-STATIONARY/G-TERMINATE/G-REFERENCE=false`；真实 6 鼠为 maxiter、`G-STATIONARY/G-TERMINATE=false`。
- 优化误差与推断误差分开报告：`sim_d1` I3 达到五门全过并复现 `F_ref`，网格参考与 Laplace loglik 差 `0.05141947328866081`；`sim_d2` I3 虽达 `F_ref`（差 `0.0`）但未正常终止/未达投影梯度门，PF 参考因低 ESS 未通过；因此不能声称所有设置下优化误差或 Laplace 误差已解决。所有失败均保留原始数值，未放宽 `grad_fd_tol`、`projected_grad_tol`、`ess_min_fraction` 或终止门。

---

## 3. P0-J：平稳失配与时间非平稳性的恒等分解

### 3.1 分解、指标与门

对每个动物、每个探针、每个模型臂：

$$\mu^{gen}-\mu^{eval}=(\mu^{gen}-\mu^{fit})+(\mu^{fit}-\mu^{eval})$$

记 $A=\mu^{gen}-\mu^{fit}$（训练分布实现误差）、$B=\mu^{fit}-\mu^{eval}$（跨时间分布变化）、$D=\mu^{gen}-\mu^{eval}=A+B$。

- $\mu^{fit}$ 为训练窗 bins `0..439` 的样本均值；$\mu^{eval}$ 为评估窗 bins `440..719` 的样本均值；$\mu^{gen}$ 为 P0-H stationary behavior 的 GH 精确均值，并记录自由生成样本均值作一致性对照；不重新拟合任何模型。
- 分析臂：`H0`、`H1`、`H2`、`E3_frozen`、`H3`、`H4`；主判定臂为未校准的 `H0` 与 `E3_frozen`。校准臂用于验证 $A\approx 0$。
- 预注册阈值不变：`majority_animals_B_gt_A_min=5`、`ratio_B_over_A_median_min=2.0`、`relA_median_max=0.1`、`relB_median_min=0.1`；恒等门 `identity_tol=1e-12`。
- score：`schema="magi_hg.p0j.score.v1"`、`verdict="PASS"`、`all_finite=true`、`scored=false`、`promotion="none"`；`gates={J-PROTO:true, J-DATA:true, J-FINITE:true, J-IDENTITY:true, J-FIT-CONSISTENT:true}`；validation 39/39 checks true，`all_checks_pass=true`。六只 cell 均 `checks_ok=true, data_ok=true, fit_consistent_ok=true, all_finite=true`；`identity_max_abs` 最大为 `2.220446049250313e-16 ≤ 1e-12`。

### 3.2 各臂队列汇总（n=6）

| 臂 | `n_animals_B_gt_A` | mae_A 中位 | mae_B 中位 | mae_D 中位 | ratio_B_over_A 中位 | relA 中位 | relB 中位 | relD 中位 | sign_agree 中位 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 | 2 | 0.4071141345987688 | 0.29778138528138526 | 0.5227474803405552 | 0.747195521998527 | 0.2631794296237132 | 0.20074166041794894 | 0.3483037857307734 | 0.5416666666666667 |
| E3_frozen | 5 | 0.03397255697545607 | 0.29778138528138526 | 0.5564198309952255 | 14.124617707998606 | 0.024522614661971115 | 0.20074166041794894 | 0.32564636137850855 | 0.5833333333333334 |
| H1 | 6 | 2.2307965659903082e-14 | 0.29778138528138526 | 0.29778138528138254 | 297781385281.38525 | 1.6682598095694688e-14 | 0.20074166041794894 | 0.20074166041795655 | 0.375 |
| H2 | 6 | 1.7749919011452362e-12 | 0.29778138528138526 | 0.2977813852850483 | 210203681181.06308 | 1.2970901246030144e-12 | 0.20074166041794894 | 0.20074166042004515 | 0.4166666666666667 |
| H3 | 6 | 4.316281128809626e-15 | 0.29778138528138526 | 0.29778138528138276 | 297781385281.38525 | 3.017143079482503e-15 | 0.20074166041794894 | 0.2007416604179322 | 0.5 |
| H4 | 6 | 2.566143478266447e-12 | 0.29778138528138526 | 0.29778138528616493 | 120211365810.08492 | 1.6920847359913135e-12 | 0.20074166041794894 | 0.20074166042125374 | 0.5416666666666667 |

| 臂 | J-REALIZATION-SMALL | J-TEMPORAL-MAJORITY | J-TEMPORAL-LARGE | J-TEMPORAL-DOMINANT | identity_max_abs | stationary_vs_freegen_mean_max_abs |
|---|---:|---:|---:|---:|---:|---:|
| H0 | false | false | true | false | 1.1102230246251565e-16 | 0.799470873470332 |
| E3_frozen | true | true | true | true | 2.220446049250313e-16 | 0.21364441602750883 |
| H1 | true | true | true | true | 1.1102230246251565e-16 | 0.48181818181810776 |
| H2 | true | true | true | true | 2.7755575615628914e-17 | 0.6722199675324516 |
| H3 | true | true | true | true | 1.1102230246251565e-16 | 0.4426542207792181 |
| H4 | true | true | true | true | 1.1102230246251565e-16 | 0.12366071428571423 |

H1–H4 的 `mae_A` 接近 0（校准使 A≈0）导致其比值极大、四个 flags 全 true；这些校准臂只作对照，不替代主臂判定。`stationary_vs_freegen_mean_max_abs` 为 P0-H 平稳 GH 均值与自由生成样本均值的最大绝对差，用于检查两套 $\mu^{gen}$ 定义的一致性；主臂 H0 为 `0.799470873470332`，E3_frozen 为 `0.21364441602750883`。

### 3.3 主臂（H0、E3_frozen）逐动物指标

| 动物 | H0 mae_A | H0 mae_B | H0 ratio_B/A | H0 relA | E3_frozen mae_A | E3_frozen mae_B | E3_frozen ratio_B/A | E3_frozen relA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CSH_ZAD_029` | 0.3980557262212305 | 0.20181277056277067 | 0.5069962753170083 | 0.2304027882534638 | 1.341277232022818 | 0.20181277056277067 | 0.150463130026006 | 0.7763586697084497 |
| `KS094` | 0.3005372723803017 | 0.17978896103896103 | 0.5982251705920022 | 0.24989555876661307 | 0.013899894770683064 | 0.17978896103896103 | 12.934555549165923 | 0.011557707777827808 |
| `UCLA034` | 0.9182498098200401 | 0.7375811688311691 | 0.8032467428179716 | 0.2807387953589932 | 0.5877906158213894 | 0.7375811688311691 | 1.2548365846236924 | 0.17970668509188978 |
| `ZFM-02373` | 0.2817722150079309 | 0.30792748917748913 | 1.0928241777452117 | 0.271736492281621 | 0.015815420477616495 | 0.30792748917748913 | 19.470079193487 | 0.015252131529098645 |
| `ZM_2240` | 0.416172542976307 | 0.2876352813852814 | 0.6911443011790824 | 0.2546223669658054 | 0.011415230628812717 | 0.2876352813852814 | 25.19750066715892 | 0.006984057673248105 |
| `ZM_2241` | 0.5481092652374275 | 0.7983495670995673 | 1.4565518551373908 | 0.35531208354249444 | 0.05212969347329565 | 0.7983495670995673 | 15.314679866831288 | 0.03379309779484359 |

### 3.4 主判定与下一步优先级

- **H0**：`n_animals_B_gt_A=2 < 5`，`ratio_B_over_A_median=0.747195521998527 < 2.0`，`relA_median=0.2631794296237132 > 0.10`，`relB_median=0.20074166041794894 ≥ 0.10`。因此仅 `J-TEMPORAL-LARGE=true`，`J-REALIZATION-SMALL=false`、`J-TEMPORAL-MAJORITY=false`、`J-TEMPORAL-DOMINANT=false`。
- **E3_frozen**：`n_animals_B_gt_A=5 ≥ 5`，`ratio_B_over_A_median=14.124617707998606 ≥ 2.0`，`relA_median=0.024522614661971115 ≤ 0.10`，`relB_median=0.20074166041794894 ≥ 0.10`。四个 flags 全 true，`J-TEMPORAL-DOMINANT=true`。
- score 汇总：`classification.primary_arms=["H0","E3_frozen"]`，`primary_arms_both_temporal_dominant=false`，`next_phase_priority=[]`，`next_phase_note="Both primary arms do not satisfy J-TEMPORAL-DOMINANT; observed pre-registered flags -> H0: ['J-TEMPORAL-LARGE']; E3_frozen: ['J-REALIZATION-SMALL', 'J-TEMPORAL-MAJORITY', 'J-TEMPORAL-LARGE', 'J-TEMPORAL-DOMINANT']"`。
- P0-J 的 `verdict=PASS` **只表示** `J-PROTO/J-DATA/J-FINITE/J-IDENTITY/J-FIT-CONSISTENT` 五个正确性门通过，以及恒等分解/与 P0-H 拟合一致性无误；**不表示**两个主臂都满足 `J-TEMPORAL-DOMINANT`。按预注册规则，本轮主臂结论是 `primary_arms_both_temporal_dominant=false`，不得声称 H0 与 E3_frozen 均以时间非平稳主导，也不得据此写入 `independent drift / external input / switching state` 优先项；`next_phase_priority=[]`。

---

## 4. 综合结论与边界

1. **P0-H**：`verdict=FAIL`。H2 在可行探针与校准门通过，但 H4 因 NB 内在方差下界数学不可行（全队列 5/72 探针可行、中位 feasible_fraction=0.08333333333333333），`H-CAL=false`；绝对方差门 `H-VAR-ABS=false`（E1/H2 `cond_var_nmae=0.300231746075489 > 0.25`；E3/H3/H4 均不满足）。旧 `S-VAR` 相对误差 `3617.0465992994486`/`2187.9814672311177` 仅作历史对照，本轮以绝对指标报告。
2. **P0-I**：`verdict=FAIL`。`I-PROTO=true`、`I-FINITE=true`，但 `I-GRAD-FD=false`（ZFM-02373、ZM_2241、CSH_ZAD_029；后者同时 V0 与 b 超阈值）与 `I-DATA=false`（aggregate 将 sim_d2 PF `reference_ok=false` 纳入），且所有 cell 的 I2 均未通过全部五门（至少在 `G-STATIONARY`、`G-TERMINATE` 或 `G-REFERENCE` 上失败）。`sim_d1` I3 五门全 true、`sim_d1` I2 仅 `G-STATIONARY=false`（`1.0139375107078858e-4 > 1e-4`）；`sim_d2` I2/I3 均触及 maxiter；真实 6 鼠 I2 均 nit=200、success=false。未放宽任何阈值，不把 maxiter 或 `line_search_exhausted` 记作收敛。
3. **P0-J**：`verdict=PASS` 仅代表分解与一致性正确性门通过；主臂 `H0` 的 `J-TEMPORAL-DOMINANT=false`，`E3_frozen` 为 true，故 `primary_arms_both_temporal_dominant=false`、`next_phase_priority=[]`。分解显示 H0 的 `mae_A` 中位 `0.4071141345987688` 大于 `mae_B` 中位 `0.29778138528138526`（ratio `0.747195521998527`），不能把 H0 的失配单纯归因于真实时间非平稳性；E3_frozen 的 `ratio=14.124617707998606`、`relA=0.024522614661971115` 满足预注册规则，但主臂结论仍按“两者不全满足”报告。
4. **边界**：所有结果均为同一批 6 只真实动物的不同端点/维度分析，不是独立队列复现；潜态维数保持 `k=4`，未扩大；未新增旧 P0-A 随机种子；真实 6 鼠 P1 联合漂移拟合继续 HOLD（`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`）。本轮所有新 JSON 均 `scored=false`、`promotion="none"`；后续如需改进优化器、校准或非平稳模型，必须新建设计与协议，保留本轮冻结产物与结果不改写。
