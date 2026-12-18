# MAGI-HG P2 Multidimensional Drift 结果稿

> 性质：冻结设计的执行结果；`scored=false`，`promotion="none"`。本任务检验 250 ms 计数上**共享 2 维潜态（d=2）截距漂移**的 2-cell 可辨识性与真实 7 动物 panel 中 OU 均值回复 vs 随机游走（RW）的相对证据。7 只动物与 P2 Co-Smoothing 使用**同一组 7 只公开 IBL Brain-Wide Map 动物**；本稿只是同一 panel 上的不同端点/不同模型维度检验，**不是独立队列复现**，也不是新实验室队列或外部验证。所有数字来自最终冻结协议 `17b17f6e...fcd31d` 的最终输出 JSON；未在接触真实数据后修改任何阈值或分支规则，未修改任何既有冻结文件。

## 1. 冻结指纹与执行状态

| 文件 | bytes | SHA-256 |
|---|---:|---|
| `docs/MAGI_HG_P2_MULTIDIMENSIONAL_DRIFT_DESIGN.zh-CN.md` | 16325 | `438ae2dd6da7a2c054c9fe1f749b0d9d7237e241f92e55d3236fdf1d584023d0` |
| `scripts/magi_hg_p2_multidimensional_drift_freeze_protocol.py` | 19299 | `f1934b935e9aaabc0ccc3cecffd86a04cdc5387639e4f295113cdc1ad42e82e0` |
| `results/magi_hg/p2_multidimensional_drift_protocol.json` | 42444 | `17b17f6e1611f09bd72b26de3d6150dc2f1955640c89da047304a7a762fcd31d` |
| `experiments/magi_hg_round/p2_multidimensional_drift.py` | 81505 | `9ba44f99c605d746952e3da32413660080e6f9fbc7f7960f35db38db02adffa3` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_080_s101.json` | 6593 | `05c57bd305cec3a83825e736acba89e110fde2b15eac508d40f8f39bdccb507c` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_080_s202.json` | 6602 | `a12841166321d300fbc7f225662fc284d2f6fc93819723b54aeb09220f736b02` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_080_s303.json` | 6585 | `96b2d832dd46376a693e4dc2fa18eee2892f9bcc18ac866b96eeb7f8dc52deec` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_090_s101.json` | 6588 | `42e7a7b4418f4a454db8347b8911ce3980a7b9f39e60e7b365c483ebfa839404` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_090_s202.json` | 6573 | `4cb5a0815f8105cf6d8b1bf31eb2aead9a9076010665c12c5871b04193e03e8f` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_090_s303.json` | 6583 | `fa6729a769cf0f85b5d3b2e0df0eb68677cb5bd64db9921e5b4e42f5e080a031` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_095_s101.json` | 6593 | `1c7ef0efc2a308f3b6c151e989878d92a29e339be7221ab14d634c68cb2b85a6` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_095_s202.json` | 6596 | `7efb28fc02fe69b5ed9acff16cb00e2c51818cb71fdf0fc34bfc3b71f1316fb1` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_095_s303.json` | 6590 | `bcc2b8227f8b03484c98a8c2795ab5511f72b601d7177715d21269bb19520e54` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_098_s101.json` | 6617 | `ef4175f78a16a01516e5640d41f2dfa1f4e42cd7cc3674d59bc5b4cd43cd01bb` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_098_s202.json` | 6600 | `ad4c45badb751fb3f76413e783d68dc67de96cf7ad1509fafa524b00adf3c90a` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_098_s303.json` | 6601 | `dba55c6a4661c27a587e6bef464aea2df37fdddcdb6cced80280f5544d8d29d5` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_0995_s101.json` | 6644 | `5d42625bf020b453795c62fe086e6ab51f99377aedaa9a7562743296a6a19529` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_0995_s202.json` | 6636 | `77a08acfb862cfaf8b65ae6484aaf741b80ff53a6c82a2f00b7264c349d06f1d` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_OU2_0995_s303.json` | 6650 | `353074ab0dfb597ef1cb9daa61c854be3dd79c50e3ec590527417382efd3be65` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_RW2_s101.json` | 6609 | `9b2bd24bb11ec80c99ac1b39399cd1bf54a17ff984a4bcbea87ed794d17d6fb0` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_RW2_s202.json` | 6597 | `246e42ee64d8e6d6ab4a60ad490f42d2ac5b6740ca81c3c221794fddbacb7f28` |
| `results/magi_hg/p2_multidimensional_drift_sim_cells/sim_S_RW2_s303.json` | 6624 | `22e0eab75ab248323365d3a1547cb402b1b87af694fb0366797c457d8950d5db` |
| `results/magi_hg/p2_multidimensional_drift_sim_score.json` | 27167 | `7c672bc49677fd56bf4538fd228d703610310b726ced7562f52d97d668669178` |
| `results/magi_hg/p2_multidimensional_drift_cells/CSH_ZAD_025_multidimensional_drift_cell.json` | 13102 | `bac7201dcc293c339b5a2d0048c132df48f52b09d56e1210cdf1d47e399c6958` |
| `results/magi_hg/p2_multidimensional_drift_cells/DY_009_multidimensional_drift_cell.json` | 13090 | `f955735b88a93b99d4596a80dc16464792489d46f538d57bd51f3031af5a931a` |
| `results/magi_hg/p2_multidimensional_drift_cells/DY_016_multidimensional_drift_cell.json` | 14153 | `ba768a4b3bdd002eb36eedce4a9bb41e8c2ae990fbe03fc6371c898b41ca3c6f` |
| `results/magi_hg/p2_multidimensional_drift_cells/KS043_multidimensional_drift_cell.json` | 10232 | `a009fd39eef32c3d18a73db4847fc7b8425750911983294017d22a2217f0d4ba` |
| `results/magi_hg/p2_multidimensional_drift_cells/PL033_multidimensional_drift_cell.json` | 10565 | `9e1bd17767bee91ca5c04509bc342deac208d3a6189c8526c4811d305dc44a40` |
| `results/magi_hg/p2_multidimensional_drift_cells/PL050_multidimensional_drift_cell.json` | 15491 | `9b7087f55c818611776ef55c1a44a4f973373f366027940e68e4cb6805fa10c0` |
| `results/magi_hg/p2_multidimensional_drift_cells/UCLA048_multidimensional_drift_cell.json` | 10933 | `5c1767642e617673fbd2e60a565ea82cf68f9740ad0481e31b28ec7fde7e4259` |
| `results/magi_hg/p2_multidimensional_drift_score.json` | 15763 | `dc11cc60af1061c023a510b9c02306387e617dd4bfac04be0d3c5b515d03e316` |
| `results/magi_hg/p2_multidimensional_drift_validation.json` | 9025 | `49d2a983a8ae0184799095e75053faaa0cf4e6702679e34b879427ad0db5b114` |

最终协议中的 `design_doc_sha256` 等于设计稿 SHA `438ae2dd...584023d0`；runner 中钉入的协议 SHA 为 `17b17f6e1611f09bd72b26de3d6150dc2f1955640c89da047304a7a762fcd31d`，`check` 通过（`G-PROTO.pass=true`，协议 26 项检查全部 `true`，包括 `simulation_generator_ok`、`fitter_ok`、`disclosure_ok`、`animals_data_ok`、`sim_gates_ok`、`gate_constants_ok`、`seed_derivation_ok`、`scope_flags_ok`、`geometry_ok`、`endpoints_ok`）。`reference_artifacts` 共 37 项全部匹配（`pass=true`、`n_checked=37`、`mismatches=[]`）。执行顺序：先并行跑全部 18 个仿真 cell，再 `sim-aggregate` 检查 `sim_gate_pass=true`，然后并行跑 7 个真实 `animal-cell`，最后 `aggregate` 与 `validate`。本稿本身不计入上述 32 个结果/代码指纹文件；本任务只新增文件，未修改任何既有冻结协议、cell、模块或归档，未生成或提交 `.npz`、`*.tmp` 或 `__pycache__`。

## 2. 门禁与校验总览

| 门禁 | 结果 | 证据 |
|---|---|---|
| G-PROTO | 通过 | `protocol_sha256` 与钉入常量一致；设计稿 SHA 匹配；`reference_artifacts` 37/37 匹配；`scored=false`、`promotion="none"` |
| G-DATA | 通过 | 18 个仿真 cell 与 7 个真实 cell 齐全；仿真数据 SHA 重生成逐位一致；真实 counts/fitmeta/PLDS 源 SHA、强单元、$C_2$ 与协议逐项一致；`c2_orthonormal_max_abs_err <= 6.66e-16`；`c2_recompute_max_abs_diff=0.0`（全部动物） |
| G-SIM | 通过 | `sim_gate_pass=true`；6 项仿真预注册门全部 `true`（`G-SIM-FIN`、`G-SIM-OU-LL`、`G-SIM-RW-LL`、`G-SIM-OU-A`、`G-SIM-RW-A`、`G-SIM-OPT`）；18/18 仿真 cell 有限且最终 E 步收敛 |
| G-FIN | 通过 | 36 次仿真拟合与 14 次真实臂拟合全部有限、最终独立 E 步 `newton_converged=true`；真实预测 PMF `pmf_rowsum_max_err <= 1.332e-15`（容差 `1e-9`）；所有输出 JSON 带 `scored=false`、`promotion="none"` |
| G-BRANCH | 通过 | 7/7 动物 `direction` 与 `delta_ll` 规则一致；panel 分支属于三个冻结标签之一（实测 B1）；`branch_ok=true` |
| G-AGG / G-VALID | 通过 | `all_gates_pass=true`；`all_pass=true`；`sim_gate_pass=true`；`aggregate_recompute_max_abs_diff=0.0`；`score_recompute_max_abs_diff=0.0`；`delta_max_diff=0.0`；`aggregate_recompute_mismatches=[]`；`score_recompute_mismatches=[]`；`gates_match=true`；`flags_ok=true`；`reference_artifacts_mismatches=0`；`cell_gates` 7/7 全通过 |

真实 `animal-cell` 均使用 OU2 主初值 `a0=0.95` 一次成功，`fallback_attempted=false`（全部 7 只、全部 14 臂）；RW2 单初值一次成功。仿真 36 次拟合同样无 fallback 触发。所有 OU2/RW2 最终 E 步校验为独立无 warm-start（`max_newton=80, tol=1e-10`）。

## 3. 2-cell 可辨识性仿真（G-SIM）

### 3.1 逐 cell 结果

18 个仿真数据集 = 6 组真值 × 3 种子；主门 = `S_OU2_090`、`S_OU2_095`、`S_RW2` 各 3 种子（9 cells），边界真值 = `S_OU2_080`、`S_OU2_098`、`S_OU2_0995` 各 3 种子（9 cells，仅披露、不入主门）。`delta_ll = ll_ou - ll_rw`；`delta_nll = nll_rw - nll_ou`（仅描述，不入 G-SIM）。全部 18 cell 的两臂拟合 `success=true`、`finite_ok=true`、最终 `newton_converged=true`；`pmf_rowsum_max_err` 范围 `4.441e-16–8.882e-16`。

| 真值 | 角色 | $a_{\text{true}}$ | seed | `delta_ll` | `a_hat_ou` | `|a_hat-a_true|` | `delta_nll`（描述） | 两臂 success / 收敛 | PMF rowsum 最大误差 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `S_OU2_080` | 边界 | 0.80 | 101 | 36.749540 | 0.665880 | **0.134120** | 0.036683 | true / true | 4.441e-16 |
| `S_OU2_080` | 边界 | 0.80 | 202 | 20.425719 | 0.861599 | 0.061599 | 0.040683 | true / true | 6.661e-16 |
| `S_OU2_080` | 边界 | 0.80 | 303 | 24.454651 | 0.866137 | 0.066137 | 0.019745 | true / true | 4.441e-16 |
| `S_OU2_090` | **主门** | 0.90 | 101 | 10.456987 | 0.923615 | 0.023615 | 0.028170 | true / true | 6.661e-16 |
| `S_OU2_090` | **主门** | 0.90 | 202 | 10.025535 | 0.928645 | 0.028645 | 0.022084 | true / true | 6.661e-16 |
| `S_OU2_090` | **主门** | 0.90 | 303 | 11.343491 | 0.902661 | 0.002661 | 0.021019 | true / true | 6.661e-16 |
| `S_OU2_095` | **主门** | 0.95 | 101 | 6.912625 | 0.948544 | 0.001456 | 0.003964 | true / true | 4.441e-16 |
| `S_OU2_095` | **主门** | 0.95 | 202 | 3.269999 | 0.964643 | 0.014643 | 0.007887 | true / true | 6.661e-16 |
| `S_OU2_095` | **主门** | 0.95 | 303 | 8.741752 | 0.943181 | 0.006819 | 0.000583 | true / true | 6.661e-16 |
| `S_OU2_098` | 边界 | 0.98 | 101 | 2.290325 | 0.974588 | 0.005412 | 0.002545 | true / true | 4.441e-16 |
| `S_OU2_098` | 边界 | 0.98 | 202 | **-0.863404** | 0.985264 | 0.005264 | 0.005257 | true / true | 6.661e-16 |
| `S_OU2_098` | 边界 | 0.98 | 303 | 3.180396 | 0.970499 | 0.009501 | -0.003853 | true / true | 6.661e-16 |
| `S_OU2_0995` | 边界 | 0.995 | 101 | 1.452772 | 0.975381 | 0.019619 | -0.006584 | true / true | 6.661e-16 |
| `S_OU2_0995` | 边界 | 0.995 | 202 | **-2.365304** | 0.994254 | 0.000746 | -0.001158 | true / true | 6.661e-16 |
| `S_OU2_0995` | 边界 | 0.995 | 303 | **-1.201648** | 0.989925 | 0.005075 | -0.006646 | true / true | 6.661e-16 |
| `S_RW2` | **主门** | 1.00 | 101 | -2.732642 | 0.994814 | 0.005186 | -0.012650 | true / true | 8.882e-16 |
| `S_RW2` | **主门** | 1.00 | 202 | -2.136358 | 0.995970 | 0.004030 | 0.003211 | true / true | 8.882e-16 |
| `S_RW2` | **主门** | 1.00 | 303 | -0.509002 | 0.988920 | 0.011080 | 0.000873 | true / true | 6.661e-16 |

### 3.2 仿真门逐项判定

| 门 | 要求（冻结） | 实测 | 结果 |
|---|---|---|---:|
| G-SIM-FIN | 18 cells × 2 臂最终 LL/参数有限；最终 E 步 `newton_converged=true`；`mean_nll` 有限且 PMF rowsum 误差 ≤ `1e-9` | 36/36 fits finite / converged；PMF 最大误差 `8.882e-16`；`data_ok=true` | true |
| G-SIM-OU-LL | 6/6 主门 OU cells 满足 `delta_ll > +1.0` | 6/6，最小 `3.269999`（`S_OU2_095_s202`） | true |
| G-SIM-RW-LL | 3/3 主门 RW cells 满足 `delta_ll < 0.0` | 3/3，范围 `-2.732642` 至 `-0.509002` | true |
| G-SIM-OU-A | 6/6 主门 OU cells 满足 `|a_hat_ou - a_true| <= 0.10` | 6/6，最大误差 `0.028645` | true |
| G-SIM-RW-A | 3/3 主门 RW cells 满足 `a_hat_ou >= 0.98` | 3/3，最小 `0.988920` | true |
| G-SIM-OPT | 9/9 主门数据集 OU/RW 两臂 `success=true` | 9/9（18/18 次拟合） | true |

`S_OU2_080_s101` 的 `|a_hat-a_true|=0.134120 > 0.10` 如实披露：该真值属于边界/敏感性组，非主门。`S_OU2_098_s202`、`S_OU2_0995_s202`、`S_OU2_0995_s303` 的 `delta_ll` 为负（OU 相对 RW 的 LL 略差）也如实披露；这些均位于近单位根的边界/敏感性组，说明当 $a$ 接近 1 时 OU 与 RW 数据上不可分，属预期边界行为，不进入主门、不影响 `sim_gate_pass=true`。所有边界 cell 全部归档，未删除、未重跑、未调阈值。

## 4. 真实 7 动物强单元子集结果

### 4.1 强单元子集与 $C_2$

强单元规则逐字复用 M8 冻结定义：$w_u=\|C_{4,u}\|_2^2\cdot\bar\mu_u \ge 1.0$；真实 $C_2$ 由冻结 k=4 PLDS 载荷子矩阵 $C_{4,S}$ 的 SVD 前 2 个左奇异向量逐列符号规范化得到（$C_2^\top C_2=I_2$），不估计 $C$。所有动物源 SHA、强单元列表、$C_2$ 及 $C_{4,S}$ 前 4 奇异值在协议与 runner/validate 中逐项重算匹配（`c2_recompute_max_abs_diff=0.0`）。panel 顺序固定为 `CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048`。

| 动物 | 全部单元 | 强单元数 $n$ | 强单元索引 | $C_2$ SHA-256 前 16 位 | $\|C_2^\top C_2-I\|_\max$ |
|---|---:|---:|---|---|---:|
| CSH_ZAD_025 | 56 | 12 | `[2, 3, 5, 16, 17, 33, 34, 40, 45, 48, 50, 52]` | `8c67c5f42d5ba205` | 3.33e-16 |
| DY_009 | 70 | 12 | `[2, 7, 10, 15, 19, 22, 30, 35, 38, 45, 48, 49]` | `5d9f3de3d0ed8269` | 4.44e-16 |
| DY_016 | 113 | 15 | `[19, 22, 26, 27, 29, 31, 34, 52, 54, 59, 63, 86, 94, 95, 107]` | `46880bf5035e6935` | 2.22e-16 |
| KS043 | 43 | 4 | `[0, 1, 8, 29]` | `3857deea75128583` | 5.55e-16 |
| PL033 | 31 | 5 | `[6, 10, 13, 27, 28]` | `7d503b443b63faca` | 4.71e-16 |
| PL050 | 34 | 19 | `[1, 4, 6, 8, 9, 11, 15, 17, 19, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33]` | `778353a14c8d5ce5` | 6.66e-16 |
| UCLA048 | 43 | 6 | `[2, 6, 16, 18, 25, 30]` | `1ee416e73829552d` | 5.55e-16 |

### 4.2 逐动物 OU2 vs RW2 拟合与预测结果

`delta_ll = ll_ou - ll_rw`；`delta_nll = nll_rw - nll_ou`（正=OU 预测 NLL 更低，仅描述性，不入分支门槛）；`a_hat_rw ≡ 1.0`（RW2 固定 $a=1$）。OU 与 RW 的完整 $Q$ 矩阵、$b$、收敛与耗时字段见逐动物 cell JSON。

| 动物 | $n$ | `ll_ou` | `ll_rw` | `delta_ll` | 方向 | `a_hat_ou` | `nll_ou` | `nll_rw` | `delta_nll`（描述） | $Q$ 特征值降序（OU） | $Q$ 特征值降序（RW） |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| CSH_ZAD_025 | 12 | -6896.521074 | -6912.166722 | 15.645648 | `ou_favored` | 0.995619 | 1.554550 | 1.552980 | **-0.001569** | `[6.988036, 0.291659]` | `[7.327645, 0.489259]` |
| DY_009 | 12 | -8728.816933 | -8744.870102 | 16.053169 | `ou_favored` | 0.878906 | 1.690018 | 1.723896 | 0.033878 | `[6.586237, 1.711430]` | `[7.089066, 0.831874]` |
| DY_016 | 15 | -13962.665123 | -14064.288001 | 101.622877 | `ou_favored` | 0.538523 | 1.949995 | 2.001739 | 0.051743 | `[8.951554, 6.371406]` | `[10.562571, 6.567688]` |
| KS043 | 4 | -3323.150453 | -3348.671039 | 25.520585 | `ou_favored` | 0.855150 | 1.747233 | 1.763622 | 0.016390 | `[3.139487, 0.238015]` | `[2.842221, 0.192330]` |
| PL033 | 5 | -5548.955753 | -5640.882420 | 91.926667 | `ou_favored` | 0.605661 | 2.313838 | 2.350082 | 0.036244 | `[1.764152, 0.785157]` | `[1.927642, 0.796669]` |
| PL050 | 19 | -14808.506752 | -14823.394982 | 14.888230 | `ou_favored` | 0.926309 | 1.876232 | 1.894596 | 0.018364 | `[8.798858, 0.620587]` | `[8.779927, 0.493174]` |
| UCLA048 | 6 | -4087.602546 | -4155.234289 | 67.631743 | `ou_favored` | 0.607321 | 1.693164 | 1.767373 | 0.074209 | `[4.225604, 2.043236]` | `[4.926657, 1.020772]` |

`delta_ll` 升序：PL050 `14.888230` < CSH_ZAD_025 `15.645648` < DY_009 `16.053169` < KS043 `25.520585` < UCLA048 `67.631743` < PL033 `91.926667` < DY_016 `101.622877`。全部 7 只满足 `ou_favored`（`delta_ll > +1.0`）；`n_ou_favored=7`、`n_rw_favored=0`、`n_indistinguishable=0`。`a_hat_ou` 范围 `0.538523–0.995619`；7/7 真实动物 `pmf_rowsum_max_err <= 1.332e-15`，全部 `success=true`、`newton_converged=true`、`fallback_attempted=false`。

**预测 NLL 描述性披露**：`delta_nll` 在 6/7 动物为正（OU 一步预测 NLL 更低，范围 `0.016390–0.074209`），但 CSH_ZAD_025 为极小负值 `-0.001569`（OU 预测 NLL 相对 RW 高约 0.0016/obs，尽管其 Laplace 边际 LL 高 `15.645648`）。这与设计稿预声明一致：预测 NLL 分离弱且符号不稳定，仅作次级描述，不进入 G-SIM 或真实分支判据，不改变 B1 分支。

### 4.3 分支判读

| 分支标签 | 冻结条件 | 实测 | 结果 |
|---|---|---|---:|
| **B1** `ou_mean_reversion_supported_panel` | `n_ou_favored >= 4` 且 `median(delta_ll) > +1.0` 且 `n_rw_favored <= 1` | `n_ou_favored=7`、`n_rw_favored=0`、`n_indistinguishable=0`、`median(delta_ll)=25.520585`（`b1_condition=true`） | **成立** |
| B2 `rw_drift_supported_panel` | `n_rw_favored >= 4` 且 `median(delta_ll) < -1.0` 且 `n_ou_favored <= 1` | `b2_condition=false` | 不成立 |
| B3 `drift_dynamics_not_resolved` | 其余 | — | 不成立 |

分支结果 `ou_mean_reversion_supported_panel`：在同一批 7 只动物、各自强单元子集、固定 $C_2$ 的 d=2 共享潜态截距漂移模型中，OU2 相对 RW2 在全部 7 只动物上具有冻结判据下的 LL 优势（7/7 `ou_favored`），panel 中位 `delta_ll=25.520585`。该结论只描述**同一 7 动物 panel 内两模型相对拟合证据**，不等于跨队列复现或生物学机制证明；`Q` 特征值与预测 NLL 仅作描述性结果，不参与分支。

## 5. 披露、限制与非目标

- **同一批 panel，不是独立队列复现**：7 只动物 `{CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048}` 与 P2 Co-Smoothing 使用同一组公开 IBL Brain-Wide Map 动物；P2 Multidimensional Drift 只是不同端点/模型维度，不是独立队列复现，也不是新实验室队列。
- **与 P1 的关系**：P2 panel 与 P1 Joint 6 鼠队列 `("ZM_2240","ZFM-02373","UCLA034","ZM_2241","CSH_ZAD_029","KS094")` 无交集，但同属公开 IBL Brain-Wide Map release，不是新实验室或新采集队列；既有 P1 External Mouse Replication 使用同一批 6 只动物，因此 P2 不构成独立队列复现，也不复用其 T4 结果或任何外部复现评分作为证据。
- **M3 scope 原文**（设计稿/协议/runner 逐字一致）：`Independent-animal repeat of the secondary short-time contrast in the same IBL Brain-Wide Map release. No new laboratory or external-cohort claim; no online release-clock, cross-animal fit, behavioral predictor, generation, H0 or Blind-6 access, or changes to existing artifacts or strategies.` 本任务不构成新增实验室或外部队列声明，不访问在线发布时钟、行为预测器、生成路径、H0 或 Blind-6。
- **M4 source audit 边界原文**：`M4 source audit is a read-only metadata/AP-corroboration audit of six different subjects (ranks 31-36); it is not P2 data, not an alignment validation, and does not enter P2 analysis.` `results/magi_hg/m4_ibl_source_audit_v1_protocol.json` 仅作只读元数据/AP 配对审计披露，不进入 P2 数据、拟合或对齐验证。
- **不做外部验证**：不声称跨物种、跨实验室、独立复制或在线发布时钟可迁移性；不覆盖或重解释任何既有归档。
- **k=1 RW-PLDS 不复用**：M8 的 k=1 RW-PLDS 真实结果已判 `not_usable`；本轮为独立的 d=2 结构化模型（固定来自冻结 k=4 载荷主 2 维子空间的 $C_2$），不重复、不扩展、不修补该归档结论。
- **门限未事后调整**：全部阈值、初值、分支规则接触真实数据前已冻结并逐字写入协议；仅在仿真数据上做过设计原型调试（不作为证据、不入 gate）；全部 18 个仿真 cell 先于真实动物运行并过门，之后未修改任何阈值或重跑策略。无事后修订披露项。
- **边界与失败如实记录**：全部主门与真实门通过，无失败 cell；仿真边界真值 `S_OU2_080` 的 seed 101 `|a_hat-a_true|=0.134120` 超过 0.10，以及 `S_OU2_098_s202`、`S_OU2_0995_s202`、`S_OU2_0995_s303` 的 `delta_ll` 为负，均属边界/敏感性披露（非主门）；真实 CSH_ZAD_025 的 `delta_nll=-0.001569` 为描述性负值，已披露。未剔除或篡改任何 cell。
- **性质声明**：本稿所有输出均为 `scored=false`、`promotion="none"` 的离线研究结果，不是外部验证、临床/生物学结论或可推广声明。

## 6. 输出与复现命令

所有命令在仓库根运行，显式环境：`PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`。

| 步骤 | 命令 |
|---|---|
| 协议/引用校验 | `.venv/bin/python -m experiments.magi_hg_round.p2_multidimensional_drift check` |
| 仿真 cell（18 个，真值 × seed 101/202/303） | `.venv/bin/python -m experiments.magi_hg_round.p2_multidimensional_drift sim-cell <S_OU2_080|S_OU2_090|S_OU2_095|S_OU2_098|S_OU2_0995|S_RW2> <seed>` |
| 仿真聚合/门 | `.venv/bin/python -m experiments.magi_hg_round.p2_multidimensional_drift sim-aggregate` |
| 真实动物 cell（7 只） | `.venv/bin/python -m experiments.magi_hg_round.p2_multidimensional_drift animal-cell <animal>` |
| 真实聚合 | `.venv/bin/python -m experiments.magi_hg_round.p2_multidimensional_drift aggregate` |
| 独立重算验证 | `.venv/bin/python -m experiments.magi_hg_round.p2_multidimensional_drift validate` |
