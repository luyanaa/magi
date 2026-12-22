# MAGI-HG ETGI v2 独立 6 鼠外部复现 (`etgi_v2_ext1`) 设计文档

> 状态：`scored=false`，`promotion=none`，`nonlogconcave_nb_deployment_authorized=false`，`zero_hyperparameter_retuning=true`，`hnu1_deferred=true`  
> 基线提交：`673e341`（`exp/magi-v2-sync-objective`，已归档 Phase 4 `etgi_v2_real4_*`）  
> **独立性与范围边界（严格沿用 M3 / P1 External 披露）**：6 只 IBL Brain-Wide Map 小鼠（`ZM_2240, ZFM-02373, UCLA034, ZM_2241, CSH_ZAD_029, KS094`，横跨 `mainenlab, churchlandlab_ucla, zadorlab, cortexlab`）与既有 7 鼠开发队列及 M3 排除动物**零交集**，但来自**同一公开 IBL Brain-Wide Map release**；本实验仅声称同一公开 release 内的跨独立动物零调参复现，不声称新实验室或新采集外部队列，也不声称源侧物理隔离分区。`HNU1-R` 按用户指令暂缓；`Z-P0-C1..C5/D1/E2` 已完整归档，不重复执行。

## 1. 目标与零调参原则

在不调整任何超参数、正则系数、优化器选项或粒子采样配置的前提下，直接冻结复用 Phase 4 引擎（`etgi_v2_real4_engine.py`）与 2 分量防御混合 SMC 评估器（`etgi_v2_real4_eval.py`），在 6 只未见小鼠上正式检验 7 鼠开发集得出的四项核心科学发现能否复现：

- **`E1`（`G5` 正则生成协方差挽救）**：`Ext_A_Reg` vs `Ext_A_Unreg` 在 `d=2, 8` 处是否以 `>= 5/6` 小鼠降低 `stat_cov`（并同步报告 `roll_cov`、`n_r_at_hi` 与 CRN `|Δnll1| <= 0.005` 保持比例）。
- **`E2`（预测 vs 生成双 Scaling 曲线分离）**：在 `Ext_A_Unreg`、`Ext_A_Reg`、`Ext_B_M16_Reg` 及远距压力测试 `Ext_A_Reg_Gap240` 上，检验逐鼠 `d*_nll1 ≠ d*_stat_cov` 与 `d*_nll1 ≠ d*_roll_cov`（并报 `d*_nll8 ≠ d*_roll_cov`）。
- **`E3`（跨神经元维数 Scaling）**：比较 `M=16` vs `M=8` 下最优预测维数与有效秩 `PR` 是否抬升，同时生成最优维数维持低位。
- **`E4`（`+240 s` 远距外推压力测试）**：零重拟合地将 `Ext_A_Reg` 获胜参数迁移至 M3 Phase 2（距拟合窗末端 **`+240.0 s`**，相比主评估 Phase 1 的 **`+60.0 s`**），检验 `nll1/nll8`、`stat_cov`、`roll_cov`、`cum8_unc_cov`、`cum8_mean_bias_frac` 与双曲线分离的稳健性。

## 2. 十一层不可变 SHA-256 链与外部数据封存

在既有 10 层历史链（`v1, P0, D1, D1R1, D1R2, D1R3, real1, real2, real3` + `m8` 36 文件）之上追加锁定：
- Phase 4 四个归档 JSON（提交 `673e341`）：
  - `etgi_v2_real4_protocol.json`: `e359193a3d3963fdc2e62ac86e690294d27311ea74d89848c9ceddcf36b860d4`
  - `etgi_v2_real4_results.json`: `7f0da0cfe8a7252cc819df3427efc6b9c0679c8b259a9e695c7c7b49f5c62c20`
  - `etgi_v2_real4_validation.json`: `f4012ef85b3f082feb8e0a66f2f90d3ed988521c09031c85c6d15888cf886f96`
  - `etgi_v2_real4_score.json`: `ec679283700dbf0a4192bb2bbbc2893c6d63eb630e1240b0de861e85c887ba4b`
- M3 / P1 External 四个参考文件：
  - `p1_external_mouse_replication_protocol.json`: `d00094db6258491e9ff31af6d2b7678409faa9a968780ba1a120fa22b48e8941`
  - `m3_ibl_short_replication_v1_protocol.json`: `2a4595a9853b891746a3ba087b032c3a15e6f63c5bd64469266b0f1e220f10a6`
  - `m3_ibl_short_replication_v1_split.json`: `0a1c7749da2dc8e58d711176b42d890b01352469f4f40fbcdd37da05ecab885f`
  - `m3_ibl_short_replication_v1_results.json`: `1a3cc57601e8a9cab0c9696979ea250e38282fcbea2e8327d35b81d28e4b0595`
- 外部 6 鼠封存数据清单 `artifacts/magi_hg/etgi_v2_ext1/manifest.json`：
  - SHA-256 = **`ab3b0082904863693d85606e3c605dddacbf65b19f4c7b8ee7f063dfb811508d`**
  - 6 鼠 × 3 相位（18 个 `.npy`，`int32`, `[720, 40]`），精确对账 `42 GETs / 113,434,412 bytes`，M3 sidecar `offline_GETs = 0`；全部 6 鼠 Phase 0 逐位匹配 `P1 External Mouse Replication` 归档 `counts_sha256`；全部 3 相位 `ap_pass = true` 且 `250ms -> 1000ms` 守恒误差为 `0`；严格间隔 `gap01 = 60.0 s`、`gap02 = 240.0 s`。
  - 拟合窗固定为 `phase0[280:720]`（`440` bins = `110 s`）；仅使用拟合窗计数按固定种子 `default_rng(888001)` 过滤 `sum >= 20` 选取前缀嵌套 `cols_8 ⊂ cols_16`（6 鼠可用活跃单元数为 `36–40 / 40`，零偷看 Phase 1/2）。

## 3. 实验矩阵与冻结配置

- **完全沿用 Phase 4 冻结参数**：`d ∈ {1, 2, 4, 8}`，`Exp-NB` + 零抵消 Boxed `log r` / 泊松参考稳定化 `log-PMF` + `O(T d^4)` `Laplace-2` 精确梯度；`REG_NONE` 与 `REG_G5_BASE = {lam_C: 2.0, lam_s: 0.25, lam_r: 0.5, lam_r0: 0.1}`；`OPT_MAXITER=400, OPT_MAXCOR=30, OPT_FTOL=1e-12, OPT_GTOL=1e-7`；`N_STARTS=2`；2 分量防御混合 SMC（`0.85 Lap + 0.15 Prior`），`5` 个 CRN 种子（`P=2048`）+ `1 × P=4096` 参考；统一 `SMC_LOG_RATE_CAP = 20.0`；`N_ROLLOUTS=200`。
- **CRN 键**：主评估 `crn_key=(animal, M, d, "gap60")`（使 `Ext_A_Unreg` 与 `Ext_A_Reg` 逐鼠逐维共享精确共同随机数）；远距压力测试 `crn_key=(animal, 8, d, "gap240")`。

| 条件 | `M` | 正则 | 拟合窗 | 评估窗 | 拟合数 | 获胜评估数 |
| --- | --- | --- | --- | --- | --- | --- |
| `Ext_A_Unreg` | 8 | `REG_NONE` | `T=110 s` | Phase 1（`+60 s`） | `48` | `24` |
| `Ext_A_Reg` | 8 | `REG_G5_BASE` | `T=110 s` | Phase 1（`+60 s`）+ Phase 2（`+240 s`） | `48` | `24 + 24` |
| `Ext_B_M16_Reg` | 16 | `REG_G5_BASE` | `T=110 s` | Phase 1（`+60 s`） | `48` | `24` |
| **合计** | — | — | — | — | **`144`** | **`96`（`72` 主 + `24` 远距）** |

另对 `M8_Gap60`、`M16_Gap60` 与 `M8_Gap240` 计算静态 `H0_NB`（`d=0`）参考基线。

## 4. 工程硬门控（`G1–G7`，全部须通过）

1. `G1_preserve_11layer_and_ext_pins_ok`
2. `G2_protocol_and_strict_finite_ok`
3. `G3_ext1_oracle_reverify_ok`（`ZM_2240` `d ∈ {1,2,4,8}` AD `<= 1e-10` 及防御混合 SMC 对 1D Grid `<= 1e-3`）
4. `G4_count_ll_sanity_and_certs_ok`（`0` 正计数边际似然异常、`0` Mode 证书失败）
5. `G5_complete_144_fits_and_96_evals`
6. `G6_fitted_endpoint_torch_ad_ok`（6 只外部小鼠各抽 1 个实际拟合端点覆盖 `d=1,2,4,8` 与 `M=8,16` 的 `T=24` 切片 AD `<= 1e-10`）
7. `G7_def_smc_stability_and_cap_ok`（全部 `96/96` 评估模型 `|4096 - mean2048| <= 0.01` 且统一 `cap=20.0`）

所有科学复现端点 `E1–E4` 无论复现、部分复现或证伪均对称如实报告，不作任何事后修改或筛选。
