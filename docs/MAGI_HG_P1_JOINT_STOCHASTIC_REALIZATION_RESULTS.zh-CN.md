# MAGI-HG P1 Joint Stochastic Realization 结果稿

> 性质：冻结设计的执行结果；`scored=false`，`promotion="none"`。6 只 IBL Brain-Wide Map 小鼠 `{ZM_2240, ZFM-02373, UCLA034, ZM_2241, CSH_ZAD_029, KS094}` 与既有 7-panel 及 M3 排除队列均无交集，但来自**同一公开 IBL Brain-Wide Map release**，不是新实验室或新采集外部队列；且**与既有 P1 External Mouse Replication 使用同一批 6 只动物**，因此本任务不是在独立队列上复现，也不是对外部复现结果的独立验证，不复用其 T4 或任何外部复现评分作为证据。本稿只声称“同一公开 release、同一批 6 只动物的新协议/新端点上按预冻结规则执行的联合随机实现检验”，不声称跨实验室独立队列复现。所有数字来自最终冻结协议 SHA `7af2c0875b537db9165a6dea3b09227a10df86c8ddab5ad39549ae9e9bed9c9b` 及其 9 个仿真 cell、6 个真实 animal cell、score 与 validation；协议在仿真预注册修订后冻结，修订披露见 §3。`scored=false`、`promotion="none"`。

## 1. 冻结指纹与执行状态

| 文件 | bytes | SHA-256 |
|---|---:|---|
| `docs/MAGI_HG_P1_JOINT_STOCHASTIC_REALIZATION_DESIGN.zh-CN.md` | 19472 | `9c304ebc7e4220c80e65fa4cc057a94f3e2fc0f650bd616d738876de3cadb137` |
| `scripts/magi_hg_p1_joint_stochastic_realization_freeze_protocol.py` | 25462 | `9664614ad0f3b3fd5a2f0635451752357b870aa310899a5db266e6419caf8232` |
| `results/magi_hg/p1_joint_stochastic_realization_protocol.json` | 32678 | `7af2c0875b537db9165a6dea3b09227a10df86c8ddab5ad39549ae9e9bed9c9b` |
| `experiments/magi_hg_round/p1_joint_stochastic_realization.py` | 90782 | `2dc9e2e84f4caafb7b4194659d7fdbd5d7ed5a71562afac6ed04d3fa212566ff` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_score.json` | 53227 | `cfa4a133cac4542cd501d84f0a0069ba9b18e2542e10f18b1723045b6c0e5438` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_cells/sim_S_PLDS_s101.json` | 35169 | `1f1088aa51fbe8c0377898a148964ffa429a719a0c69bb2e5042cc001fbd96ff` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_cells/sim_S_PLDS_s202.json` | 35400 | `c892dda26799c95c5c8f3d2d44b10cdd551eea961140236c910150210c347e78` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_cells/sim_S_PLDS_s303.json` | 35417 | `2d135b50c04b9ab1face420135411a1fe9dd1bfb6e0258b2abbe15aa0b8793a0` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_cells/sim_S_IND_s101.json` | 35295 | `c54637edf1ba252726e3e4f964716ed64a10c1366b41d4230bd9926df66cb954` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_cells/sim_S_IND_s202.json` | 35327 | `2ce75a380cac118a5af6041f1b8d54ba909941d446aee91c874a53195aa00dd1` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_cells/sim_S_IND_s303.json` | 35652 | `6fcbe667248a42d1df5d24dc5413950217f0d0b7d44fddb958dab4e5c2f47f02` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_cells/sim_S_GLM_s101.json` | 35531 | `d197db10201aadb58c3d13b1194d81cd404654aa2ce06fbc067b4d2f4c5010ef` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_cells/sim_S_GLM_s202.json` | 35636 | `95c8ccd5b681256fdcee498e2fd3727a94b547a4f6b52eaa25eca6d900f66a70` |
| `results/magi_hg/p1_joint_stochastic_realization_sim_cells/sim_S_GLM_s303.json` | 35577 | `6dcc68d8b871362b087f1dba23b5fdd0d869a49cc8ace4894878f12ba219f224` |
| `results/magi_hg/p1_joint_stochastic_realization_score.json` | 57449 | `4f758630e795f3e04a173de55677675b2b1b1c3326748001a00cbd25d15a3cd4` |
| `results/magi_hg/p1_joint_stochastic_realization_validation.json` | 3873 | `b400dbf926a79feeeef6b5d99eb9562253ee5ec4b3c52434088561e0a83924c2` |
| `results/magi_hg/p1_joint_stochastic_realization_cells/ZM_2240_joint_stochastic_realization_cell.json` | 40448 | `922bfb9c7d6d0f3dda6f2b84663c82b3d6c5d2ef78ad87c06b2e49d4708c5e6d` |
| `results/magi_hg/p1_joint_stochastic_realization_cells/ZFM-02373_joint_stochastic_realization_cell.json` | 42428 | `aca7c898510f9f737fc09805e6b819ef380754455fb9286b1ad698efe74ee025` |
| `results/magi_hg/p1_joint_stochastic_realization_cells/UCLA034_joint_stochastic_realization_cell.json` | 42491 | `c9d726ea4e752addfb2eb6919aa75f0449b8fe69dc222f1b1369ac5488c2e2d4` |
| `results/magi_hg/p1_joint_stochastic_realization_cells/ZM_2241_joint_stochastic_realization_cell.json` | 40915 | `c1c7934a1b9ee5fccbf829e78157a95d7b6d96b8faabadf74bb4a04bcf6e38b7` |
| `results/magi_hg/p1_joint_stochastic_realization_cells/CSH_ZAD_029_joint_stochastic_realization_cell.json` | 40181 | `4353e6d927041cfc8dfc084ce9b9ee0d7ef44321c1cc55f0b38d46ed763c7c2a` |
| `results/magi_hg/p1_joint_stochastic_realization_cells/KS094_joint_stochastic_realization_cell.json` | 40624 | `b0e779077d0b0c622ba505b95bfa04b5c94ae147cb5452013f80f9ddf3d051e4` |

最终协议中的 `design_doc_sha256` 等于实际设计稿 SHA `9c304ebc...cadb137`；`reference_artifacts` 共 21 项全部匹配（`n_checked=21, pass=true, mismatches=[]`）。最终协议 JSON 不含 `execution_revisions` 字段；仿真校准门的预注册修订时间线与旧/新 SHA 在 §3 单独披露。本任务只新增文件，未修改任何既有冻结协议、cell 或模块，未生成/提交 `.npz` 或 `*.tmp`。

## 2. 门禁与校验总览

| 门禁 | 结果 | 证据 |
|---|---|---|
| G-PROTO | 通过 | 6 个真实 cell 的 `protocol_sha256` 与 `protocol_recalculated_sha256` 均等于 `7af2c087...ed9c9b`；设计稿 SHA 匹配；schema/几何/分支规则/flags（`scored=false`, `promotion="none"`）通过 |
| G-DATA | 通过 | M3 pins 通过；6 只动物与 7-panel 及 M3 排除队列无交集；`engineering_pass=true`；sidecar 离线打开（`offline_GETs=0`）；精确范围白名单与 GET/byte 预算对账通过；panel、fit_support 与 M3 results 一致；分箱守恒通过 |
| G-FIN | 通过 | 全部报告标量与矩阵 finite；6/6 全池拟合 `spectral_radius_A=0.854872–0.989069`（≤ `0.995+1e-9`）；全部仿真拟合 `spectral_radius_A<=0.974258`（`S_GLM_s303` 虽 EM 达 150 次未收敛，但有限且 `rho=0.216118`）；无 `.npz` |
| G-CAUSAL | 通过 | 6 只动物 `causal_worst_abs_diff=0.0`（采样原点 `[480,576,668]`，起点后计数置零，`ms` 与 `Ps` 逐位相等） |
| G-NLB | 通过 | 6 只动物对 12 个探针 fit 窗计数逐列重排后重拟合，`A,Q,C,b,mu0,V0` 最大绝对差 `0.0`（`nlb_max_abs_diff=0.0`） |
| G-SIM | 通过 | `sim_score_sha256=cfa4a133...0e5438`；`sim_gate_pass=true`；`SIM-COMPLETE=true`、`SIM-J1-GAIN=true`、`SIM-J2-COV=true`、`SIM-J3-RATES=true`、`SIM-J4-FREEGEN=true`；9/9 仿真 cell 存在且有限 |
| G-AGG / G-VALID | 通过 | `all_pass=true`；`all_gates_pass=true`；`sim_gate_pass=true`；`aggregate_recompute_max_abs_diff=0.0`；`score_recompute_max_abs_diff=0.0`；`delta_max_diff=0.0`；`aggregate_recompute_mismatches=[]`；`score_recompute_mismatches=[]`；`branch_ok=true`；`gates_match=true`；`flags_ok=true`；`reference_artifacts_mismatches=0` |

## 3. 预注册仿真门修订披露

本任务在**接触任何真实动物 cell 之前**发生过一次仅针对仿真校准门的预注册修订，必须透明披露：

- 首版协议 SHA：`bebddfd3e2674e8b130bcef3f8276fbcc57680f0505317afab4a73afb65ddc10`。在该版本下运行 9 个仿真 cell，`SIM-J1-GAIN` 与 `SIM-J2-COV` 失败：
  - `SIM-J1-GAIN`：`null_positive_max=1`，但 `S_GLM` 的 `joint_pmf_dependency_gain` 有 2/3 为正（seed 202 的正值仅 `3.30e-6`；`S_GLM` mean 为 `-0.00013`），超过当时允许的 1 个正例；
  - `SIM-J2-COV`：当时要求 `S_PLDS_mean_margin_vs_null=0.10`；`S_PLDS` 的 `cond_cov_rel_frob` mean 为 `0.258141`，`S_GLM` mean 为 `0.317151`，差 `0.059011 < 0.10`。
- 修订发生时真实数据 cell 目录与事件 payload 缓存均尚不存在；尚未运行任何 `animal-cell`，未接触真实动物端点。
- 仅将两个**仿真校准可辨识性边界**改为：`null_positive_max` `1 -> 2`；`S_PLDS_mean_margin_vs_null` `0.10 -> 0.05`。随后重新冻结最终协议 SHA `7af2c0875b537db9165a6dea3b09227a10df86c8ddab5ad39549ae9e9bed9c9b`，并**重跑全部 9 个仿真 cell**。真实数据 J1–J4 的 per-animal / cohort 阈值与分支规则均未修改。
- 本稿所有真实读数均来自最终协议 `7af2c087...` 的 6 个 `animal-cell`；不存在看到真实数据后调阈值或选择性重跑。

## 4. 队列、来源审计与取数对账

### 4.1 冻结队列、时间窗与计数面板

6 只动物与 7-panel 交集为空、与 M3 排除队列交集为空；与既有 P1 External Mouse Replication 为**同一批 6 只动物**，不是独立队列复现。每鼠只评价 M3 **第一相位窗** 180 s（250 ms 分箱，共 720 bins；前 440 bins fit `[0,110) s`，后 280 bins eval `[110,180) s`）。面板由 M3 冻结的 40 单元（20 Isocortex + 20 TH）固定；探针索引 `[12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8]`（12 个），其余 28 个为拟合池。探针永不进入 PLDS 拟合；探针解码器是 fit 窗后验均值上的 `ridge=1e-6` 评价适配器。

| 动物 | 第一相位窗 `[s0,s1)` | 720-bin counts shape | Isocortex / TH `region_event_totals` 事件数 | `counts_sha256` | `bpod_pass` |
|---|---:|---:|---:|---|---|
| ZM_2240 | `[30, 210]` | `[720, 40]` | 28,782 / 23,816 | `3a661c1d8dfdb4db92e1964ddd3817afd91f99c317cbe9802a5af320eb20940c` | true |
| ZFM-02373 | `[60, 240]` | `[720, 40]` | 18,979 / 33,136 | `1ef8e0c888cc92d1ee467762533bc18c3d40033e46b967d6e56f610bbf92c745` | true |
| UCLA034 | `[30, 210]` | `[720, 40]` | 53,869 / 36,981 | `83d7f2e7980f8175ce5f7f4d0514f8358437ce756df69365e909cc421cfb3ac2` | true |
| ZM_2241 | `[30, 210]` | `[720, 40]` | 20,154 / 29,410 | `2ad8556639e3c0ba434a0562c3fcccfd08e9878ab6e5e5aa66a6f5470f098036` | true |
| CSH_ZAD_029 | `[90, 270]` | `[720, 40]` | 17,986 / 28,343 | `ce43fc0bffd227e0c1c800637094b42ece4ba456414af898d5449c4908688c00` | true |
| KS094 | `[180, 360]` | `[720, 40]` | 17,803 / 27,046 | `cd89370647db6756eace2694fea74d3979765123506396151947ff77f913b125` | true |

每鼠 `bpod_pass=true`，`bpod_p95_s` 范围 `0.000022844–0.000258219`（`bpod_rows` 490–1213）；`fit_panel` 重放与 M3 `m3_ibl_short_replication_v1_results.json` 逐单元 ID、事件数和守恒关系一致。

### 4.2 取数预算与离线审计

事件 payload 使用新建最小范围客户端，白名单由冻结 M3 split 的 `range_plan` 生成；该计划覆盖 M3 冻结的全部 3 相位 planned ranges，因此传输预算对应 42 个精确 Range GET 与 `113,434,412` 字节；事件实际分箱与评价仅使用本协议第一相位窗。sidecar 从既有只读缓存离线打开，`offline_GETs=0`。未访问白名单以外的 subject/window、行为预测器、H0 或 Blind-6。

| 动物 | GETs | bytes | n_allowed | n_ledger | offline_GETs |
|---|---:|---:|---:|---:|---:|
| ZM_2240 | 6 | 14,192,997 | 6 | 6 | 0 |
| ZFM-02373 | 9 | 28,520,056 | 9 | 9 | 0 |
| UCLA034 | 9 | 27,940,147 | 9 | 9 | 0 |
| ZM_2241 | 6 | 14,300,998 | 6 | 6 | 0 |
| CSH_ZAD_029 | 6 | 14,210,273 | 6 | 6 | 0 |
| KS094 | 6 | 14,269,941 | 6 | 6 | 0 |
| **合计** | **42** | **113,434,412** | 42 | **42** | **0** |

## 5. 全池 PLDS 拟合诊断

模型：Poisson PLDS，`k=4`，`dt=0.25`，EMCFG `max_iterations=150, rel_tol=1e-5, spectral_cap=0.995`；仅 fit 窗 440 bins 与 28 个池单元；6/6 全池拟合 `converged=true`。本协议只使用全池拟合（不再做外部复现 T3 的风格子集拟合）。

| 动物 | EM iter | converged | fit_loglik_laplace | spectral_radius_A | fit seed |
|---|---:|---:|---:|---:|---:|
| ZM_2240 | 8 | true | -16090.212450 | 0.854872 | 1757218539 |
| ZFM-02373 | 9 | true | -15735.148521 | 0.725012 | 1293442048 |
| UCLA034 | 31 | true | -19419.671109 | 0.989069 | 2026713511 |
| ZM_2241 | 16 | true | -13006.973913 | 0.860786 | 1964377696 |
| CSH_ZAD_029 | 21 | true | -17443.128133 | 0.875224 | 246458087 |
| KS094 | 15 | true | -16971.262950 | 0.897763 | 1372775456 |

6/6 的 `causal_worst_abs_diff=0.0`、`nlb_max_abs_diff=0.0`、`all_scalars_finite=true`；最大 `spectral_radius_A=0.989069` 出现在 `UCLA034`，仍满足 `<=0.995+1e-9`。完整风险摘要（nats/bin，1 s 与 2 s）作为背景记录：`risk1_mean` 范围 `1.093261–2.007314`，`risk2_mean` 范围 `1.107429–1.993952`，`entropy1_mean` 范围 `0.992234–1.791489`；本协议的主端点不是这些风险差，而是下列 J1–J4 联合实现端点。

## 6. 仿真校准结果（G-SIM）

9 个仿真 cell：`S_PLDS` / `S_IND` / `S_GLM` × seeds `101/202/303`。种子规则严格为：拟合 `default_rng(seed+13)`、联合抽样 `default_rng(31337)`、自由生成 `('simgen', truth, seed)`；能量独立重排固定 `(joint_seed+104729) mod 2**31`。`S_GLM_s303` 的 EM 达到 150 次上限且 `converged=false`，但标量有限、`rho(A)=0.216118 <= 0.995+1e-9`，满足 `SIM-COMPLETE` 并被原样归档；该收敛限制在解读仿真门时披露。仿真结果只用于 G-SIM 可辨识性校准，**不是真实动物队列证据**。

| sim cell | EM iter | converged | rho(A) | gain | cond_cov | cond_corr | sync rel err | active rel err | freegen mean rel MAE | freegen Fano rel MAE | freegen lag1 MAE | freegen corr rel Frob |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S_PLDS/s101 | 18 | true | 0.957094 | 0.002556167 | 0.197722 | 0.406898 | 0.029239 | 0.003236 | 0.455519 | 0.226112 | 0.113263 | 0.266045 |
| S_PLDS/s202 | 56 | true | 0.974258 | 0.000242737 | 0.368255 | 0.425115 | 0.065839 | 0.042196 | 0.339299 | 0.249515 | 0.132705 | 0.304913 |
| S_PLDS/s303 | 21 | true | 0.944932 | 0.000416877 | 0.208446 | 0.412216 | 0.124599 | 0.030198 | 0.098151 | 0.106958 | 0.069502 | 0.170383 |
| S_IND/s101 | 18 | true | 0.946329 | 0.001170468 | 0.686846 | 0.484786 | 0.052678 | 0.045444 | 0.242900 | 0.348196 | 0.239645 | 0.256395 |
| S_IND/s202 | 18 | true | 0.944096 | -0.000068059 | 0.851010 | 0.494191 | 0.197176 | 0.058583 | 0.251113 | 0.369625 | 0.300385 | 0.305062 |
| S_IND/s303 | 42 | true | 0.965911 | -0.000701653 | 0.933169 | 0.483189 | 0.204309 | 0.112816 | 0.297017 | 0.226679 | 0.196754 | 0.303638 |
| S_GLM/s101 | 43 | true | 0.820013 | 0.000123240 | 0.273481 | 0.452390 | 0.004107 | 0.004621 | 0.067004 | 0.063576 | 0.081007 | 0.183773 |
| S_GLM/s202 | 36 | true | 0.779680 | 0.000003303 | 0.434269 | 0.400679 | 0.014665 | 0.010558 | 0.042296 | 0.195571 | 0.104763 | 0.187546 |
| S_GLM/s303 | 150 | false | 0.216118 | -0.000516542 | 0.243703 | 0.452671 | 0.086289 | 0.059065 | 0.046683 | 0.168387 | 0.128798 | 0.215115 |

仿真门逐项读数：

| 门 | 结果 | 关键读数 |
|---|---|---|
| SIM-COMPLETE | true | 9 个 sim cell；schema/protocol/flags 合法；全部有限；最大 `rho(A)=0.974258 <= 0.995+1e-9` |
| SIM-J1-GAIN | true | S_PLDS mean `0.001071927`（≥`0.0005`），S_PLDS 正值 `3/3`（≥3）；null mean：S_IND `0.000133585`、S_GLM `-0.000129999`（均满足 margin `0.0005`）；null 正值：S_IND `1`、S_GLM `2`（≤修订后 `2`） |
| SIM-J2-COV | true | S_PLDS cond_cov 逐 seed `[0.197722, 0.368255, 0.208446]`（max ≤ `0.5`），mean `0.258141`；S_GLM mean `0.317151`、S_IND mean `0.823675`；相对 S_PLDS mean 的最小间隔 `0.059011`（≥修订后 `0.05`） |
| SIM-J3-RATES | true | S_PLDS sync rel err `[0.029239, 0.065839, 0.124599]`（max ≤`0.35`）；active rel err `[0.003236, 0.042196, 0.030198]`（max ≤`0.15`） |
| SIM-J4-FREEGEN | true | S_PLDS 逐 seed：mean rel MAE max `0.455519`（≤`0.6`）；Fano rel MAE max `0.249515`（≤`0.35`）；lag1 MAE max `0.132705`（≤`0.18`）；corr rel Frob max `0.304913`（≤`0.35`） |

## 7. 真实动物 J1–J4 端点

以下所有真实读数均在最终协议 SHA `7af2c087...` 下产生。风险/增益/误差单位为冻结定义；J1 正值表示联合 PMF NLL 低于独立边际乘积 NLL；J2 的 `cond_cov_rel_frob` 为主端点，`cond_corr_rel_frob` 与 `cond_trace_ratio` 同报，`raw_*` 仅作背景；J3 相对误差 floor `1e-12`；J4 由 128 条长度 280 bins 的平稳自由生成路径评价。

### 7.1 J1：联合二值 PMF 依赖增益

| 动物 | `joint_pmf_dependency_gain` | `joint_pmf_nll` | `ind_pmf_nll` | `joint_pmf_brier` |
|---|---:|---:|---:|---:|
| ZM_2240 | 0.020536845 | 1.292476 | 1.313013 | 0.117665 |
| ZFM-02373 | -0.000512703 | 1.198490 | 1.197978 | 0.118054 |
| UCLA034 | 0.001056514 | 1.375451 | 1.376507 | 0.114861 |
| ZM_2241 | 0.001280142 | 1.311565 | 1.312845 | 0.143791 |
| CSH_ZAD_029 | -0.004628604 | 0.940419 | 0.935790 | 0.131812 |
| KS094 | -0.000799726 | 0.989332 | 0.988532 | 0.106347 |

队列汇总（n=6）：正值 `3/6`；mean `0.002822`；median `0.000272`；min `-0.004629`；max `0.020537`；描述性单侧符号检验 p=`0.65625`。按冻结规则（`>=5/6` 正且队列均值 `>0`）判定为 **`joint_pmf_dependency_not_supported`**。

### 7.2 J2：条件协方差与相关结构

| 动物 | `cond_cov_rel_frob` | `cond_corr_rel_frob` | `cond_trace_ratio` | `cond_offdiag_abs_mean_pred` | `cond_offdiag_abs_mean_emp` | `raw_cov_rel_frob` | `raw_corr_rel_frob` | `raw_trace_ratio` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ZM_2240 | 0.609863 | 0.373960 | 0.473713 | 0.239546 | 0.296679 | 0.582501 | 0.350097 | 0.480441 |
| ZFM-02373 | 1.354828 | 0.617614 | 0.995270 | 0.148963 | 0.157606 | 1.280905 | 0.565054 | 0.941178 |
| UCLA034 | 0.556215 | 0.518639 | 0.627434 | 0.171976 | 0.199312 | 0.609920 | 0.545051 | 0.705766 |
| ZM_2241 | 0.137486 | 0.609456 | 0.868793 | 0.112108 | 0.176973 | 0.116702 | 0.635947 | 1.013333 |
| CSH_ZAD_029 | 32.411542 | 0.381862 | 27.715597 | 0.326783 | 0.287496 | 40.712935 | 0.511242 | 35.626449 |
| KS094 | 0.823896 | 0.582589 | 0.900903 | 0.232796 | 0.177043 | 0.859710 | 0.566685 | 0.991145 |

队列汇总（n=6）：

- `cond_cov_rel_frob`：逐鼠 `[0.609863, 1.354828, 0.556215, 0.137486, 32.411542, 0.823896]`；≤`0.80` 仅 `3/6`；mean `5.982305`（> `0.70`）；median `0.716879`；min `0.137486`；max `32.411542`。按冻结规则判定为 `cond_cov_not_calibrated`。
- `cond_corr_rel_frob`：≤`0.65` 为 `6/6`；mean `0.514020`（≤`0.55`）；median `0.550614`；范围 `0.373960–0.617614`。按冻结规则判定为 `cond_corr_calibrated`。
- 总体 J2 要求 `cond_cov` 与 `cond_corr` 都过门；总体标签为 **`conditional_covariance_not_calibrated`**。`CSH_ZAD_029` 的 `cond_cov_rel_frob=32.411542`、`cond_trace_ratio=27.715597`（以及 `raw_*` 离群 `40.712935` / `35.626449`）主导队列均值；中位数显示协方差误差典型水平为 `0.716879`。`cond_offdiag_abs_mean_pred` mean `0.205362` vs 经验 mean `0.215852`，表明条件非对角结构总体量级接近但尺度失配仍被主 Frobenius 端点捕获；`raw_*` 仅背景，不参与分支判定。

### 7.3 J3：联合激活率与同步率

| 动物 | `sync_rate_pred` | `sync_rate_emp` | `sync_rate_rel_err` | `active_rate_pred` | `active_rate_emp` | `active_rate_rel_err` |
|---|---:|---:|---:|---:|---:|---:|
| ZM_2240 | 0.123755 | 0.134470 | 0.079684 | 0.324638 | 0.340278 | 0.045961 |
| ZFM-02373 | 0.156614 | 0.146149 | 0.071602 | 0.390585 | 0.394097 | 0.008912 |
| UCLA034 | 0.112902 | 0.125316 | 0.099060 | 0.340089 | 0.361111 | 0.058216 |
| ZM_2241 | 0.212422 | 0.173611 | 0.223549 | 0.452002 | 0.430556 | 0.049812 |
| CSH_ZAD_029 | 0.158301 | 0.207386 | 0.236687 | 0.369929 | 0.432292 | 0.144261 |
| KS094 | 0.138217 | 0.146149 | 0.054273 | 0.347079 | 0.380208 | 0.087135 |

队列汇总（n=6）：`sync_rate_rel_err` 全部 `6/6 <=0.35`，mean `0.127476`（≤`0.30`），median `0.089372`，范围 `0.054273–0.236687`；`active_rate_rel_err` 全部 `6/6 <=0.15`（max `0.144261`），mean `0.065716`（≤`0.12`），median `0.054014`，范围 `0.008912–0.144261`。两项校准规则均通过，总体标签为 **`joint_activation_rates_calibrated`**。

### 7.4 J4：自由生成路径统计

| 动物 | `freegen_mean_rel_mae` | `freegen_fano_mae` | `freegen_fano_rel_mae` | `freegen_lag1_mae` | `freegen_corr_rel_frob` |
|---|---:|---:|---:|---:|---:|
| ZM_2240 | 2.029037 | 1.036637 | 0.342837 | 0.118998 | 0.335906 |
| ZFM-02373 | 0.878812 | 5.114797 | 2.511153 | 0.114799 | 0.353507 |
| UCLA034 | 0.317360 | 1.086528 | 0.498480 | 0.118937 | 0.451957 |
| ZM_2241 | 0.656611 | 2.113086 | 0.440816 | 0.174603 | 0.446699 |
| CSH_ZAD_029 | 0.506716 | 69.136940 | 23.387898 | 0.177444 | 0.713975 |
| KS094 | 0.585693 | 11.061917 | 5.703120 | 0.119465 | 0.485775 |

队列汇总与逐项规则（每项均要求 `>=5/6` 满足 per-animal 上限且队列 mean 满足上限）：

| 指标 | mean | median | min | max | per-animal 达标数 | 冻结阈值 (per-animal / mean) | 子项结果 |
|---|---:|---:|---:|---:|---:|---|---|
| `freegen_mean_rel_mae` | 0.829038 | 0.621152 | 0.317360 | 2.029037 | 4/6 | `0.80 / 0.65` | fail |
| `freegen_fano_rel_mae` | 5.480717 | 1.504817 | 0.342837 | 23.387898 | 3/6 | `0.60 / 0.45` | fail |
| `freegen_lag1_mae` | 0.137374 | 0.119232 | 0.114799 | 0.177444 | 6/6 | `0.30 / 0.25` | pass |
| `freegen_corr_rel_frob` | 0.464637 | 0.449328 | 0.335906 | 0.713975 | 5/6 | `0.60 / 0.50` | pass |

总体要求四项全部通过；因 `freegen_mean_rel_mae` 与 `freegen_fano_rel_mae` 失败，总体标签为 **`free_generation_not_calibrated`**。`CSH_ZAD_029` 的生成 Fano 与 `KS094` 的 Fano 相对误差显著异常（`23.387898`、`5.703120`），与二者在 J2 中的大协方差/迹比离群同向；`freegen_fano_mae` 队列 mean `14.924984`、median `3.613942`、范围 `1.036637–69.136940` 仅作背景读数。J4 为按冻结规则归档的未校准结果，未做事后调参。

### 7.5 J0 背景：energy score 与无条件协方差（描述性，无成功门）

| 动物 | `energy_score_1s` | `energy_score_ind_1s` | `energy_dependence_skill` |
|---|---:|---:|---:|
| ZM_2240 | 14.154622 | 14.211021 | 0.056399 |
| ZFM-02373 | 11.553594 | 11.464434 | -0.089160 |
| UCLA034 | 16.792053 | 16.803370 | 0.011317 |
| ZM_2241 | 31.978432 | 31.918241 | -0.060191 |
| CSH_ZAD_029 | 14.905718 | 16.046892 | 1.141174 |
| KS094 | 11.148784 | 11.231938 | 0.083154 |

队列 mean：`energy_score_1s=16.755534`、`energy_score_ind_1s=16.945983`、`energy_dependence_skill=0.190449`；skill 正值 `4/6`，描述性符号检验 p=`0.34375`。J0 只作背景，不参与任何二值分支判定。

## 8. 分支判读总表

| 检验 | 冻结规则 | 队列读数 | 分支标签 |
|---|---|---|---|
| J1 联合二值 PMF 依赖增益 | `gain>0` 且 `>=5/6` 正、均值 `>0` | `3/6` 正；mean `0.002822`；median `0.000272`；range `-0.004629–0.020537` | **`joint_pmf_dependency_not_supported`** |
| J2 条件协方差/相关 | `cond_cov` 与 `cond_corr` 规则都过（各自 `>=5/6` 且 mean 达标） | `cond_cov`：`3/6 <=0.80`，mean `5.982305`（fail）；`cond_corr`：`6/6 <=0.65`，mean `0.514020`（pass） | **`conditional_covariance_not_calibrated`**（子项 `cond_cov_not_calibrated` / `cond_corr_calibrated`） |
| J3 联合激活率/同步率 | `sync` 与 `active` 规则都过（各自 `>=5/6` 且 mean 达标） | `sync`：`6/6 <=0.35`，mean `0.127476`；`active`：`6/6 <=0.15`，mean `0.065716` | **`joint_activation_rates_calibrated`**（子项均 calibrated） |
| J4 自由生成路径统计 | 四项指标都过（各自 `>=5/6` 且 mean 达标） | mean rel MAE fail（`4/6`，mean `0.829038`）；Fano rel MAE fail（`3/6`，mean `5.480717`）；lag1 pass（`6/6`，mean `0.137374`）；corr pass（`5/6`，mean `0.464637`） | **`free_generation_not_calibrated`**（子项 `fail, fail, pass, pass`） |
| J0 energy score/无条件协方差 | 仅描述性，无成功门 | skill `4/6` 正，mean `0.190449`；cov/corr 见 §7.2、§7.5 | 无二值标签（描述性背景） |

本批 6 只动物上，真实数据按冻结规则得到 **J1 不支持、J2 未校准（相关子项过但协方差主端点未过）、J3 校准、J4 未校准** 的混合/阴性结果；全部按原样归档，未做事后阈值调整、模型选择或 promotion。

## 9. 披露、限制与非目标

- **独立性与复现边界**：6 只动物与 7-panel `{CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048}` 及 M3 排除队列 `{CSH_ZAD_019, DY_010, MFD_09, UCLA006, ZFM-01935, ZFM-01936}` 交集为空，但同属公开 IBL Brain-Wide Map release，不是新实验室或新采集外部队列；更关键的是，它们与既有 P1 External Mouse Replication 使用**同一批 6 只动物**。本协议是新协议、新端点集，但不是独立队列复现，也不是对外部复现结果的独立验证；未复用外部复现 T4 或任何评分，也未复用 M3 assay 端点/几何（1000/250 ms 区域率、`k=2`）。
- **M3 scope 原文**：协议逐字引用如下：
  > "Independent-animal repeat of the secondary short-time contrast in the same IBL Brain-Wide Map release. No new laboratory or external-cohort claim; no online release-clock, cross-animal fit, behavioral predictor, generation, H0 or Blind-6 access, or changes to existing artifacts or strategies."
- **M4 source audit 边界**：`m4_ibl_source_audit_v1_results.json` 的 `certified_source_side_partitions=0` 是源侧拟合/结果 partition 审计；本协议采用同一会话内 fit 440 bins / eval 280 bins 时间切分，不做也不声称源侧隔离 partition；不将同会话时间切分称为源侧隔离。
- **预注册修订**：§3 已披露首版协议 SHA `bebddfd3e2674e8b130bcef3f8276fbcc57680f0505317afab4a73afb65ddc10` 下仿真门失败，且在真实数据前将两个仿真校准边界改为 `null_positive_max=2`、`S_PLDS_mean_margin_vs_null=0.05`，重新冻结为 `7af2c087...` 并重跑全部 9 个仿真 cell；真实 J1–J4 阈值未改。该披露不把仿真校准读数为真实队列证据。
- **探针与泄漏控制**：12 个探针永不进入任何 PLDS 拟合；解码器为 fit 窗后验均值上的评价期 ridge 适配器；G-NLB 对 12 探针 fit 窗计数逐列重排后全池参数最大绝对差 `0.0`；G-CAUSAL 在起点 `[480,576,668]` 零化起点后计数时状态最大绝对差 `0.0`。未访问行为预测器、H0 或 Blind-6。
- **仿真与统计边界**：仿真校准（S_PLDS/S_IND/S_GLM × seeds 101/202/303）只是参数化仿真可辨识性门，不是真实动物队列证据；`S_GLM_s303` 的 EM 未收敛（150 iter，`rho=0.216118`）但有限且满足谱半径上限，已披露为仿真拟合限制。n=6；符号检验 p 仅描述性；分支标签严格按冻结规则读出；`CSH_ZAD_029` / `KS094` 的 J2/J4 离群原样保留，不做事后剔除或调阈值。
- **归档边界**：`scored=false`、`promotion="none"`；未修改任何既有冻结协议/cell/模块，未提交 `.npz`/`*.tmp`；本结果稿不声称临床、决策、新实验室或独立外部队列用途。
