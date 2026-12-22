# MAGI-HG P1 External Mouse Replication 结果稿

> 性质：冻结设计的执行结果；`scored=false`，`promotion="none"`。6 只 IBL Brain-Wide Map 小鼠与既有 7-panel `{CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048}` 及 M3 排除队列均无交集；但它们来自**同一公开 IBL Brain-Wide Map release**，不是新实验室或新采集外部队列。本稿只声称“同一公开 release 内、与 7-panel 无重叠的独立动物上重新冻结端点的复现检验”，不声称跨实验室独立队列复现，也不复用 M3 assay 评分结果。所有数字来自冻结协议 SHA `d00094db6258491e9ff31af6d2b7678409faa9a968780ba1a120fa22b48e8941` 及其 6 个 animal cell。协议冻结后未修订；执行器缺陷修复均发生在最终 6 个 cell 生成之前，未改动设计稿、协议或任何既有冻结归档。

## 1. 冻结指纹与执行状态

| 文件 | bytes | SHA-256 |
|---|---:|---|
| `docs/MAGI_HG_P1_EXTERNAL_MOUSE_REPLICATION_DESIGN.zh-CN.md` | 14094 | `51579da54fad9b9de86543f7ec51521cad2abd9c48801cbefd5d776a6736d404` |
| `scripts/magi_hg_p1_external_mouse_replication_freeze_protocol.py` | 15832 | `6664904f1202441f282d3f7ea96b7d0cdfce6d0b6551bb61d20afe2dc018b9ed` |
| `results/magi_hg/p1_external_mouse_replication_protocol.json` | 25248 | `d00094db6258491e9ff31af6d2b7678409faa9a968780ba1a120fa22b48e8941` |
| `experiments/magi_hg_round/p1_external_mouse_replication.py` | 64873 | `e99c08bf6b6e90b892a9587aaca995c04245852fb09386348a728f03e328e4e0` |
| `results/magi_hg/p1_external_mouse_replication_score.json` | 64492 | `00c66d3f5435ae128a2f1fe694de1a465820ffd35f473a0c2fc7539bb15bc2b2` |
| `results/magi_hg/p1_external_mouse_replication_validation.json` | 3637 | `cae0ba83844395773b5d2df8b56fbe6f2c617c7f0e829ae402a178b9ef634b3d` |
| `results/magi_hg/p1_external_mouse_replication_cells/ZM_2240_external_mouse_replication_cell.json` | 46210 | `3b6bcfa0b2d32f617543d8f3713c166be003c2ba2636f8bc522eae445f7dbfac` |
| `results/magi_hg/p1_external_mouse_replication_cells/ZFM-02373_external_mouse_replication_cell.json` | 48094 | `d63a31ed16b6deec04b92893ed41df9e083999cf3708856573f03518d9069cf5` |
| `results/magi_hg/p1_external_mouse_replication_cells/UCLA034_external_mouse_replication_cell.json` | 48041 | `3bf9fa645eaf365c8d4ef19feea5deaa175eacead767027e3c2bd3544ae4a675` |
| `results/magi_hg/p1_external_mouse_replication_cells/ZM_2241_external_mouse_replication_cell.json` | 46638 | `af19586f40e7fbac977b52f689a14cabd8794ce3afa738a504fa677c80ee139a` |
| `results/magi_hg/p1_external_mouse_replication_cells/CSH_ZAD_029_external_mouse_replication_cell.json` | 45846 | `b654630ab2d79b1b47fd06fb4e08b130b03593cc6c0f490cc3846f4c476203b5` |
| `results/magi_hg/p1_external_mouse_replication_cells/KS094_external_mouse_replication_cell.json` | 46263 | `4736b4004fddbb85034efa18c31bced3c54b61cdde3da0a42047492a3d86db05` |

协议未记录 `execution_revisions`；设计稿、协议 SHA 与 21 条参照 artifact SHA 均按冻结值校验通过。本任务只新增文件，未修改任何既有冻结协议、cell 或模块，未生成/提交 `.npz` 或 `*.tmp`。

## 2. 门禁与校验总览

| 门禁 | 结果 | 证据 |
|---|---|---|
| G-PROTO | 通过 | 6 个 cell `G-PROTO=true`；协议 SHA 常量等于重算值 `d00094...e8941`；设计稿 SHA 匹配；schema/几何/分支规则/flags（`scored=false`, `promotion="none"`）通过 |
| G-DATA | 通过 | M3 split/results/protocol SHA 通过；6 只 subject 顺序与 M3 一致；`reference_artifacts: n_checked=21, pass=true, mismatches=[]`；每鼠窗口、budget、range whitelist、panel 重放、分箱守恒通过 |
| G-FIN | 通过 | 全部风险/熵/协方差/energy score/自由生成标量 finite；全池与子集 PLDS `max_spectral_radius_A=0.980212`（≤ `0.995+1e-9`） |
| G-CAUSAL | 通过 | 6 只动物 `causal_worst_abs_diff=0.0`（采样原点 `[480,576,668]`，起点后计数置零，`ms` 与 `Ps` 逐位相等） |
| G-NLB | 通过 | 6 只动物对 12 个探针 fit 窗计数逐列重排后重拟合，`A,Q,C,b,mu0,V0` 最大绝对差 `0.0` |
| G-AGG / G-VALID | 通过 | `all_pass=true`；`all_gates_pass=true`；`aggregate_recompute_max_abs_diff=0.0`；`score_recompute_max_abs_diff=0.0`；`delta_max_diff=0.0`；`aggregate_recompute_mismatches=[]`；`score_recompute_mismatches=[]`；`branch_ok=true`；`gates_match=true`；`flags_ok=true`；`reference_artifacts_mismatches=0` |

## 3. 队列、来源审计与取数对账

### 3.1 冻结队列、时间窗与计数面板

与 7-panel 交集为空；与 M3 排除队列交集为空。每鼠只评价 M3 **第一相位窗** 180 s（250 ms 分箱，共 720 bins；前 440 bins fit `[0,110) s`，后 280 bins eval `[110,180) s`）。面板由 M3 冻结的 40 单元（20 Isocortex + 20 TH）固定；探针索引 `[12, 30, 26, 4, 35, 22, 0, 10, 11, 19, 6, 8]`（12 个），其余 28 个为拟合池。探针永不进入 PLDS 拟合；探针解码器是 fit 窗后验均值上的 `ridge=1e-6` 评价适配器。

| 动物 | 第一相位窗 `[s0,s1)` | 720-bin counts shape | Isocortex / TH 事件数（`region_event_totals`） | `counts_sha256` |
|---|---:|---:|---:|---|
| ZM_2240 | `[30,210)` | `[720, 40]` | 28,782 / 23,816 | `3a661c1d8dfdb4db92e1964ddd3817afd91f99c317cbe9802a5af320eb20940c` |
| ZFM-02373 | `[60,240)` | `[720, 40]` | 18,979 / 33,136 | `1ef8e0c888cc92d1ee467762533bc18c3d40033e46b967d6e56f610bbf92c745` |
| UCLA034 | `[30,210)` | `[720, 40]` | 53,869 / 36,981 | `83d7f2e7980f8175ce5f7f4d0514f8358437ce756df69365e909cc421cfb3ac2` |
| ZM_2241 | `[30,210)` | `[720, 40]` | 20,154 / 29,410 | `2ad8556639e3c0ba434a0562c3fcccfd08e9878ab6e5e5aa66a6f5470f098036` |
| CSH_ZAD_029 | `[90,270)` | `[720, 40]` | 17,986 / 28,343 | `ce43fc0bffd227e0c1c800637094b42ece4ba456414af898d5449c4908688c00` |
| KS094 | `[180,360)` | `[720, 40]` | 17,803 / 27,046 | `cd89370647db6756eace2694fea74d3979765123506396151947ff77f913b125` |

每鼠 `bpod_pass=true`；`fit_panel` 重放与 M3 `m3_ibl_short_replication_v1_results.json` 逐单元 ID、fit 事件数和守恒关系一致。

### 3.2 取数预算与离线审计

事件 payload 使用新建最小范围客户端，白名单由冻结 M3 split 的 `range_plan` 生成；该计划覆盖 M3 冻结的**全部 3 相位** planned ranges，因此传输预算对应 42 个精确 Range GET 与 `113,434,412` 字节；事件实际分箱与评价仅使用本协议第一相位窗。sidecar 从既有只读缓存离线打开，`offline_GETs=0`。未访问白名单以外的 subject/window、行为预测器、H0 或 Blind-6。

| 动物 | GETs | bytes | n_allowed | n_ledger | offline_GETs |
|---|---:|---:|---:|---:|---:|
| ZM_2240 | 6 | 14,192,997 | 6 | 6 | 0 |
| ZFM-02373 | 9 | 28,520,056 | 9 | 9 | 0 |
| UCLA034 | 9 | 27,940,147 | 9 | 9 | 0 |
| ZM_2241 | 6 | 14,300,998 | 6 | 6 | 0 |
| CSH_ZAD_029 | 6 | 14,210,273 | 6 | 6 | 0 |
| KS094 | 6 | 14,269,941 | 6 | 6 | 0 |
| **合计** | **42** | **113,434,412** | **42** | **42** | **0** |

## 4. 全池 PLDS 拟合诊断

模型：Poisson PLDS，`k=4`，`dt=0.25`，EMCFG `max_iterations=150, rel_tol=1e-5, spectral_cap=0.995`；仅 fit 窗 440 bins 与 28 个池单元。6/6 全池拟合 `converged=true`。

| 动物 | EM iter | converged | fit_loglik_laplace | full rho(A) | 最坏子集 rho(A) | 子集拟合数 | 子集 `converged=false` |
|---|---:|---:|---:|---:|---:|---:|---:|
| ZM_2240 | 8 | true | -16089.472943 | 0.851943 | 0.851943 | 6 | 3 |
| ZFM-02373 | 10 | true | -15734.219518 | 0.713087 | 0.753590 | 6 | 1 |
| UCLA034 | 20 | true | -19396.352708 | 0.948817 | 0.961590 | 6 | 1 |
| ZM_2241 | 30 | true | -13019.787447 | 0.801680 | 0.926874 | 6 | 3 |
| CSH_ZAD_029 | 26 | true | -17447.122282 | 0.893212 | 0.901754 | 6 | 1 |
| KS094 | 19 | true | -16972.535596 | 0.923901 | 0.980212 | 6 | 0 |

G-FIN 只要求数值有限与谱半径上限，不要求所有子集 EM 收敛；全队列 36 个 `k=8/16` 子集拟合中 9 个 `converged=false`（逐鼠计数见上），均保持有限且 `rho(A)<=0.980212`，该收敛比例在 T3 解读中作为限制披露。

## 5. T1 与 T2：主端点与配对差

风险单位为 nats/bin；差值定义为 `baseline - PLDS`，正值表示 PLDS 更优。探针 1 s 风险为 48 origins × 前 4 bins 平均。

| 动物 | `risk_PLDS_full` | `risk_C0` | `risk_C1` (EWMA) | `risk_C2` (GLM) | `delta_cross_1s` | `delta_dyn_ewma_1s` | `delta_dyn_cbest_1s` | `delta_cross_2s` | `delta_dyn_ewma_2s` | `delta_c0_1s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ZM_2240 | 1.537652 | 1.768215 | 1.747421 | 1.745530 | 0.207878 | 0.209769 | 0.178229 | 0.251920 | 0.233182 | 0.230563 |
| ZFM-02373 | 1.190562 | 1.386789 | 1.311589 | 1.337190 | 0.146628 | 0.121027 | 0.118515 | 0.160860 | 0.135159 | 0.196227 |
| UCLA034 | 2.074951 | 2.145930 | 2.102767 | 2.093026 | 0.018075 | 0.027816 | 0.012794 | 0.049610 | 0.064318 | 0.070979 |
| ZM_2241 | 1.578816 | 2.157151 | 1.809555 | 1.724836 | 0.146021 | 0.230739 | 0.113902 | 0.248496 | 0.361422 | 0.578335 |
| CSH_ZAD_029 | 1.408184 | 1.840401 | 1.808070 | 1.686680 | 0.278496 | 0.399886 | 0.272077 | 0.306486 | 0.391224 | 0.432217 |
| KS094 | 1.097095 | 1.187401 | 1.159075 | 1.139795 | 0.042700 | 0.061980 | 0.037410 | 0.042094 | 0.057561 | 0.090306 |

### 5.1 队列汇总（n=6）

| 端点 | mean | median | min | max | 正值数 | 单侧符号检验 p（描述性） |
|---|---:|---:|---:|---:|---:|---:|
| `delta_cross_1s` | 0.139966 | 0.146324 | 0.018075 | 0.278496 | 6/6 | 0.015625 |
| `delta_dyn_ewma_1s` | 0.175203 | 0.165398 | 0.027816 | 0.399886 | 6/6 | 0.015625 |
| `delta_dyn_cbest_1s`（敏感性） | 0.122155 | 0.116208 | 0.012794 | 0.272077 | 6/6 | 0.015625 |
| `delta_cross_2s` | 0.176578 | 0.204678 | 0.042094 | 0.306486 | 6/6 | 0.015625 |
| `delta_dyn_ewma_2s` | 0.207144 | 0.184171 | 0.057561 | 0.391224 | 6/6 | 0.015625 |
| `delta_c0_1s`（参考） | 0.266438 | 0.213395 | 0.070979 | 0.578335 | 6/6 | 0.015625 |

### 5.2 分支标签

- **T1：`cross_unit_supported`**（6/6 为正，队列均值 `0.139966>0`）。
- **T2：`dynamic_vs_ewma_supported`**（6/6 为正，队列均值 `0.175203>0`）。
- 只读敏感性 `delta_dyn_cbest_1s` 同为 6/6 为正、均值 `0.122155`，不参与分支判定。上述检验仅在本独立动物集合上按冻结规则描述，不做事后显著性声称。

## 6. T3：小预算观测饱和与任务导向选择

池网格 `k∈{8,16,28}`；`k=28` 与全池是同一冻结拟合；`k=8,16` 子集重拟合 `k=4` PLDS 并重拟合探针解码器；随机策略为 `RANDOM_REPS=2` 嵌套随机子集。风险为 12 探针 1 s 平均。

| 动物 | task k=8 | task k=16 | task k=28 | random k=8（均值） | random k=16（均值） | `delta_task_vs_random_1s` | rel_gain 8→16 | rel_gain 16→28 | task 饱和标签 | random 饱和标签 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| ZM_2240 | 1.576663 | 1.557295 | 1.537652 | 1.586719 | 1.565771 | 0.009266 | 0.012284 | 0.012614 | not_saturated_at_16 | not_saturated_at_16 |
| ZFM-02373 | 1.279872 | 1.203880 | 1.190562 | 1.243183 | 1.249904 | 0.004667 | 0.059375 | 0.011062 | not_saturated_at_16 | not_saturated_at_16 |
| UCLA034 | 2.076737 | 2.079625 | 2.074951 | 2.019770 | 2.001241 | -0.067675 | -0.001391 | 0.002247 | not_saturated_at_16 | saturated_at_16 |
| ZM_2241 | 1.572232 | 1.555405 | 1.578816 | 1.562115 | 1.568273 | 0.001376 | 0.010703 | -0.015051 | saturated_at_16 | no_gain_16_to_full |
| CSH_ZAD_029 | 1.405803 | 1.465159 | 1.408184 | 1.520628 | 1.439193 | 0.044429 | -0.042222 | 0.038887 | not_saturated_at_16 | not_saturated_at_16 |
| KS094 | 1.096188 | 1.099154 | 1.097095 | 1.104956 | 1.100881 | 0.005248 | -0.002706 | 0.001873 | not_saturated_at_16 | not_saturated_at_16 |

`delta_task_by_k` 逐鼠（task−random，正表示 task 更优）：

| 动物 | k=8 | k=16 |
|---|---:|---:|
| ZM_2240 | 0.010056 | 0.008476 |
| ZFM-02373 | -0.036689 | 0.046024 |
| UCLA034 | -0.056967 | -0.078383 |
| ZM_2241 | -0.010117 | 0.012868 |
| CSH_ZAD_029 | 0.114825 | -0.025966 |
| KS094 | 0.008768 | 0.001727 |

### 6.1 队列按 k 汇总（n=6）

| k | task mean | task median | random mean | random median | delta mean | delta median | delta 正值数（task vs random） |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.501249 | 1.489018 | 1.506229 | 1.541372 | 0.004979 | -0.000674 | 3/6 |
| 16 | 1.493419 | 1.510282 | 1.487544 | 1.502482 | -0.005876 | 0.005102 | 4/6 |
| 28 | 1.481210 | 1.472918 | 1.481210 | 1.472918 | 0.0 | 0.0 | — |

队列饱和相对增益（描述性）：

| 策略 | 区间 | mean | median | min | max | 正值数 |
|---|---|---:|---:|---:|---:|---:|
| task | 8→16 | 0.006007 | 0.004656 | -0.042222 | 0.059375 | 3/6 |
| task | 16→28 | 0.008605 | 0.006655 | -0.015051 | 0.038887 | 5/6 |
| random | 8→16 | 0.011712 | 0.006431 | -0.005406 | 0.053554 | 4/6 |
| random | 16→28 | 0.007811 | 0.010699 | -0.036832 | 0.047477 | 4/6 |

### 6.2 分支标签与解读边界

- 合并主端点 `delta_task_vs_random_1s` 值 `[0.009266, 0.004667, -0.067675, 0.001376, 0.044429, 0.005248]`：5/6 为正，但队列均值 `-0.000448`（由 `UCLA034=-0.067675` 拉低），中位数 `+0.004957`，描述性单侧符号 p=`0.109375`。按冻结规则（`>=5/6` 正**且**队列均值 `>0`）判定为 **`task_selection_not_supported`**。
- 饱和：task 策略仅 `ZM_2241` 为 `saturated_at_16`，其余 5 只为 `not_saturated_at_16`；random 策略 `UCLA034` 为 `saturated_at_16`、`ZM_2241` 为 `no_gain_16_to_full`、其余 4 只为 `not_saturated_at_16`。在本 6 鼠队列上未观察到一致的小预算饱和或任务导向 Riccati 选择优势。
- 子集拟合约束：6 只动物各 6 个 `k=8/16` 子集拟合，共 9 个 `converged=false`（ZM_2240 3、ZFM-02373 1、UCLA034 1、ZM_2241 3、CSH_ZAD_029 1、KS094 0）；这些行仍满足 G-FIN 有限性与谱半径上限。T3 为按冻结规则归档的阴性/混合结果，不做事后调参。

## 7. T4：联合预测分布与自由生成（描述性，无成功门）

联合预测：48 origins 上每条路径 `S_pred=2048` 次采样（energy score 使用 `S_energy=256`），比较 1 s 累计探针计数协方差/相关结构、energy score 与独立列重排对照；自由生成：`128` 条长度 `280` bins 的平稳路径（`_simulate_counts`，`mu0=0`、Lyapunov 平稳 `V0`）。

### 7.1 联合预测与 energy score

| 动物 | cov_rel_frob | corr_rel_frob | trace_ratio | offdiag pred | offdiag emp | energy_score_1s | energy_score_ind_1s | dependence_skill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ZM_2240 | 0.587623 | 0.352204 | 0.477230 | 0.233376 | 0.255448 | 14.277016 | 14.335978 | 0.058962 |
| ZFM-02373 | 0.841748 | 0.576712 | 0.590653 | 0.153722 | 0.166145 | 11.570310 | 11.503519 | -0.066790 |
| UCLA034 | 0.525824 | 0.531815 | 0.628744 | 0.162306 | 0.181312 | 18.835823 | 18.777972 | -0.057851 |
| ZM_2241 | 0.781904 | 0.589012 | 0.237190 | 0.096679 | 0.189142 | 35.949496 | 35.900148 | -0.049349 |
| CSH_ZAD_029 | 335.955915 | 0.491897 | 271.661819 | 0.285488 | 0.271425 | 15.148558 | 16.667705 | 1.519148 |
| KS094 | 6.770151 | 0.607622 | 5.802802 | 0.240004 | 0.171893 | 11.371260 | 11.445035 | 0.073775 |
| **队列 mean** | 57.5772 | 0.524877 | 46.5664 | 0.195262 | 0.205894 | 17.8587 | 18.1051 | 0.246316 |
| **队列 median** | 0.811826 | 0.554264 | 0.609699 | 0.197841 | 0.185227 | 14.7128 | 15.5018 | 0.004807 |

队列范围：`corr_rel_frob` `[0.352204, 0.607622]`；`cov_rel_frob` `[0.525824, 335.955915]`；`trace_ratio` `[0.237190, 271.661819]`；`energy_score_1s` `[11.371260, 35.949496]`；`energy_dependence_skill` `[-0.066790, 1.519148]`（3/6 为正，中位数 `0.004807`）。`CSH_ZAD_029` 与 `KS094` 的协方差误差、迹比出现数量级离群（CSH `trace_ratio=271.66`、`cov_rel_frob=335.96`；KS `trace_ratio=5.80`、`cov_rel_frob=6.77`），队列均值被显著拉高；中位数显示典型动物 `corr_rel_frob≈0.554`、`trace_ratio≈0.610`。T4 为描述性终点且无成功门，不以该读数作生成模型拟合优度或依赖结构成功声明。

### 7.2 自由生成路径统计

| 动物 | freegen_mean_rel_mae | freegen_fano_mae | freegen_lag1_mae | freegen_corr_rel_frob |
|---|---:|---:|---:|---:|
| ZM_2240 | 1.974648 | 1.068113 | 0.115706 | 0.335737 |
| ZFM-02373 | 0.864930 | 3.768943 | 0.118425 | 0.361981 |
| UCLA034 | 0.230542 | 1.050438 | 0.143787 | 0.362007 |
| ZM_2241 | 0.671765 | 0.901639 | 0.239518 | 0.397435 |
| CSH_ZAD_029 | 0.638203 | 288.384766 | 0.187049 | 0.796874 |
| KS094 | 0.698423 | 12.485038 | 0.129862 | 0.580242 |
| **队列 mean** | 0.846418 | 51.2765 | 0.155724 | 0.472380 |
| **队列 median** | 0.685094 | 2.41853 | 0.136824 | 0.379721 |

生成/经验逐探针摘要（cell `free_generation` 存档的探针均值）：CSH_ZAD_029 生成 Fano 均值 `290.90` vs 经验 `2.98`、KS094 `13.98` vs `1.73`，与这两鼠的协方差离群一致；其余 4 只生成 Fano 均值 `1.50–4.39` vs 经验 `2.12–2.56`。自由生成整体仅作描述性记录，不声称生成路径可替代真实数据或用于决策。

## 8. 分支判读总表

| 检验 | 冻结规则 | 队列读数 | 分支标签 |
|---|---|---|---|
| T1 跨单元共享潜态预测收益 | `delta_cross_1s>0` 且 ≥5/6 正、均值 >0 | 6/6 正；mean `0.139966`；median `0.146324` | **`cross_unit_supported`** |
| T2 动态潜态 vs 匹配 EWMA | `delta_dyn_ewma_1s>0` 且 ≥5/6 正、均值 >0 | 6/6 正；mean `0.175203`；median `0.165398` | **`dynamic_vs_ewma_supported`** |
| T3 小预算任务选择 | `delta_task_vs_random_1s>0` 且 ≥5/6 正、均值 >0 | 5/6 正；mean `-0.000448`；median `0.004957` | **`task_selection_not_supported`** |
| T4 联合预测/自由生成 | 仅描述性，无成功门 | cov/corr、energy score 与 freegen 指标见 §7 | 无二值标签（描述性） |

## 9. 披露、限制与非目标

- **独立性边界**：6 只动物与 7-panel 及 M3 旧候选/排除队列无交集，属于同一公开 IBL Brain-Wide Map release 内独立动物；不是新实验室、不是新采集外部队列。M3 协议 scope 原文：
  > "Independent-animal repeat of the secondary short-time contrast in the same IBL Brain-Wide Map release. No new laboratory or external-cohort claim; no online release-clock, cross-animal fit, behavioral predictor, generation, H0 or Blind-6 access, or changes to existing artifacts or strategies."
- **M4 source audit 边界**：`m4_ibl_source_audit_v1_results.json` 的 `certified_source_side_partitions=0`；本协议采用同一会话内时间切分（fit 440 bins / eval 280 bins），不做也不声称源侧隔离 partition；不将同会话时间切分称为源侧隔离。
- **M3 关系**：不复用 M3 评分结果或 M3 assay 端点；重新冻结 250 ms、`k=4`、跨单元/历史基线/小预算/联合分布端点。事件取数白名单按 M3 冻结 `range_plan` 覆盖全 3 相位范围（42 GETs / 113,434,412 bytes），但只分箱/评价第一相位窗；sidecar 只读离线打开（`offline_GETs=0`），未访问行为预测器、H0 或 Blind-6。
- **探针与泄漏控制**：12 个探针不进入任何 PLDS 拟合；探针解码器为 fit 窗后验均值上的评价期 ridge 适配器；G-NLB 逐列重排后参数最大差 `0.0`，G-CAUSAL 前 440 步状态最大差 `0.0`。
- **统计边界**：n=6；所有符号检验 p 仅作描述性，分支标签严格按冻结阈值读出；不做事后调参、不选择性报告。T3 阴性/混合结果与 T4 离群读数均按原样归档。
- **归档边界**：`scored=false`、`promotion="none"`；未修改任何既有冻结协议/cell/模块，未提交 `.npz`/`*.tmp`；本结果稿不声称临床、决策或外部队列用途。
