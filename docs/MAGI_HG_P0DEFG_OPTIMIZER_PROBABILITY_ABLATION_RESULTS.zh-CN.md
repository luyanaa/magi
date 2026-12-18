# MAGI-HG P0-G/D/E/F｜优化器审计、确定性概率积分、发射消融与多目标验收结果报告

> 性质：冻结设计的执行结果报告；所有新增 JSON 顶层均为 `scored=false`、`promotion="none"`。本稿汇总 P0-G（优化器可靠性审计）、P0-D（确定性一维积分与尾部审计）、P0-E（发射函数消融 E0–E4）和 P0-F（多目标概率验收门）的既有冻结结果，不重跑任何既有 P0/P1 归档，不修改冻结设计、协议、P0-A 原报告/勘误或 `results/magi_hg/*` 旧归档。阈值均由冻结协议预先登记，未事后修改。`P0-D` 与 `P0-F` 的 `verdict=FAIL` 是冻结协议下的真实结果，不通过改阈值、加权总分或重跑归档来改变判定。

## 0. 冻结指纹与归档文件

固定只读边界：

- 既有冻结设计：`docs/MAGI_HG_P0_STOCHASTIC_CONSISTENCY_DESIGN.zh-CN.md`，SHA-256 `71446a8e6e1a756cc483cf21ba2a3a771b603b8ee01616a48b6ccc33245102cc`。
- 新冻结设计：`docs/MAGI_HG_P0DEFG_OPTIMIZER_PROBABILITY_ABLATION_DESIGN.zh-CN.md`，SHA-256 `ffefc0be6e1ec28c8fbd71f88dc4489d1f5b09640177ddff721cf77184b8c2c6`。
- 冻结协议：`results/magi_hg/p0defg_protocol.json`，SHA-256 `5ef6eed3c667826720f9f70322404afd704bab67cb8277eb3bbd58fe194d90a2`。
- 冻结 `m6_plds.py`：`experiments/magi_hg_round/m6_plds.py`，SHA-256 `4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e`；P0-G 直接调用其 `fit_plds`，P0-G/D/E/F 均未修改该文件。
- P0-A 勘误：`docs/MAGI_HG_P0A_MOMENT_AUDIT_ERRATUM.zh-CN.md`，SHA-256 `fd57b87690c2aacf8d1da6a6fe89ad707fd987872f20a60b265e449b9066555c`；既有 P0-A 原报告及其余旧报告/协议/归档保持只读。

| 文件 | 角色 | SHA-256 |
|---|---|---|
| `scripts/magi_hg_p0defg_freeze_protocol.py` | 协议冻结脚本 | `c63533430a8e5bfe4776984b3275e4c30dd357bb590f324a53e912d4781b19ff` |
| `experiments/magi_hg_round/p0defg_common.py` | P0-D/E/F 公共实现 | `8842ab473b5d2d6f6d9f5ec084aaaf461d089ab90f16d1ff7f7fbe09b3bed560` |
| `experiments/magi_hg_round/p0g_optimizer_audit.py` | P0-G 执行器 | `9d6a22f2d2d301628818b9be725d16758d8b287cc59bb17df93b35d979ba04fa` |
| `experiments/magi_hg_round/p0d_quadrature_tail_audit.py` | P0-D 执行器 | `071a917cea56226d3b0f28a0898313dadd236da228cc7a2163c1dc8a48a18bcf` |
| `experiments/magi_hg_round/p0e_emission_ablation.py` | P0-E 执行器 | `c5cad296f9b6666098a6358c4bd30dec5eacb34eeb5f9d624dac33b25a4d6708` |
| `experiments/magi_hg_round/p0f_multimetric_gate.py` | P0-F 执行器 | `edc559648caebd5913fc355093c8a6c3659ffbeb56a56f3abbdfd0d508f7a3fc` |
| `results/magi_hg/p0g_optimizer_audit_score.json` | P0-G 汇总 | `3746b671ceda8b3b7679a07f1fbfa753e4fc2d43bba78a1cca63523522220772` |
| `results/magi_hg/p0g_optimizer_audit_validation.json` | P0-G 验证 | `ea6de6cbdc39a63c6db3df0801315c6be480d3414704926a90ae72f047007029` |
| `results/magi_hg/p0d_quadrature_tail_audit_score.json` | P0-D 汇总 | `4d88a4da99d2f2ce48c5772952102241f669f0b937e55ae42189ca33d25c1e36` |
| `results/magi_hg/p0d_quadrature_tail_audit_validation.json` | P0-D 验证 | `d3db6c75a5746fc33820896b781f3ba4cd0dd65c787f48b1cc6c4019dde6d230` |
| `results/magi_hg/p0e_emission_ablation_sim.json` | P0-E 仿真归档 | `968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4` |
| `results/magi_hg/p0e_emission_ablation_score.json` | P0-E 汇总 | `a3a216b44a66ee8e55870a3dc2f132449f4a7f36aaa825ef457bcc9f0b9e0100` |
| `results/magi_hg/p0e_emission_ablation_validation.json` | P0-E 验证 | `1bd94a7d9cf7578b23cfba3a05b865870f1df283f4e30dc20bb3b52a7d9176db` |
| `results/magi_hg/p0f_multimetric_gate_score.json` | P0-F 汇总 | `b29a0a44a29d8d2b8cf12851058251b53fe077b50de73378a2f56fa5c8da9a62` |
| `results/magi_hg/p0f_multimetric_gate_validation.json` | P0-F 验证 | `9e07643f5f5fc941bde15bbdd30d1e032a13ca32a80970243a9275cc1a39a52` |

P0-G/D/E 的 cells SHA-256：

| 阶段 | cell | SHA-256 |
|---|---|---|
| P0-G | `sim_d1_p0g_optimizer_audit_cell.json` | `6b2b825e9c3081fd5f96d1222f67293645e5a0c59794fe2c9a1d8a8e7552516a` |
| P0-G | `sim_d2_p0g_optimizer_audit_cell.json` | `81fe110233032f348b19bd4a579e037e7ea03656a2cbbfe3b64040aec23199ae` |
| P0-G | `sim_d4_p0g_optimizer_audit_cell.json` | `cdd2da757e1875001faf1b246738199eae1d06d15dd987bb8b0e30578c046157` |
| P0-G | `degenerate_d1_fit_k2_p0g_optimizer_audit_cell.json` | `7b2098b405940b5f04f11a35cbb2b101701255456cc41b3d0c9419170d47a3be` |
| P0-D | `CSH_ZAD_029_p0d_quadrature_tail_audit_cell.json` | `1ad96b3deb7e35a8adf40ab71f803aa9c1c66a093315fb22635b5da54b63fb4b` |
| P0-D | `KS094_p0d_quadrature_tail_audit_cell.json` | `b6ecf00006005bde419602976dfc7d9250a4b25ac3500571ea85a5d04453376b` |
| P0-D | `UCLA034_p0d_quadrature_tail_audit_cell.json` | `7d06a1bf09570e6a20955dabad230e97f864baa24abb962e91e93464e748f1ff` |
| P0-D | `ZFM-02373_p0d_quadrature_tail_audit_cell.json` | `41a9d63ed1c75f3df582ea89f0072c78bbd22c9358d80ae24b098c5d8b8dc672` |
| P0-D | `ZM_2240_p0d_quadrature_tail_audit_cell.json` | `ec943c41179234346ba2824165a381572c666ffefef1941e0b07e50177b40df4` |
| P0-D | `ZM_2241_p0d_quadrature_tail_audit_cell.json` | `f436e50db18e9d31723b1d9caa1e2e7e1fbb3f407a2f860ef4e251e4339e214f` |
| P0-E | `CSH_ZAD_029_p0e_emission_ablation_cell.json` | `5cc70f50e97bf3df6eea9c82249e13bdfcc124e398da43a370c40554e2eee45d` |
| P0-E | `KS094_p0e_emission_ablation_cell.json` | `6c0e53b7f33f6efd38cfe82c7da9db0ee75c6ad3830f949fa382003ca71cf806` |
| P0-E | `UCLA034_p0e_emission_ablation_cell.json` | `f21266c6230a4860a485455eceaf79b1f7f334501ce7d16ea8012c5098dbf603` |
| P0-E | `ZFM-02373_p0e_emission_ablation_cell.json` | `4e0166db5032d32b55940d9342a164dcc7718a023aa75c119b62f705ba4a61ec` |
| P0-E | `ZM_2240_p0e_emission_ablation_cell.json` | `3a56b70727c355f8e77cb4d66afeaa48488e92ead371dc0df4e45f36ce2df7b8` |
| P0-E | `ZM_2241_p0e_emission_ablation_cell.json` | `559422307f146aa6fd33f32f3ea21e6e1720a1b09ef1a629b06ba7f38e0bd237` |

### 0.1 执行、验证与结论总览

| 阶段 | verdict | `all_gates` / 门向量 | 结构/一致性验证 | 关键边界 |
|---|---|---|---|---|
| **P0-G** | **PASS** | 8/8 门 `true`（无顶层 `all_gates` 键） | `p0g_optimizer_audit_validation.json`：11/11 checks `true`、`pass=true` | 优化器审计通过；不是模型 promotion |
| **P0-D** | **FAIL** | `false` | `p0d_quadrature_tail_audit_validation.json`：12/12 checks `true`、`pass=true` | validation 只验证结构/SHA/有限性/门向量重算，不要求 verdict=PASS |
| **P0-E** | **PASS** | `true` | `p0e_emission_ablation_validation.json`：26/26 checks `true`、`pass=true` | 实现一致性验证通过；不是性能 promotion；真实拟合均未收敛 |
| **P0-F** | **FAIL** | `false` | `p0f_multimetric_gate_validation.json`：23/23 checks `true`、`pass=true` | 全部候选 `all_pass=false`，`accepted_candidates=[]` |

所有阶段均满足：`scored=false`、`promotion="none"`；协议检查与设计引用检查通过；未新增 P0-A 随机种子；未扩大潜态维数（`k=4`）；真实 6 鼠 P1 联合漂移拟合保持 HOLD：`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`。同一批 6 鼠不同端点/维度的比较不构成独立队列复现，也不声称外部验证或新实验室复现。

### 0.2 P0-A 勘误与口径边界

本报告及 P0-E/P0-F 严格沿用 P0-A 勘误：

- P0-A 原报告中 `std_resid_sq>1` 的计数正确为 **10/12**，不是 12/12；CSH_ZAD_029 的 `h4=0.8085`、`h8=0.8210` 并未超过 1。
- 标准化残差平方期望满足：
  $$E\left[\frac{(Y-\mu_q)^2}{V_q}\right]=\frac{V_*+(\mu_*-\mu_q)^2}{V_q}.$$
  因此单独以 `std_resid_sq>1` 判定方差失败不成立；P0-F 的 `S-CAL` 只分别报告标准化残差与均值偏差，不设置单一 `std_resid_sq>1` 阈值。
- P0-A 的积分解码器在 CSH_ZAD_029 上出现方差爆炸，不可作为 plugin 解码器的替代；`phi` 截断 `0.995` 只是近单位根代理，不等于精确单位根处理。既有 P0-A 报告与勘误均保留只读，不覆盖原报告，也不把既有 `0.20` 改为 `0.201`。

## 1. P0-G｜Laplace-EM 优化器专项审计（PASS）

### 1.1 门与总体读数

P0-G 在仿真 `d=1/2/4` 与 `d=1` 真值拟合 `k=2` 退化子空间上比较冻结 `m6.fit_plds` 与新增显式接受/回退包装器（相同 Laplace 目标，alpha 回退，禁止把负增量判为收敛，保留历史最高接受参数）。

- 门向量全部 `true`：`G-ALL / G-AUDIT / G-CONV / G-DATA / G-FINITE / G-GRAD / G-MONO / G-PROTO`。
- `verdict=PASS`；`max_reproduction_diff=0.0`；有限差分梯度检查 `grad_check_count=145` 且通过。
- `accepted_backtracked_steps=3`（三个仿真维度各 1 次回退步）。
- `m6_negative_convergence_count=0`、`m6_negative_convergence=[]`：未发现 `m6.fit_plds` 在负的 `ll` 增量下因 `abs` 判据提前 `converged=true` 的案例；但 `m6` 在三个仿真上均未在 30 步内收敛，`converged=false`、`converged_on_negative_delta=false`。
- `degenerate_activation_any=true`：退化子空间中，仅“新增维度 `1e-3` 扰动”变体激活新增维度；“零列且解耦”变体保持不激活。该字段是诊断记录，不是要求某优化结果发生的门。

### 1.2 仿真：m6 与包装器对比

| 仿真 | `m6` 迭代/最后 `ll` | 包装器迭代/最终目标 | 包装器 `converged` | 包装器较 m6 改善 | 回退/线搜索 |
|---|---:|---:|---|---:|---|
| `sim_d1` | 30 / `-4905.220835185071` | 4 / `-4901.160940441886` | `true` | `+4.059894743185396` | alpha `[1,1,1,0.125]`，1 次回退 |
| `sim_d2` | 30 / `-4936.712663872011` | 5 / `-4933.220680290730` | `false` | `+3.491983581280692` | alpha 末步 `0.0`，`line_search_exhausted=true`，1 次回退 |
| `sim_d4` | 30 / `-5101.267651892659` | 13 / `-5099.1548991350155` | `false` | `+2.112752757643648` | 13 步中末尾回退耗尽，1 次回退 |

三仿真 `truth_spectral_radius=0.6`，`wrapper_improves_over_m6` 均为正；包装器仅 `sim_d1` 满足收敛判据，`sim_d2/sim_d4` 仍为 `converged=false`，报告不将其表述为已收敛。

### 1.3 退化子空间诊断

| 退化变体 | 新增维激活 | `initial_new_dim_norm` | `final_A_cross_abs` | `final_C_new_col_l2` | `final_C_new_col_max_abs` | `final_Q_new_diag` | `final_Q_offdiag` | `m6` 最终目标 | 包装器最终目标 | 包装器迭代/回退 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `d=1` 真值，新增维 `1e-3` 扰动 | `true` | `0.001` | `0.9942375776414236` | `100.00224106932887` | `48.17651203084874` | `3.960251321732275e-06` | `0.0009968353466496681` | `-4879.304218000964` | `-4878.491925146886` | 1 / 1 |
| `d=1` 真值，新增维零列解耦 | `false` | `0.0` | `0.0` | `0.0` | `0.0` | `2.429259939345954e-06` | `0.0` | `-4869.975903216399` | `-4867.9021291004565` | 4 / 1 |

结论：P0-G 证明接受/回退包装器在测试目标上避免了无下降线搜索导致的错误接受、提高了最终目标，并记录了退化子空间激活行为；但 `sim_d2/sim_d4` 包装器仍未收敛，因此 P0-G 的 PASS 仅表示优化器审计与门检查通过，不等于后续真实面板拟合已收敛。

## 2. P0-D｜确定性一维概率积分与尾部审计（FAIL）

### 2.1 口径、数据与门

P0-D 只读加载 6 鼠 P1 冻结协议/计数与 P0-B archived `params`/NLL，不修改任何旧归档。对单神经元边际 PMF

$$
q(y\mid m_{\log},v)=\int \mathrm{Pois}\!\left(y;\Delta e^\eta\right)\mathcal N(\eta;m_{\log},v)\,d\eta
$$

使用 Gauss–Hermite 阶数 `16→32→64→128→256` 自适应加密，冻结阈值：log-prob 收敛 `1e-6`、Poisson 上尾 $P(Y\ge k\mid\eta)$ 收敛 `1e-6`、独立 `scipy.integrate.quad` 交叉校验 `1e-7`、D 归档一致性 `5e-3`、解析矩相对误差 `1e-7`、均值保持 `1e-8`。统一 S0–S4 口径：S0 为 `Pois(μ)`；S1 为均值匹配负二项；S2 为上述积分 PMF；S3 为训练窗按探针选择 `s` 后均值保持的 $m'_{\log}=m_{\log}-\tfrac12(s-1)v,\ v'=sv$；S4 与 S3 相同评分；S4_uncal 与 S2 相同。S0/S1 为精确闭式，不依赖 GH 节点。

门向量：

| 门 | 结果 | 说明 |
|---|---|---|
| `G-PROTO` | `true` | 协议、设计引用、字段与阈值检查通过 |
| `G-DATA` | `true` | 6 鼠数据、窗口、探针与旧归档读取一致 |
| `G-QUAD` | **`false`** | GH 加密未在预注册最大阶数 256 内全部满足 `1e-6` |
| `G-QUAD-XCHECK` | **`false`** | 独立 `quad` 交叉校验 `1e-7` 未全部通过 |
| `G-TAIL` | **`false`** | 尾部概率 GH 收敛 `1e-6` 未全部通过 |
| `G-MOMENT` | `true` | 解析矩相对误差最大 `8.123469843393132e-15` |
| `G-MEANP` | `true` | S3 均值保持最大绝对差 `1.0658141036401503e-14`，最大相对差 `1.6879125838646751e-15` |
| `G-ARCHIVE` | **`false`** | 4/6 动物归档 NLL 差超过 `5e-3` |
| `G-REPRO` | `true` | S3 选择 6/6 与旧归档一致；decoder 最大差 `1.593130605215265e-08`；`decoder_pass=true`、`s3_pass=true` |
| `G-FIN` | `true` | 6/6 `all_finite=true`，有限性检查通过 |

`verdict=FAIL`、`all_gates=false`；汇总摘要：`gh_all_converged=false`、`tail_all_converged_valid=false`、`archive_max_abs_diff=0.013591499241507154`、`quad_crosscheck_max_abs_diff=0.022520829521579522`、`s3_all_match=true`、`s3_selected_match_count=6`。优先审计动物为 `CSH_ZAD_029` 与 `KS094`。

### 2.2 队列平均 NLL：自适应积分与 P0-B 归档

**Adapted（新积分器）队列平均 NLL：**

| 臂 | all | h4 | h8 |
|---|---:|---:|---:|
| S0 | 1.816244336 | 1.880571288 | 1.897573987 |
| S1 | 1.511012207 | 1.541664610 | 1.561099623 |
| S2 | 1.478102532 | 1.507042867 | 1.509986244 |
| S3 = S4 | 1.429040227 | 1.452857564 | 1.465027828 |
| S4_uncal = S2 | 1.478102532 | 1.507042867 | 1.509986244 |

**Archive（旧 P0-B 归档）队列平均 NLL：**

| 臂 | all | h4 | h8 |
|---|---:|---:|---:|
| S0 | 1.816244336 | 1.880571288 | 1.897573987 |
| S1 | 1.511012207 | 1.541664610 | 1.561099623 |
| S2 | 1.483848510 | 1.511377404 | 1.516418357 |
| S3 = S4 | 1.429039026 | 1.452857545 | 1.465031709 |
| S4_uncal | 1.478102864 | 1.507042881 | 1.509987911 |

**平均对比差值：**

| 口径 | S0−S1 | S0−S2 | S1−S2 | S2−S3 |
|---|---:|---:|---:|---:|
| all | 0.305232129 | 0.338141804 | 0.032909675 | 0.049062305 |
| h4 | 0.338906678 | 0.373528422 | 0.034621743 | 0.054185303 |
| h8 | 0.336474364 | 0.387587743 | 0.051113379 | 0.044958415 |

从上表可见，Adapted 口径下队列平均 NLL 仍呈 `S0 > S1 > S2 > S3 = S4` 的排序；但该排序**不是**通过数值精度验收的依据。P0-D 的冻结门要求 GH/独立 quad/归档一致性全部满足，实际未满足，因此不能据排序宣称 NLL 优势已在自适应积分下得到认证。

### 2.3 逐动物 NLL 与数值审计

**Adapted 全探针 NLL 与归档最大差：**

| 动物 | S0 | S1 | S2 | S3 = S4 | 归档 `max_abs_diff`（≤`5e-3`） |
|---|---:|---:|---:|---:|---:|
| `CSH_ZAD_029` | 2.0352053543 | 1.6311201319 | 1.4360783292 | 1.4189568930 | `0.009463969` **FAIL** |
| `KS094` | 1.2692089812 | 1.1167594216 | 1.1120063715 | 1.0873800603 | `0.004276477` pass |
| `UCLA034` | 2.1938444854 | 2.0496240450 | 2.0490961482 | 1.9678550106 | `0.011919706` **FAIL** |
| `ZFM-02373` | 1.3675465088 | 1.1985592181 | 1.1834733060 | 1.1467952940 | `0.010019545` **FAIL** |
| `ZM_2240` | 1.7389792710 | 1.5177618011 | 1.5175076734 | 1.4221045708 | `0.002930651` pass |
| `ZM_2241` | 2.2926814179 | 1.5522486264 | 1.5704533637 | 1.5311495322 | `0.013591499` **FAIL** |

**GH 与独立 quad 数值审计（S2 及跨臂最大值）：**

| 动物 | quad 最大 log-prob 差（跨 S2/S3/S4/S4_uncal） | quad 最大 tail 差（跨臂） | GH S2 `logprob_max_refine_diff` | GH S2 `tail_max_refine_diff` | GH S2 log-prob/tail 收敛 | S2 quad 通过 |
|---|---:|---:|---:|---:|---|---|
| `CSH_ZAD_029` | `0.005433204` | `0.001651398` | `0.07557062851792473` | `0.004619302226534616` | `false / false` | `false` |
| `KS094` | `2.608184e-06` | `3.560748e-04` | `7.820662e-06` | `9.033893e-04` | `false / false` | `false` |
| `UCLA034` | `4.609713e-07` | `1.550836e-05` | `2.791447e-10` | `4.076062e-07` | `true / true` | `true`（仅 S2/S4_uncal；S3/S4 失败） |
| `ZFM-02373` | `1.226091e-06` | `5.137581e-05` | `3.794333e-04` | `1.958971e-04` | `false / false` | `false` |
| `ZM_2240` | `5.914957e-06` | `1.523377e-05` | `8.417615e-09` | `3.125066e-07` | `true / true` | `true`（仅 S2/S4_uncal；S3/S4 失败） |
| `ZM_2241` | `0.022520830` | `2.886350e-04` | `5.159728e-03` | `1.007249e-05` | `false / false` | `false` |

补充事实：

- 所有 6 鼠的 `gh_pass=false`、`tail_pass=false` 均成立：`S3/S4` 的 GH log-prob 与 tail 在 6/6 动物均未收敛；`S2/S4_uncal` 仅在 `UCLA034` 和 `ZM_2240` 收敛，在 `CSH_ZAD_029`、`KS094`、`ZFM-02373`、`ZM_2241` 未收敛。
- 独立 `quad` 交叉校验中，`S3/S4` 在 6/6 动物均超过 `1e-7`；`S2` 仅 `UCLA034`、`ZM_2240` 通过，其余 4 鼠失败。因此 `G-QUAD-XCHECK=false` 不是单一动物的偶发现象。
- `CSH_ZAD_029` 的 S2 自适应 GH 最高到 order `256` 仍未收敛：`logprob_max_refine_diff=0.07557062851792473`、`tail_max_refine_diff=0.004619302226534616`；有 396 个 log-prob 点、9444 个 tail 点超过 `1e-6`。例如点 `idx 4604`（`lm=-0.3919656330137776`、`v=4.032373610411584`、`y=19.0`）：GH256 `-5.904481875004992`，`scipy.integrate.quad` `-5.907683701070297`，仍差约 `0.0032018`。这是积分器在冻结最大阶数下的真实精度不足，不是数据加载或门重算错误。
- `G-ARCHIVE`：归档最大差超过 `5e-3` 的为 `CSH_ZAD_029`（`h8` 差 `0.009463969`）、`ZFM-02373`（最大 `0.010019545`）、`UCLA034`（最大 `0.011919706`）、`ZM_2241`（最大 `0.013591499`）；仅 `KS094`、`ZM_2240` 在归档一致性上通过。
- S3 每探针 `s` 选择与旧归档在 6/6 动物全部一致（`s3_all_match=true`、`s3_selected_match_count=6`）；decoder 复现最大差 `1.593130605215265e-08` 且 `decoder_pass=true`。解析矩与均值保持检查通过（见 §2.1），说明失败集中在 GH 数值收敛、尾部与独立 quad/归档一致性，而非解析矩恒等式或旧归档读取。

**Poisson 尾部实现约定披露**：P0-D 冻结归档的尾部辅助函数采用 `gammaincc(k, lam)=P(Y<=k-1)` 低尾约定；设计公式的 Poisson 生存函数为 `gammainc(k, lam)=P(Y>=k)` 上尾。依据本轮只读边界，P0-D 冻结归档未修改、未重跑，仍按原归档报告 `FAIL`；P0-E 已采用上尾 `gammainc(thr, lam)=P(Y>=thr)` 口径，P0-F 只消费 P0-E cells（详见 §4 与 §5 披露）。该披露不改变 P0-D 的冻结判定，也不将 P0-D 重新解释为通过。

**P0-D 结论**：在预注册最大 GH 阶数 256 与冻结阈值下，P0-D 的确定性积分/尾部精度门、独立 quad 交叉校验门和 4/6 动物归档一致性门未通过，`verdict=FAIL`。不修改阈值、不替换积分方法、不重跑旧归档；不能把排序看似保留当作精度认证。既有 P0-B 归档与 P0-D 新归档均保持只读。

## 3. P0-E｜发射函数替换消融 E0–E4（PASS：实现一致性验证）

### 3.1 模型、几何与验证门

真实面板：6 鼠开发队列，`k=4`、`dt=0.25`；`fit_bins=440`（12 探针列拟合）、`eval_bins=280`、`origins=480..668 step 4`、`horizon=8`；所有模型同数据、同评价窗、同 PIT 种子前缀。

| 模型 | 发射/正则定义 |
|---|---|
| **E0** | Exp-Poisson LDS：$\lambda=\Delta\exp(\eta)$ |
| **E1** | Softplus-Poisson LDS：$\lambda=\Delta\,\mathrm{softplus}(\eta)$，大正 `η` 时近似 $\eta$ |
| **E2** | Bounded-rate Poisson LDS：$\lambda=\Delta L_{\max}\sigma(\eta)$，`L_max=500 spikes/s`（每 `0.25 s` 上限 125 counts） |
| **E3** | Softplus-NB LDS：Softplus 均值 + 在训练窗估计并固定的逐探针离散度 $r_i$ |
| **E4** | Exp-LDS + `C` 的 M-step 方差投影正则：$-0.5\lambda_{\mathrm{reg}}\sum_i c_i^\top P_\infty c_i$，$P_\infty$ 为 $(A,Q)$ 的离散 Lyapunov 解；$\lambda_{\mathrm{reg}}$ 由仿真阶段从 `(0.01,0.1,1.0,10.0)` 选定 |

仿真阶段（两类面板：Exp-Poisson 真值与 Softplus-Poisson 真值，`k=2,n=8,T=320`；固定种子）先验证实现与梯度/单调性并选定 E4 正则：

- 有限差分梯度：`engine=central_finite_difference`、`eps=1e-6`、`rel_tol=1e-4`、`check_count=104`、`max_rel_diff=1.204415389186031e-06`、`all_finite=true`、`all_pass=true`。
- 仿真单调性：`all_finite=true`、`all_monotone=true`、`max_rejected_abs_delta=0.0`、`min_accepted_delta=0.0`、`monotone_tol=1e-9`、`violations=[]`。
- 仿真确定性复现：16 条记录，`max_abs_diff=0.0`、`all_pass=true`。
- E4 正则选择规则：最大化两类仿真面板平均带惩罚广义目标；平坦时取最小正则。实际排序如下，选中 `λ_reg=0.01`：

| `λ_reg` | 平均目标 | Exp 面板目标 | Softplus 面板目标 |
|---:|---:|---:|---:|
| **0.01** | **`-3688.955927811702`** | `-1583.3313850060824` | `-5794.580470617322` |
| 0.1 | `-3689.03968402038` | `-1583.4422470472043` | `-5794.637120993555` |
| 1.0 | `-3689.8658977759565` | `-1584.5281707960291` | `-5795.2036247558835` |
| 10.0 | `-3696.438361842438` | `-1592.008061305703` | `-5800.868662379174` |

6 个真实 panel cell 均记录 `e4_reg_selected=0.01`，均引用同一冻结仿真归档 SHA-256 `968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4`；P0-E 仿真与 6 个 cell 均未重跑。

真实面板门向量全部 `true`：`G-CAUSAL / G-DATA / G-FIN / G-FIT-FINITE / G-MONO / G-PROTO / G-REPRO / G-SIM-GRAD / G-SIM-MONO`。`verdict=PASS`、`all_gates=true`；`repro_max_abs_diff=0.0`；6/6 cell 的 `all_models_finite=true`、`causal_all=true`、`fit_input_causal=true`、`fit_monotone_all=true`、`repro_all=true`、`p0e_protocol_pass=true`（cell 的数值型 `checks` 字段也均为有限值）。`p0e_emission_ablation_validation.json` 26/26 checks `true`、`pass=true`。

### 3.2 真实拟合收敛诊断（必须披露）

所有 30 个真实拟合（6 鼠 × 5 模型）均记录 `converged=false`，但所有 `G-FIT-FINITE` 与 `G-MONO` 通过；`fit_cfg` 为冻结配置（`max_iterations=35`、`rel_tol=1e-8`、`spectral_cap=0.995`、`ridge=1e-6`、`m_inner=25`、`m_tol=1e-8`、`alpha_max_halvings=12`）。逐拟合历史显示每个拟合均在若干接受步之后出现恰好 1 个被拒绝的末步并终止（迭代次数 `2–13`，远小于 `max_iterations=35`），即停止原因是最后一步线搜索/接受判据未通过，而非达到最大迭代数；每个拟合接受步数为 `迭代次数−1`、拒绝步数为 `1`。

| 动物 | E0 | E1 | E2 | E3 | E4 |
|---|---:|---:|---:|---:|---:|
| `ZM_2240` | 3 | 5 | 5 | 4 | 3 |
| `ZFM-02373` | 7 | 4 | 6 | 2 | 7 |
| `UCLA034` | 7 | 13 | 7 | 3 | 7 |
| `ZM_2241` | 10 | 8 | 9 | 4 | 10 |
| `CSH_ZAD_029` | 4 | 5 | 4 | 5 | 4 |
| `KS094` | 4 | 7 | 5 | 2 | 4 |

因此：P0-E 的 PASS 只表示实现、有限性、单调接受、因果性、复现性与协议检查通过；**不得表述为 30 个真实拟合均已数值收敛**，也不得据此声称模型性能 promotion。P0-F 的所有候选门均建立在上述未收敛但有限/单调的 P0-E 拟合结果上，作为预注册诊断仍有意义，但不能升级为模型晋级。

### 3.3 逐动物 NLL（真实面板，all 评价窗）

| 动物 | E0 | E1 | E2 | E3 | E4 |
|---|---:|---:|---:|---:|---:|
| `ZM_2240` | 1.427050 | 1.408048 | 1.410452 | 1.397495 | 1.427041 |
| `ZFM-02373` | 1.224479 | 1.149270 | 1.175537 | 1.142377 | 1.224391 |
| `UCLA034` | 1.894884 | 1.948450 | 1.877153 | 1.961916 | 1.894871 |
| `ZM_2241` | 1.453888 | 1.425535 | 1.430775 | 1.444791 | 1.453682 |
| `CSH_ZAD_029` | 1.461873 | 1.427248 | 1.462382 | 1.463453 | 1.461778 |
| `KS094` | 1.101332 | 1.089498 | 1.102427 | 1.068410 | 1.101304 |

### 3.4 队列中位数与尾部最大值

下表除注明外均为 6 鼠中位数（full precision 见 `p0e_emission_ablation_score.json` 的 `cohort`）：

| 指标 | E0 | E1 | E2 | E3 | E4 |
|---|---:|---:|---:|---:|---:|
| `nll` 中位数 | 1.440469 | 1.416791 | 1.420613 | 1.421143 | 1.440362 |
| `tail_mae` 中位数 | 0.009049 | 0.002816 | 0.010589 | 0.005541 | 0.009023 |
| `tail_max_abs` 中位数 | 0.088968 | 0.121557 | 0.152936 | 0.113354 | 0.088939 |
| `tail_max_abs` 队列最大（各动物最大值） | 0.308283 | 0.387793 | 0.202840 | 0.390726 | 0.308347 |
| `cond_var_abs_err` 中位数 | 42042139.412 | 1.595 | 17.941 | 2.636 | 35708098.141 |
| `cond_var_rel_err` 中位数 | 593774160.549 | 3617.047 | 4907.111 | 2187.981 | 529647621.712 |
| `free_fano_abs_err` 中位数 | 109.211 | 0.978 | 10.319 | 0.843 | 610.160 |
| `free_mean_rel_err` 中位数 | 4.650 | 0.729 | 1.638 | 0.612 | 8.199 |
| `pit_mean` 中位数 | 0.514582 | 0.473447 | 0.491911 | 0.505180 | 0.514574 |
| `pit_var` 中位数 | 0.072660 | 0.074226 | 0.070884 | 0.075420 | 0.072662 |

P0-E 主要事实：

- **E1** 给出最低队列中位 NLL（`1.416791`）与最低中位 `tail_mae`（`0.002816`），并把中位条件方差绝对误差从 E0 的 `42042139.412` 降至 `1.595`、自由生成 Fano 绝对误差中位数从 `109.211` 降至 `0.978`；但 `tail_max_abs` 队列最大 `0.387793 > 0.10`，且自由生成均值相对误差中位数 `0.729379 > 0.25`。
- **E3** 的 NLL 中位数为 `1.421143`、Fano 绝对误差中位数 `0.843`、条件方差绝对误差中位数 `2.636`，但 `tail_max_abs` 队列最大 `0.390726 > 0.10`，自由均值相对误差中位数 `0.612359 > 0.25`。
- **E2** 的 NLL 中位数 `1.420613`，但 `tail_max_abs` 队列最大 `0.202840 > 0.10`、Fano 绝对误差中位数 `10.319 > 10.0`、自由均值相对误差中位数 `1.638057 > 0.25`。
- **E4（`λ_reg=0.01`）** 几乎没有改变 E0 的边际/自由生成表现：NLL 中位数 `1.440362`（仅比 E0 低 `0.000107`），`cond_var_abs_err` 中位数 `35708098.141`、Fano 绝对误差中位数 `610.160`（高于 E0 的 2 倍与硬上限 `10.0`）、自由均值相对误差中位数 `8.199201`（高于 E0+`0.05` 与硬上限 `0.25`）；`tail_max_abs` 队列最大 `0.308347 > 0.10`。
- **E0 基线** 的中位 NLL 最高（`1.440469`），且条件方差/Fano 误差数量级最大；E1/E3 明显改善方差与 Fano，但仍未满足尾部/自由均值门。上述结论不引入加权总分，下一节按冻结的多目标门逐项判定。

**P0-E 结论**：实现一致性验证 `verdict=PASS`；6/6 真实 panel cells 与仿真归档 SHA 一致、E4 正则已冻结为 `0.01`、所有门通过。此 PASS 不表示 E1/E3 或任何候选已通过性能晋级门，也不表示真实拟合已收敛；性能晋级判定由 P0-F 独立给出。

## 4. P0-F｜多目标概率验收门（FAIL）

### 4.1 输入、冻结阈值与门

P0-F 只读消费 P0-E cells/score（不重跑拟合），同一动物、同一探针对比 E0 与 E1–E4；输入 P0-E score SHA-256 `a3a216b44a66ee8e55870a3dc2f132449f4a7f36aaa825ef457bcc9f0b9e0100`。阈值全部来自冻结协议，未事后调整；`nll_strict_improvement_tolerance=1e-12`。

| 门 | 预注册阈值（对 E0，6 鼠） |
|---|---|
| `S-NLL` | 队列中位 NLL ≤ E0 + `0.02`，且严格改善动物数 `≥4/6` |
| `S-TAIL` | 队列中位 `tail_mae` ≤ E0 + `0.01`，且最大尾部绝对概率误差 ≤ `0.10` |
| `S-VAR` | 自由生成 Fano 绝对误差中位数 ≤ `2.0 × E0` 且 ≤ `10.0`；条件方差相对误差中位数 ≤ E0 + `0.25` |
| `S-MEAN` | 自由生成均值相对误差中位数 ≤ E0 + `0.05` 且 ≤ `0.25` |
| `S-PIT` | PIT 均值中位数 ∈ `[0.40, 0.60]`，PIT 方差中位数 ≥ `0.05` |
| `S-CAL` | 仅分别报告标准化残差与均值偏差诊断；不设单一 `std_resid_sq>1` 阈值（遵循 P0-A errata） |

P0-F 门向量：`G-DATA=true`、`G-FIN=true`、`G-METRIC=true`、`G-PARETO=true`、`G-PROTO=true`、`G-REPRO=true`、**`G-GATE=false`**；`verdict=FAIL`、`all_gates=false`、`accepted_candidates=[]`。`cohort_recompute_max_abs_diff=0.0`、`metric_checks` 完整（30 条记录、6 动物、5 模型、全部有限）；`p0f_multimetric_gate_validation.json` 23/23 checks `true`、`pass=true`（只验证结构、SHA、有限性、门向量与复现一致，不改变 `verdict=FAIL`）。

### 4.2 候选门通过向量与失败原因

| 候选 | `S-NLL` | `S-TAIL` | `S-VAR` | `S-MEAN` | `S-PIT` | `S-CAL` | `all_pass` | 失败门与冻结原因 |
|---|---|---|---|---|---|---|---|---:|---|
| **E1** | ✅ | ❌ | ✅ | ❌ | ✅ | ✅ | `false` | `S-TAIL`: `tail_max_abs=0.38779331 > 0.1`；`S-MEAN`: `free_mean_rel_err` 中位数 `0.729378748 > 0.25` |
| **E2** | ✅ | ❌ | ❌ | ❌ | ✅ | ✅ | `false` | `S-TAIL`: `tail_max_abs=0.202840413 > 0.1`；`S-VAR`: Fano 绝对误差中位数 `10.3185544 > 10.0`；`S-MEAN`: `1.63805652 > 0.25` |
| **E3** | ✅ | ❌ | ✅ | ❌ | ✅ | ✅ | `false` | `S-TAIL`: `tail_max_abs=0.390726235 > 0.1`；`S-MEAN`: `0.612358651 > 0.25` |
| **E4** | ✅ | ❌ | ❌ | ❌ | ✅ | ✅ | `false` | `S-TAIL`: `tail_max_abs=0.308346705 > 0.1`；`S-VAR`: Fano 中位数 `610.159757 > 2.0×109.211104` 且 `>10.0`；`S-MEAN`: `8.19920132 > 4.65034003+0.05` 且 `>0.25` |

候选关键数值与通过条件对照：

| 候选 | NLL 中位数 / 较 E0 差 / 严格改善动物数 | `tail_mae` 中位数 / E0 差 | `cond_var_rel_err` 中位数 | `free_fano_abs_err` 中位数（E0=`109.211104`） | `free_mean_rel_err` 中位数（E0=`4.650340`） | PIT 均值 / 方差 |
|---|---|---|---|---:|---:|---|
| **E1** | `1.416791104` / `-0.023678084` / `5/6`（通过） | `0.002815770` / `-0.006233504`（通过） | `3617.046599`（通过：≤`5.9377e8+0.25`） | `0.977596`（通过） | `0.729379`（**硬上限失败**） | `0.473447` / `0.074226`（通过） |
| **E2** | `1.420613376` / `-0.019855812` / `4/6`（通过） | `0.010588608` / `+0.001539333`（通过中位阈值） | `4907.111001`（通过） | `10.318554`（**>10.0 失败**） | `1.638057`（**硬上限失败**） | `0.491911` / `0.070884`（通过） |
| **E3** | `1.421143007` / `-0.019326181` / `4/6`（通过） | `0.005540564` / `-0.003508710`（通过） | `2187.981467`（通过） | `0.842920`（通过） | `0.612359`（**硬上限失败**） | `0.505180` / `0.075420`（通过） |
| **E4** | `1.440361829` / `-0.000107359` / `6/6`（通过） | `0.009023113` / `-0.000026162`（通过） | `529647621.712`（通过） | `610.159757`（**>2×E0 且 >10.0 失败**） | `8.199201`（**>E0+0.05 且 >0.25 失败**） | `0.514574` / `0.072662`（通过） |

所有候选均通过 `S-NLL`、`S-PIT`、`S-CAL`，且全部 4 个候选均失败 `S-TAIL` 与 `S-MEAN`；E2/E4 额外失败 `S-VAR`。特别注意：**E4 的 NLL 在 6/6 动物均“严格改善”且中位数差仅 `-0.000107`，但 Fano 与自由均值误差数量级恶化，被 `S-VAR`/`S-MEAN` 正确拦截**；E1/E3 的 NLL、条件方差和 Fano 明显优于 E0，但尾部最大绝对误差与自由均值相对误差仍触发硬门。没有候选达到全部六门，`accepted_candidates=[]`。

### 4.3 每动物 Pareto 非支配模型

P0-F 在五维上标记每动物非支配模型：`(NLL↓, tail_mae↓, |cond_var_err|↓, |free_fano_err|↓, free_mean_rel_err↓)`；不计算加权总分。协议轴 key 为 `abs_free_fano_err`，方向为 lower-better。设计文字写有 “free Fano error↑” 与协议绝对误差轴的表述歧义已在 `pareto.direction_disclosure` 披露：本门使用 `abs(free_fano_abs_err)` 的 lower-better 方向，同时保留 signed `free_fano_signed_err` 供核对；不据此修改阈值或加权。

| 动物 | 非支配模型 |
|---|---|
| `ZM_2240` | `['E3']` |
| `ZFM-02373` | `['E1', 'E3']` |
| `UCLA034` | `['E1', 'E2']` |
| `ZM_2241` | `['E1', 'E3']` |
| `CSH_ZAD_029` | `['E1']` |
| `KS094` | `['E3']` |

E0 在每动物均被非支配集排除（无动物将 E0 标为非支配）；E1 与 E3 各在 4/6 动物的非支配集中出现，但 Pareto 非支配只是同动物五维关系的标记，不等于通过 §4.2 的任一安全/非劣效门，更不等于 promotion。

**P0-F 结论**：`verdict=FAIL`、`all_gates=false`、`accepted_candidates=[]`；无任何候选通过预注册六门。失败来自冻结协议指标的硬边界（尾部最大绝对误差、自由均值相对误差、Fano 绝对值/相对恶化），不能通过改阈值、加权总分、将 NLL 单指标提升或忽略 E4 的 Fano/mean 恶化来掩盖。P0-F 的验证 `pass=true` 仅表示归档结构/SHA/门向量重算一致，不是性能通过。

## 5. 综合结论与边界

1. **P0-G（PASS）**：优化器接受/回退机制审计通过；包装器在 `sim_d1/d2/d4` 均提高最终目标并避免错误接受，但仅 `sim_d1` 收敛；退化子空间激活/零列解耦结果已精确记录。PASS 不代表所有拟合收敛。
2. **P0-D（FAIL）**：自适应 GH 到最大预注册阶数 256 仍未在 CSH 等动物及所有 S3/S4 上满足 `1e-6`；独立 quadrature 交叉校验与 4/6 动物 P0-B 归档一致性亦失败。解析矩（最大相对误差 `8.12e-15`）、均值保持（最大绝对差 `1.07e-14`、相对差 `1.69e-15`）、S3 选择和 decoder 复现通过。冻结归档未改、未重跑；Poisson 上尾实现差异已披露，P0-E/P0-F 使用修正后的上尾口径。排序看似保持不等于数值验收通过。
3. **P0-E（PASS， implementations only）**：仿真梯度、单调、复现与实现检查全部通过，E4 正则由仿真预注册选定 `0.01`；6 个真实 panel 的 30 个拟合全部有限、单调、可复现，但全部 `converged=false`（每个均在 1 次末步拒绝后终止），故只可称为“实现一致性验证通过”，不得称为模型拟合收敛或性能晋级。E1/E3 在中位 NLL、条件方差、Fano 上显著优于 E0，但尾部最大误差与自由均值相对误差仍超冻结门。
4. **P0-F（FAIL）**：无候选通过全部六门；`accepted_candidates=[]`、`scored=false`、`promotion="none"`。每动物非支配模型已报告；Pareto 方向披露与 signed Fano 已保留；未使用加权总分。
5. **只读与复现边界**：真实 6 鼠 P1 联合漂移拟合保持 HOLD（`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`）；P1 归档中 `T_IND_OU`/`T_SHARED_OU` 仍为 fail，`T_SHARED`/`T_SHARED_RW` 仍为 pass，`G-ALL=false`；本轮未新增 P0-A 随机种子、未扩大潜态维数、未修改 P0-A/B/C/P1 归档或 `results/magi_hg/*` 旧归档。P0-E/P0-F 使用同一批 6 鼠的不同端点/维度，不构成独立队列复现。所有阈值均为冻结协议预注册值，P0-D/P0-F 的 FAIL 为合法结果。

后续若要进行积分器或发射模型的进一步改进，必须在新设计/新协议下另行登记并保留本轮冻结产物；本轮不修改既有冻结设计、协议、报告或归档。
