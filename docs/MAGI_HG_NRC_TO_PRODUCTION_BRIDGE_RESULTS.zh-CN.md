# MAGI NRC-to-Production Bridge v1 结果报告

状态：Reference-to-Production Transfer Audit（B1–B4）已完成并写入新结果；本报告只新增文档，不改写任何旧 FAIL、旧协议、旧设计、旧冻结脚本、旧结果或旧报告。

- 分支：`exp/magi-v2-sync-objective`
- 提交基线：`3535ba41c437f9422ecc026fed2294f51f937334`
- 协议：`results/magi_hg/nrc_bridge_v1_protocol.json`（`magi_hg.nrc_bridge_v1.protocol.v1`）
- 日期：2026-12-19
- 证据形式：所有诊断均为同一 6 只小鼠（`UCLA034, ZFM-02373, ZM_2241, ZM_2240, CSH_ZAD_029, KS094`）的不同端点/条件分布审计；不是独立队列复制。
- 真实 6 只小鼠联合漂移拟合继续 **HOLD**：全部新 JSON 顶层固定 `scored=false`、`promotion="none"`、`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`；未启动 Phase 3A/3B/3C 或 `d=2` 参考推断。

## 0. 结论摘要

1. **冻结与只读边界**：Bridge 设计、协议、冻结脚本 SHA-256 与冻结时一致；旧 `EXPECTED_FROZEN` 27 项、`OLD_READONLY` 20 项、NRC v1 三项 SHA 全部复核通过；工作区只新增 Bridge 文件，旧文件未改。
2. **验证完整性**：8 个 score/validation JSON 全部带有合规字段、`all_finite=true`、`protocol_sha256`、`design_sha256`、`frozen_checks`；四个 validation 均 `validated=true`、`all_checks_pass=true`、`failures=[]`。
3. **门控如实报告**：B1 与 B3 全部门控为真；B2 的 `B2-GH=false`（GH order 1024 在困难点 tail 绝对误差超过 `1e-5`）；B4 的 `B4-MARGINAL=false`（S2 与旧 P0-B Monte Carlo 混合正态数值的差异超过 `5e-3` sanity 容差）。B2/B4 的 `all_gates_true=false` 是真实结果，不回写、不调阈值。
4. **旧状态保留**：旧 P0-D v2 6 只中 5 只 `FAIL`、`ZM_2240=PASS`；旧 P0-D v1 `verdict=FAIL`；旧 P0-O `verdict=FAIL`（`O-PROFILE=false`）；旧 P0-B validation `all_pass=true` 且分支结论 `shared_dependence_joint_not_supported` 保留；旧 P0-B score 顶层无 `verdict`/`gates` 字段。仓库搜索结果未定位到可独立核验的旧 R0-D 结果文件，本报告不编造其判定。
5. **边界结论**：B2 的困难点 GH1024 误差、B4 的 S2 Monte Carlo 数值差异、PIT 均匀性不能替代 joint/temporal 检查、B4 时间依赖与联合协方差诊断的结构性/数值性局限，均在下方显式披露；这些结果不授权 promotion，也不授权真实面板联合拟合。

## 1. 冻结标识、SHA 与只读检查

### 1.1 冻结文件 SHA-256

| 文件 | SHA-256 |
|---|---|
| `docs/MAGI_HG_NRC_TO_PRODUCTION_BRIDGE_DESIGN.zh-CN.md` | `e308b6c965626c067728427e01e138b95f606a343ed89626a013ba57ace56b1e` |
| `results/magi_hg/nrc_bridge_v1_protocol.json` | `09834e817324f207cb16deba19504b3b1cf2cd47830c45f874f5a11b5ecb3e88` |
| `scripts/magi_hg_nrc_bridge_v1_freeze_protocol.py` | `e07beee04e32bde5bb0092ee6518f312ac018891d8e3fbcc6336a42d189122f0` |

冻结后未修改设计与协议；上述 SHA 是协议和所有 validation 的固定核对值。

### 1.2 受保护 NRC v1 SHA 与旧冻结边界

- `results/magi_hg/nrc_v1_protocol.json`：`dfc42c73c5d08998927f65391340aa887031cf7c8c8a6081b12ac85df9180ce8`
- `docs/MAGI_HG_NUMERICAL_REFERENCE_CORE_V1_DESIGN.zh-CN.md`：`026aa8fd5e0fbbea16b639bed9600680b2b12f13a8eb1c866f8c60155e702760`
- `scripts/magi_hg_nrc_v1_freeze_protocol.py`：`d5caa04a05491e48fb51507e2566a4d485b6abe87cf5dca23fafe2e1f622ee49`

每个 score/validation 的 `frozen_checks` 均为 `all_ok=true`，其中：

- `frozen_count=27` 且 `frozen_all_ok=true`；
- `old_readonly_count=20` 且 `old_all_ok=true`；
- `nrc_v1_count=3` 且 `nrc_v1_all_ok=true`。

协议内只读输入（旧 P0-B/P0-D v2 cells 与 score/validation、P0-I/P0-O cells、旧协议、`p0klmnop_protocol.json`、UCLA034 E3_frozen P0-N cell 等）逐项匹配；`/tmp/magi_p0_counts_cache.npz` 只读 SHA-256 为 `66feca13407f5ebab9b45bf06b6e12aec0bcfca88680072a80030d8b536046d5`，B4 `data_checks.counts_cache_sha_ok=true`。

### 1.3 合规字段与执行边界

- 8 个 score/validation JSON 顶层均存在：`scored=false`、`promotion="none"`、`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`all_finite=true`、`protocol_sha256`、`design_sha256`、`frozen_checks`。
- 四个 validation 均写回 `validated=true`、`all_checks_pass=true`、`failures=[]`；B1/B3/B4 validation 另有 `all_checks_ok=true`；B2 validation 无 `all_checks_ok` 键，但 `all_checks_pass=true` 且无失败项。
- 未调用被禁止的旧函数作为 Bridge 实现：B2 不调用旧 `p0d_quadrature_tail_audit.py` 的 `_Quadvals`、`_quad_tail_scalar`、`_sb_tail`、`C.quadrature_tail_batch`；旧 `K.mixture_predictive_stable`、`K.stationary_moments_stable`、`K.poisson_tail_upper`、`K.nb_tail_upper` 未作为 B2 独立参考实现；B4 不调用旧 P0-B `_joint_metrics_for_arm`/`_arm_metrics_by_probe_horizon` 等指标函数，也不导入 `p0b_distribution_ablation` 或 `p1._corr_from_cov`。
- 未调用 `p0i._real_setup`、`p0hij_common.fit_slice_prep`、`p1.load_animal_counts`；观测从 `/tmp/magi_p0_counts_cache.npz` 经 `B.load_counts` 读取。
- 无静默 Hessian jitter、floor/clip 重解释或 Fisher/Exact 重贴标签。

## 2. 总体门控表

| 模块 | 门控（存储值） | `all_gates_true` | 说明 |
|---|---|---:|---|
| B1 | `B1-PROTO=true`、`B1-AD=true`、`B1-DIR=true`、`B1-OLD=true` | true | 全部通过；旧 P0-O FAIL 仅只读保留 |
| B2 | `B2-PROTO=true`、`B2-DATA=true`、`B2-REF=true`、`B2-GH=false`、`B2-MOMENT=true`、`B2-UNIT=true`、`B2-FINITE=true` | false | GH1024 在 CSH/KS 困难点 tail 超 `1e-5` |
| B3 | `B3-PROTO=true`、`B3-AD=true`、`B3-2x2=true`、`B3-NPD=true`、`B3-SOLVER=true`、`B3-FINITE=true` | true | 全部通过；非正定拒绝与坐标变更显式记录 |
| B4 | `B4-PROTO=true`、`B4-MARGINAL=false`、`B4-PIT=true`、`B4-RESID=true`、`B4-JOINT=true`、`B4-TEMPORAL=true`、`B4-FINITE=true` | false | S2 与旧 P0-B Monte Carlo 数值差异超 sanity 容差 |

validation 独立读回 score 与源 artifact 并复算：四个 validation 的 `score_sha256` 与对应 score 文件 SHA 一致；validation 的 `gates_recomputed` 与 score 的 `gates` 内容一致（B1/B3 明确记录 `gates_match_stored=true`，B2/B4 `failures=[]`，B4 明确存储 `gates_stored` 与 `gates_recomputed`）。

## 3. B1：ZM_2241 I0/I2 固定参数梯度复核

### 3.1 实现与证据

- 动物 `ZM_2241`，模型 `E1`（softplus/Poisson），`k=4,n=12,T=440,dt=0.25`；arms `I0,I2`。固定参数只读 P0-I cell，固定模式初值只读 P0-O `positions[arm]["strict_mode"]["z"]`；未重拟合参数。
- `Yfit` raw float64 SHA-256 为 `08aca694423773e3aaa5aa28fe04a97e15aacea83b05eb572a76aec42d204843`。
- Fisher-Laplace 与 Exact-Laplace 目标严格分离：
  - `F_fisher=logjoint(zhat_fisher,θ)-0.5*logdet(H_fisher(zhat_fisher,θ))+0.5*T*k*log(2π)`
  - `F_exact=logjoint(zhat_exact,θ)-0.5*logdet(H_exact(zhat_exact,θ))+0.5*T*k*log(2π)`
- 主门控隐式梯度使用 dense exact-Hessian `torch.linalg.slogdet` 的 autograd 导数加 `L.block_solve` 求 `H_exact^{-1}∂²θzℓ`；通过 `L.block_factor` 的 autograd 仅作单独诊断，不替代主计算。
- 方向检查：每个 arm 的 `A,C,Q,V0,b,mu0,full` 七方向全部 `feasible=true`；无 jitter/floor 静默修复。方向误差完整记录：I0 full 方向 old 对 Fisher FD 相对误差 `6.439255022353789e-06`、AD 对 Exact FD 相对误差 `5.331941971312216e-04`；I2 分别为 `2.973888757229611e-06` 与 `7.709230218816156e-08`。
- 旧 `p0i_laplace_direct.direct_obj_grad` 的 E-step Newton 以步长 `max|delta|<tol` 而非梯度范数停止，且最后半步不拒绝；旧模式 z/F/logdet 数值噪声在 B1 中显式披露，旧 P0-O 报告值与 FAIL 原样保留。

### 3.2 固定点目标与隐式项检查

| arm | 固定 Fisher `F` | 固定 Exact `F` | `F_exact-F_fisher` | 旧 direct `F` | 固定 Fisher 对旧参考 `F_ref` 差 |
|---|---:|---:|---:|---:|---:|
| I0 | -6798.432857135972 | -6768.7483484501745 | 29.684508685797482 | -6798.432857134822 | -1.1496013030409813e-09 |
| I2 | -6327.148186430166 | -6320.1735788424185 | 6.974607587747414 | -6327.148186427393 | -2.7712303563021123e-09 |

- 旧 direct `F` 对旧 P0-O 参考 `F_ref` 的差：I0 `0.0`，I2 `1.8189894035458565e-12`（旧参考自身记录值；固定严格模式重算差如上表）。
- AD implicit 对独立块 exact-Hessian 隐式项最大绝对差：I0 `1.2732925824820995e-11`，I2 `3.979039320256561e-13`（均满足 `≤1e-8`）。
- 单独块因子诊断的 logdet 梯度差（非门控）：I0 `7.478356394585717e-06`，I2 `6.415016002847551e-07`；B1 不把它当成主门控结果。
- strict z SHA 与 P0-O 给定 SHA 一致：I0 `4b92faf054cf968e8cc12be865e36f116ae4bc0bdcd4f267b51ce2b4fe5cc6b2`，I2 `14c5af879ee6bc36bea1f1330a56de385ebfbc5230392993c72df5d9c87acc82`。
- 边界只读审计：I0 `C_frob=142.41093369799606`，`A_sigma_max=0.9949999999999999`，`b_max=40.0`（`b_bound_count=1`）；I2 `C_frob=1.9999999999999987`，`A_sigma_max=0.9949988754903308`，`b_bound_count=0`。旧 P0-O 边界/floor 记录保留，无静默重解释。

### 3.3 旧 P0-O FAIL 保留

- 旧 `results/magi_hg/p0o_gradient_mode_audit_score.json` SHA `10854c10fde12bff3a57219a9b353ddd6b99f60a3e78b0e8df066afb59b874f0`，`verdict=FAIL`，`O-PROFILE=false`，其余 `O-BLOCK/O-BOUNDARY/O-DATA/O-FINITE/O-FIXEDZ/O-MODE/O-PROTO=true`。
- 旧 cell `results/magi_hg/p0o_gradient_mode_audit_cells/ZM_2241_p0o_gradient_mode_audit_cell.json` SHA `c20faaadbcafd8270c9c2020c362573bd7e877fa444a8bd72054bf333b1b9674`；B1 `unchanged_read_only=true`。

## 4. B2：P0-D 困难积分点独立复核

### 4.1 实现与门控

- 6 只小鼠重建与 P0-B 参数、counts cache 对齐；filter/decoder 重建独立完成（`B2-DATA=true`）。
- 困难点按冻结规则选择：在独立重建的 `(O=48,H=8,m=12)` S2/S3 网格上，用独立稳定 GH512/1024 计算，log-PMF 取 `argmax |lp1024-lp512|`，tail 取 5 阈值 `(10,20,50,100,200)` 中最大差再取全网格最大；tie 取最小展平索引 `((oi*8+hi)*12+ui)`，tail 再取最小阈值索引。
- 参考方法包含 mpmath `mp.dps=50`、全局 adaptive quadrature、mode-centered adaptive quadrature；GH orders `16..1024` 分开记录。`B2-REF=true`、`B2-MOMENT=true`、`B2-UNIT=true`、`B2-FINITE=true`。
- tail log 的 `-inf` 是概率下溢的显式哨兵（对应有效概率 `0.0`）；只有 NaN/+inf 作为无效，不写入非法 JSON 数值。`B2-PROTO=true`、`B2-DATA=true`。

### 4.2 各动物×arm 的 GH512 NLL 与旧对照

NLL 语义：`overall` 为全部 origin/horizon/probe 平均；`h4` 为单一 horizon index 3；`h8` 为单一 horizon index 7；`nll=-log(max(pmf,1e-300))`，floor `1e-300`。

| animal | arm | overall | h4 | h8 | 旧 P0-B overall | Bridge−旧P0-B overall | Bridge−旧P0-D adapted overall |
|---|---|---:|---:|---:|---:|---:|---:|
| UCLA034 | S2 | 2.04909614816533 | 2.10641931974133 | 2.06198213333432 | 2.05637380101338 | -0.007278 | 1.541e-13 |
| UCLA034 | S3 | 1.96785501049807 | 2.01191018016684 | 1.98503983383337 | 1.96785501038437 | 1.137e-10 | 0 |
| ZFM-02373 | S2 | 1.18347330573193 | 1.23743839213227 | 1.24401592521578 | 1.19349285126536 | -0.01002 | 0 |
| ZFM-02373 | S3 | 1.14679529361066 | 1.18785584926826 | 1.19948789721731 | 1.14679529361229 | -1.632e-12 | 0 |
| ZM_2241 | S2 | 1.57045336271417 | 1.56313436149473 | 1.55420921882726 | 1.57756409883358 | -0.007111 | 0 |
| ZM_2241 | S3 | 1.531138719399 | 1.5292524172891 | 1.52711920308813 | 1.53113894648047 | -2.270814687e-07 | -2.271823643e-07 |
| ZM_2240 | S2 | 1.51750767335806 | 1.51600018676233 | 1.5152104432538 | 1.52043832476029 | -0.002931 | 4.441e-16 |
| ZM_2240 | S3 | 1.4221045700536 | 1.41444088348981 | 1.4169747312265 | 1.42210457004828 | 5.316e-12 | 0 |
| CSH_ZAD_029 | S2 | 1.43608033415281 | 1.40717165644286 | 1.47380229726718 | 1.4393394357319 | -0.003259 | 9.873e-09 |
| CSH_ZAD_029 | S3 | 1.41896028382704 | 1.38767500106796 | 1.45924110987157 | 1.41896027509801 | 8.729e-09 | 1.602e-08 |
| KS094 | S2 | 1.1120063714825 | 1.21209336975789 | 1.21070743105741 | 1.1158825497441 | -0.003876 | -1.294e-11 |
| KS094 | S3 | 1.08738006064667 | 1.18601120982994 | 1.20232726840168 | 1.087380062068 | -1.421e-09 | 0 |

- Bridge S2 GH512 与旧 P0-B Monte Carlo mixture 的 overall 差为负（范围 `-0.01002` 到 `-0.002931`）；旧 P0-B S3 与 Bridge 的 overall 差最大 `2.270814687399536e-07`（ZM_2241）。
- 旧 P0-D v2 adapted 对照全部 `within_tol=true`：CSH S2 overall 差 `+9.872838102609194e-09`、CSH S3 overall 差 `+1.602274690704064e-08`、ZM_2241 S3 overall 差 `-2.271823642541193e-07`，其余接近 0。B2 `B2-MOMENT=true` 基于独立矩检查，未改写旧矩结果。

### 4.3 `B2-GH=false` 的困难点证据

`B2-GH` 要求 order 1024 对所有选定困难点满足 `logpmf abs<=1e-5` 与 `tail abs<=1e-5`。log-PMF 全部通过，但以下 tail 最大绝对误差超阈：

| animal | arm | 困难点类型 | 坐标（存储 `coord`） | GH1024 logpmf 绝对误差 | GH1024 tail 最大绝对误差 | 判定 |
|---|---|---|---:|---:|---:|---|
| CSH_ZAD_029 | S2 | logpmf 点（tail 在该点也失败） | `[42,4,6]` | `2.060690729166481e-08` | `5.7614586674310147e-05` | tail 失败 |
| CSH_ZAD_029 | S2 | tail 点 | `[30,1,6]` | `5.329070518200751e-15` | `0.00013341715524884702` | tail 失败 |
| CSH_ZAD_029 | S3 | 与 S2 同一 logpmf 点 | `[42,4,6]` | `2.060690729166481e-08` | `5.7614586674310147e-05` | tail 失败 |
| CSH_ZAD_029 | S3 | tail 点 | `[30,1,6]` | `5.329070518200751e-15` | `0.00013341715524884702` | tail 失败 |
| KS094 | S2 | tail 点 | `[6,5,11]` | `3.552713678800501e-15` | `2.7547849932903082e-05` | tail 失败 |
| KS094 | S3 | tail 点 | `[25,5,11]` | `1.8735013540549517e-15` | `2.7462676800477873e-05` | tail 失败 |

- CSH 的失败点为同一 S2/S3 网格上选出的困难点（两 arm 选中坐标相同）；KS 的 S2/S3 各自 tail 点不同。
- 这些点的 GH1024 log-PMF 误差远小于 `1e-5`；失败由 Poisson 上尾阈值求和在高阈值/低尾概率区的绝对误差导致。mpmath/global/mode quadrature 在这些点均给出与参考一致的有限结果；B2 未修改 1024 误差或阈值，如实保留 `B2-GH=false`。
- 其余 logpmf 点和 tail 点满足对应 GH1024 容差；MOMENT 与 UNIT 门控保持为真。

### 4.4 归档字段名与困难点坐标披露

- **字段名不一致**：冻结协议文字写 `gh[arm]['terminal_refine']`，但实际冻结 P0-D v2 cell JSON 中的字段为 `gh[arm]['logprob_terminal_max_refine_diff']` 与 `gh[arm]['tail_terminal_max_refine_diff']`。B2 实读实际字段，记录 `protocol_named_field_exists=false` 并在方法和结果中披露；没有改写旧 cell 或协议。
- **归档坐标来源**：冻结 P0-D v2 cell JSON 只存 terminal refine 差值，不存困难点坐标；B2 的 `archived_coord` 是此前会话归档 provenance，已在 JSON 中注明。12 个 tail 坐标全部与归档一致；12 个 log-PMF 坐标中 11 个一致。
- **ZM_2240 S2 log-PMF 不一致**：归档 coordinates `(3,4,6)`，Bridge 重选 `(34,5,5)`，`coord_match=false`。`|lp1024-lp512|` 在网格上有 3 个精确 tie（展平索引 3329/4493/4541，对应 `(34,5,5)`、`(46,6,5)`、`(47,2,5)`），Bridge 按冻结 tie-break 取最小组展平索引 3329。实际 P0-D v2 字段值是 `7.105427357601002e-15`（与 Bridge 在 `(34,5,5)` 重算一致）；归档坐标 `(3,4,6)` 处独立重算为 `5.329070518200751e-15`。坐标差异显式保留，不覆盖旧归档。
- 旧 P0-D v2 6 只中 5 只 FAIL/1 只 PASS 的状态（见 §7）在 B2 中按原值保留，B2 的成功/失败不重写旧 verdict。

## 5. B3：Exact/Fisher 目标 2×2 消融

### 5.1 实现与坐标披露

- 动物 `ZM_2241`，模型 `E1`，arms `I0,I2`；配置两位字母：第一位为 mode solver（`E`=exact 块三对角 Newton，`F`=Fisher 预条件块求解），第二位为 Laplace objective correction（`E`=exact logdet，`F`=Fisher logdet）。`sim_d2 (E0)` 只读 reference-only，不进入 B3 真值。
- 固定预算：每个 arm × 4 配置从同一初始化与 strict z 出发，使用 `L-BFGS-B`（`maxiter=5,maxfun=20,maxls=10,ftol=0.0,gtol=0.0,maxcor=10`）；每次目标评估重新从 strict z 解模式，不热启动。全部 8 次优化均 `status=1`（达到最大迭代，`nit=5`），不宣称任何配置已收敛到驻点。
- 无 jitter：模式 exact/Fisher Hessian、correction Hessian 或隐式 exact Hessian 非正定时，按协议返回显式惩罚 `target=1e12+sum((x-x0)^2)` 与零梯度，记录 `stage=corr_indefinite`/`corr_indefinite_grad` 或 `mode_solver`、`reason`；不裁剪参数重新解释。
- **RawParam 坐标变更**：本协议使用 `c0=norm(archived C)`（I0 `142.41093369799606`，I2 `2.0`）、`cap=0.999`、`floor=1e-6`、raw bounds `(-40,40)`、diag bounds `(-20,10)`。归档 P0-I/P0-O 使用 `c0=2.0, cap=0.995`；因此 I0 `x0` 与旧归档有 88 个条目不同（最大绝对差 `38.247991345504204`），I2 有 16 个条目不同（最大绝对差 `2.5581516021831154`），`C_norm` 分别为 `142.41093369799606` 与 `1.9999999999999987`（`c0` 对协议输入 offset `-1.3322676295501878e-15`）。B3 显式记录坐标变更，不误称与旧坐标相同。
- AD 初值交叉核验（exact 隐式项）：I0 `diff=1.2732925824820995e-11`，I2 `3.979039320256561e-13`；`B3-AD=true`。

### 5.2 2×2 数值结果

`F0`/`Fbest` 为协议 `F`（越大越好）；`dF=Fbest-F0`；拒绝对应惩罚点记录数。

| arm | config | F0 | Fbest | dF | 拒绝对数 | exact Hessian 非正定配置 |
|---|---|---:|---:|---:|---:|---|
| I0 | E-E | -6768.74834844963 | -6749.18381054019 | 19.5645379094403 | 2 | true |
| I0 | E-F | -6798.43285713576 | -6778.30842174904 | 20.1244353867169 | 2 | true |
| I0 | F-E | -6768.74834845017 | -6749.18389956433 | 19.5644488858488 | 1 | true |
| I0 | F-F | -6798.43285713597 | -6776.47886088815 | 21.9539962478211 | 0 | false |
| I2 | E-E | -6320.17357884147 | -6319.85542103157 | 0.318157809904733 | 1 | true |
| I2 | E-F | -6327.14818642972 | -6327.05410439648 | 0.0940820332443764 | 1 | true |
| I2 | F-E | -6320.17357884242 | -6319.8567710577 | 0.316807784719458 | 0 | false |
| I2 | F-F | -6327.14818643017 | -6327.05650586303 | 0.0916805671358816 | 0 | false |

- 拒绝阶段均为 `mode_solver`、`reason=mode_indefinite`（Cholesky 非正定）；I0 `nonpd_configs_by_arm=['F-E','E-F','E-E']`，I2 `['E-F','E-E']`；`exact_nonpd_configs_by_arm` 相同。I0 F-E 的 Fisher Hessian SPD 为 false 且 exact correction failure 被分别记录；这些是协议性拒绝，不是通过 jitter 修复。
- I0 各配置 `dF` 约 `19.56–21.95`，I2 约 `0.0917–0.318`；所有配置 F0/Fbest 有限且 `B3-2x2=true`、`B3-SOLVER=true`、`B3-NPD=true`、`B3-FINITE=true`。B3 不据这些有限预算结果声称哪个配置优于另一个。

## 6. B4：真实条件概率校准审计

### 6.1 独立实现、重建与结构检查

- 固定设置：`DT=0.25`，`PROBES=[12,30,26,4,35,22,0,10,11,19,6,8]`，`POOL` 协议固定，`FIT_BINS=440`，`ORIGINS=480+4i`（48 个），`HORIZON=8`；6 只小鼠 counts 与预测独立重建，S2/S3 定义按协议冻结。
- 五类独立指标：GH512 marginal NLL；随机化 PIT（`k=0..199` + overflow bin 200）；条件残差矩（含方差分解与 Fano）；跨 probe 联合协方差/共超/energy（`JOINT_H=4` 与 `8`，`S_JOINT_DRAWS=2048`，energy 使用前 256 draws 与独立列置换基准）；显式多步 temporal covariance 与残差 lag-1。
- 安全 Cholesky：独立 `safe_cholesky`，检查对称性、对角与重构；无 jitter，失败会显式记录；本运行全部成功。
- 种子规则：joint 使用每 animal/arm/H 一个 `default_rng(B.b4_seed("joint", animal, arm, H))` 顺序遍历 origins（协议未包含 origin，已按此实现并记录）；PIT 使用 `default_rng(B.b4_seed("pit", animal, origin, h+1, probe))`，同一 u 供 S2/S3 共享。
- 重建：6 只全部 `s_match=true`、`s_max_abs_diff=0.0`、`decoder_ok=true`、`data_ok=true`；decoder 最大绝对差见下表。全部联合模拟 48/48 origins 成功，`LQ_cholesky.cholesky_ok=true`、`L0_aggregate.failures=[]`、`clip_count=0`（各联合配置），联合重构最大绝对差 `≤1.11e-16`（CSH `5.55e-17`，其余 `≤1.11e-16`）。

| animal | `s_max_abs_diff` | decoder `W` max abs diff | decoder `a` max abs diff | decoder max abs diff | `decoder_ok` |
|---|---:|---:|---:|---:|---|
| UCLA034 | 0 | 3.2131313e-09 | 1.6970172e-09 | 3.2131313e-09 | true |
| ZFM-02373 | 0 | 6.8643127e-10 | 7.2615114e-10 | 7.2615114e-10 | true |
| ZM_2241 | 0 | 2.8229496e-09 | 1.2381822e-09 | 2.8229496e-09 | true |
| ZM_2240 | 0 | 1.1092033e-09 | 6.8475337e-10 | 1.1092033e-09 | true |
| CSH_ZAD_029 | 0 | 7.9802918e-09 | 1.5931306e-08 | 1.5931306e-08 | true |
| KS094 | 0 | 6.9939034e-10 | 1.0744694e-09 | 1.0744694e-09 | true |

### 6.2 `B4-MARGINAL=false` 与 S2/S3 Monte Carlo 对照

B4 marginal NLL 如下；`P0-B max abs diff` 是同一 `overall/h4/h8` 三类 NLL 对旧 P0-B `nll_mean_over_origins` 的最大绝对差（旧 P0-B 为 Monte Carlo mixture，B4 为 GH512）；`adapted max diff` 对旧 P0-D v2 adapted 值；`archive` 对旧归档 NLL。容差 `5e-3` 为协议 sanity 对照，不覆盖旧值。

| animal | arm | overall | h4 | h8 | P0-B max abs diff | adapted max diff | P0-B within tol | archive within tol |
|---|---|---:|---:|---:|---:|---:|---|---|
| UCLA034 | S2 | 2.04909614816533 | 2.10641931974133 | 2.06198213333432 | 0.01192 | 1.541e-13 | false | false |
| UCLA034 | S3 | 1.96785501049807 | 2.01191018016684 | 1.98503983383337 | 1.137e-10 | 0 | true | true |
| ZFM-02373 | S2 | 1.18347330573193 | 1.23743839213227 | 1.24401592521578 | 0.01002 | 0 | false | false |
| ZFM-02373 | S3 | 1.14679529361066 | 1.18785584926826 | 1.19948789721731 | 3.779e-12 | 2.22e-16 | true | true |
| ZM_2241 | S2 | 1.57045336271417 | 1.56313436149473 | 1.55420921882726 | 0.01359 | 0 | false | false |
| ZM_2241 | S3 | 1.531138719399 | 1.5292524172891 | 1.52711920308813 | 2.778e-07 | 2.778e-07 | true | true |
| ZM_2240 | S2 | 1.51750767335806 | 1.51600018676233 | 1.5152104432538 | 0.002931 | 6.661e-16 | true | true |
| ZM_2240 | S3 | 1.4221045700536 | 1.41444088348981 | 1.4169747312265 | 1.594e-11 | 2.22e-16 | true | true |
| CSH_ZAD_029 | S2 | 1.43608033415281 | 1.40717165644286 | 1.47380229726718 | 0.009454 | 1.641e-08 | false | false |
| CSH_ZAD_029 | S3 | 1.41896028382704 | 1.38767500106796 | 1.45924110987157 | 3.285e-08 | 1.641e-08 | true | true |
| KS094 | S2 | 1.1120063714825 | 1.21209336975789 | 1.21070743105741 | 0.004276 | 2.093e-11 | true | true |
| KS094 | S3 | 1.08738006064667 | 1.18601120982994 | 1.20232726840168 | 3.638e-09 | 0 | true | true |

- S2 的 `P0-B within tol=false` 动物为 CSH、UCLA、ZFM、ZM_2241；KS 与 ZM_2240 在容差内；所有 S3 `P0-B within tol=true`。旧 P0-B Monte Carlo S2 与 Bridge GH512 的 overall 差分别为：UCLA `-0.007278`、ZFM `-0.01002`、ZM_2241 `-0.007111`、ZM_2240 `-0.002931`、CSH `-0.003259`、KS `-0.003876`。
- 旧 P0-D v2 adapted 对照所有 arm 的 `within_tol=true`；CSH S2/S3 有约 `1.64e-08` 的绝对差（旧 adapted 与 Bridge 独立重算均保留）。
- 结果：`B4-MARGINAL=false`；这是一项重建 sanity 门控的如实失败，不修改 B4 数值、不修改旧 P0-B/P0-D 状态，也不把 S3 或 adapted 的通过误写成整体通过。

### 6.3 随机化 PIT

所有 arm 的 PIT `nonfinite_count=0`；仅 UCLA034 S2 `clipped_count=4`（其余 0），其 `pit_raw_max=1.0000000000000002`，cut 到 `1.0`；全网格无 `>=200` overflow 计数（`n_ge_overflow=0`）。

| animal | arm | PIT mean | PIT var | clipped | raw min | raw max |
|---|---|---:|---:|---:|---:|---:|
| UCLA034 | S2 | 0.51983530 | 0.096529623 | 4 | 8.9586431e-05 | 1.0000000000000002 |
| UCLA034 | S3 | 0.53006681 | 0.090759443 | 0 | 1.7927035e-04 | 0.9999999999999656 |
| ZFM-02373 | S2 | 0.49220178 | 0.091414520 | 0 | 5.0111050e-05 | 0.9999995250341381 |
| ZFM-02373 | S3 | 0.49932584 | 0.089315421 | 0 | 5.1363053e-05 | 0.9997039721980712 |
| ZM_2241 | S2 | 0.49319217 | 0.10175832 | 0 | 1.2054574e-04 | 0.9999898175650538 |
| ZM_2241 | S3 | 0.50086924 | 0.098938034 | 0 | 1.5002610e-04 | 0.999967216961528 |
| ZM_2240 | S2 | 0.47309311 | 0.10177361 | 0 | 8.2686900e-05 | 0.9999999985967878 |
| ZM_2240 | S3 | 0.49524303 | 0.094401423 | 0 | 1.3336502e-04 | 0.9999933465543085 |
| CSH_ZAD_029 | S2 | 0.51550239 | 0.090268987 | 0 | 1.8669157e-04 | 0.9999999986383976 |
| CSH_ZAD_029 | S3 | 0.52456279 | 0.088503231 | 0 | 2.2383889e-04 | 0.9999999986383976 |
| KS094 | S2 | 0.50737212 | 0.089131767 | 0 | 3.7148011e-05 | 0.9999977693904245 |
| KS094 | S3 | 0.51922823 | 0.086560700 | 0 | 3.7378760e-05 | 0.9997751991758285 |

PIT 门控 `B4-PIT=true` 只表示记录完整、有限且按规则计算；协议明确声明 PIT 均匀性不能替代 joint/temporal 检查。按 `(h,probe)` 的 KS、20 箱频率差与明细完整保存在结果 JSON。

### 6.4 条件残差矩

所有 arm `degenerate_count=0`、`nonfinite_count=0`；`mean` 为标准化残差均值，`cond var` 为条件方差，`skew=E[r^3]`，`fourth=E[r^4]`；`pooled var` 为残差方差加预测均值方差（law of total variance，ddof=1），并报告 empirical/pooled Fano。

| animal | arm | mean | cond var | skew | fourth | emp var | pooled var | emp Fano | pooled Fano |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UCLA034 | S2 | 0.22000167 | 2.7610366 | 22.101552 | 322.55495 | 17.666178 | 15.858102 | 5.1399008 | 4.8795212 |
| UCLA034 | S3 | 0.19962884 | 2.1518234 | 17.351318 | 250.59166 | 17.666178 | 18.150514 | 5.1399008 | 5.5848942 |
| ZFM-02373 | S2 | 0.092002716 | 2.3134372 | 19.4798 | 290.49664 | 5.4137701 | 5.7538706 | 4.64729 | 5.6520869 |
| ZFM-02373 | S3 | 0.05973798 | 1.4259331 | 6.4794048 | 53.163055 | 5.4137701 | 6.2273142 | 4.64729 | 6.1171555 |
| ZM_2241 | S2 | 0.14278673 | 1.9922461 | 6.5636659 | 36.129162 | 28.13836 | 8.8542657 | 13.537436 | 6.055085 |
| ZM_2241 | S3 | 0.095902544 | 1.5327341 | 4.2264004 | 21.291732 | 28.13836 | 31.140553 | 13.537436 | 21.295803 |
| ZM_2240 | S2 | 0.10277429 | 2.8406351 | 21.3226 | 274.1766 | 7.7895416 | 5.5556572 | 4.9756318 | 3.5759528 |
| ZM_2240 | S3 | 0.092571616 | 1.8641698 | 12.994734 | 148.58209 | 7.7895416 | 9.2301722 | 4.9756318 | 5.9410901 |
| CSH_ZAD_029 | S2 | 0.078251633 | 1.3124508 | 18.104866 | 593.76452 | 8.2859628 | 14559.617 | 4.8932099 | 6677.6927 |
| CSH_ZAD_029 | S3 | 0.07230111 | 1.0598751 | 17.002282 | 586.38642 | 8.2859628 | 31786.573 | 4.8932099 | 14578.747 |
| KS094 | S2 | 0.11639935 | 1.544081 | 7.6795774 | 66.872869 | 4.4761623 | 63.914831 | 4.1376441 | 62.340223 |
| KS094 | S3 | 0.10215426 | 1.1195935 | 4.8672556 | 37.470572 | 4.4761623 | 3000.7218 | 4.1376441 | 2926.7959 |

- 残差普遍呈重尾/高峰度（第四矩 `21.29–593.76`）；CSH 和 KS 的 pooled 方差/Fano 远大于 empirical 值（例如 CSH S2 pooled Fano `6677.7` vs empirical `4.89`；KS S3 pooled `2926.8` vs empirical `4.14`），显示预测条件方差在某些高分位区间极端放大，且方差分解对均值预测的敏感性很强。
- `B4-RESID=true` 表示按协议记录完整且有限，不表示残差正态或校准通过；按 probe、按 `mu` 五分位箱的完整表在 B4 JSON 中。

### 6.5 跨神经元联合协方差、共超与 energy

联合指标使用 `JOINT_H=4` 与 `JOINT_H=8`。`cov_rel_frob`/`corr_rel_frob` 为预测与经验协方差/相关矩阵的相对 Frobenius 误差；`trace_ratio` 为预测协方差迹除以经验协方差迹；`coexceed` 为阈值 `(10,20,50)` 的成对共超概率预测/经验/绝对差（表中为阈值平均的标量）；energy score 越小越好，`energy skill=energy_independent-energy_joint`（正值表示联合模拟优于按 probe 独立置换基准）。

| animal | arm | H | cov rel | corr rel | trace ratio | coex pred | coex emp | coex absdiff | energy score | energy ind | energy skill |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UCLA034 | S2 | 4 | 0.52377933 | 0.53145753 | 0.62871102 | 0.076824509 | 0.098484848 | 0.023619527 | 18.856227 | 18.793341 | -0.062885945 |
| UCLA034 | S2 | 8 | 0.64309534 | 0.7852112 | 0.72469141 | 0.18193475 | 0.23042929 | 0.053723627 | 30.860193 | 30.604689 | -0.25550361 |
| UCLA034 | S3 | 4 | 0.64436864 | 0.52622145 | 1.1179181 | 0.073737713 | 0.098484848 | 0.0251676 | 18.363936 | 18.216051 | -0.14788438 |
| UCLA034 | S3 | 8 | 1.0939809 | 0.7593142 | 1.331245 | 0.18251428 | 0.23042929 | 0.052894618 | 30.05894 | 29.570334 | -0.48860611 |
| ZFM-02373 | S2 | 4 | 0.85742981 | 0.57339641 | 0.61369539 | 0.0067350343 | 0.0083122896 | 0.0015797214 | 11.500062 | 11.42639 | -0.073672179 |
| ZFM-02373 | S2 | 8 | 0.96172095 | 0.63283206 | 0.74524222 | 0.029089417 | 0.028093434 | 0.0040020156 | 19.274153 | 19.10962 | -0.16453305 |
| ZFM-02373 | S3 | 4 | 0.95227306 | 0.71695917 | 0.91539325 | 0.0067073938 | 0.0083122896 | 0.0016212335 | 11.396834 | 11.219785 | -0.17704922 |
| ZFM-02373 | S3 | 8 | 0.95682262 | 0.79179122 | 0.97628298 | 0.028897269 | 0.028093434 | 0.0045833909 | 18.969906 | 18.696084 | -0.27382206 |
| ZM_2241 | S2 | 4 | 0.77659736 | 0.58990752 | 0.24243279 | 0.0073154334 | 0.0128367 | 0.0055256853 | 35.714987 | 35.666856 | -0.048130835 |
| ZM_2241 | S2 | 8 | 0.8384725 | 0.67996168 | 0.1791207 | 0.048147696 | 0.05334596 | 0.0051982636 | 69.032382 | 68.934266 | -0.098116221 |
| ZM_2241 | S3 | 4 | 0.15244481 | 0.6383752 | 1.0356484 | 0.0058544942 | 0.0128367 | 0.0070014209 | 35.376862 | 35.324417 | -0.052444301 |
| ZM_2241 | S3 | 8 | 0.17612266 | 0.70925182 | 0.86736507 | 0.045133392 | 0.05334596 | 0.008212568 | 68.754964 | 68.658384 | -0.096580722 |
| ZM_2240 | S2 | 4 | 0.58496778 | 0.35388331 | 0.47952343 | 0.022994379 | 0.026515152 | 0.0035307399 | 14.311517 | 14.358096 | 0.046578956 |
| ZM_2240 | S2 | 8 | 0.34842162 | 0.45444984 | 0.7811689 | 0.075830582 | 0.081334175 | 0.0090893575 | 19.960087 | 19.973785 | 0.013698384 |
| ZM_2240 | S3 | 4 | 0.60296922 | 0.41955834 | 1.234365 | 0.022788616 | 0.026515152 | 0.0053151962 | 13.750414 | 13.793901 | 0.043486656 |
| ZM_2240 | S3 | 8 | 2.0999603 | 0.56170932 | 2.3589186 | 0.068875194 | 0.081334175 | 0.015487003 | 19.691893 | 19.709893 | 0.018000051 |
| CSH_ZAD_029 | S2 | 4 | 45.392717 | 0.52349513 | 39.272395 | 0.031960946 | 0.034617003 | 0.0065779252 | 14.931576 | 16.306905 | 1.3753293 |
| CSH_ZAD_029 | S2 | 8 | 189.46972 | 0.53135318 | 152.67446 | 0.085016321 | 0.098274411 | 0.020452223 | 25.500214 | 28.287871 | 2.7876576 |
| CSH_ZAD_029 | S3 | 4 | 30.222888 | 0.44252834 | 26.812394 | 0.032765912 | 0.034617003 | 0.007388542 | 15.208093 | 16.729699 | 1.5216065 |
| CSH_ZAD_029 | S3 | 8 | 2569.5379 | 0.53599934 | 1965.2467 | 0.083515668 | 0.098274411 | 0.022605048 | 25.727657 | 28.419921 | 2.6922649 |
| KS094 | S2 | 4 | 1.6129393 | 0.61530607 | 1.7341166 | 0.0079559943 | 0.0092592593 | 0.0027372829 | 11.30929 | 11.408594 | 0.099303991 |
| KS094 | S2 | 8 | 4.3906454 | 0.87498869 | 4.2487261 | 0.032647284 | 0.036826599 | 0.0047745624 | 19.41827 | 19.567578 | 0.14930776 |
| KS094 | S3 | 4 | 12.186934 | 0.58922361 | 10.804874 | 0.007905183 | 0.0092592593 | 0.0031962282 | 11.115632 | 11.265943 | 0.15031146 |
| KS094 | S3 | 8 | 23.806613 | 0.74809121 | 20.518118 | 0.031176223 | 0.036826599 | 0.0066334118 | 19.275882 | 19.661342 | 0.3854604 |

- `cov_rel_frob` 在 CSH、KS 和部分 ZM_2240 H8 上非常大（CSH S3 H8 `2569.54`，KS H8 `23.81`，ZM_2240 S3 H8 `2.100`）；这不是格式错误，而是预测联合协方差相对经验协方差幅值的真实失配，结果 JSON 保留。
- `energy skill` 在 CSH、KS、ZM_2240 为正，在 UCLA、ZFM、ZM_2241 为负；不能把某些 arms 的正 skill 解读为整体联合校准通过。`coexceed` 预测/经验差在 `0.00158–0.05372` 之间，完整逐阈值/逐 probe 结果在 JSON。
- `B4-JOINT=true` 仅表示 h4/h8 协方差、共超、分块迹比与 energy 记录完整、全部有限且模拟结构检查通过；不表示联合分布已通过科学校准门控。

### 6.6 多步时间依赖与零方差 probe 显式排除

时间协方差定义：预测为各 origin 模拟轨迹协方差的平均（`H×H` per probe，draws 内 `ddof=0`）；经验为跨 origin 观测轨迹样本协方差；`temporal_cov_rel_frob`/`temporal_corr_rel_frob` 为有效 probe 相对 Frobenius 范数的平均；lag 误差为 lag 1..7 平均绝对误差。残差 lag-1 为同一 probe `(origin,h)` 序列跨 origin 的 Pearson 相关。

| animal | arm | temporal cov rel | temporal corr rel | mean abs lag err 1..7 | resid lag1 emp | resid lag1 pred | resid lag1 absdiff | valid corr probes | 排除 correlation 的 probes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| UCLA034 | S2 | 0.60828537 | 0.40264503 | 0.10004323 | 0.35384594 | 0.13332419 | 0.22052175 | 12 | 无 |
| UCLA034 | S3 | 0.82828912 | 0.40565572 | 0.10421533 | 0.35553022 | 0.1878698 | 0.16766043 | 12 | 无 |
| ZFM-02373 | S2 | 16.473874 | 0.40585877 | 0.10334374 | 0.26129081 | 0.10884514 | 0.15244567 | 12 | 无 |
| ZFM-02373 | S3 | 18.679298 | 0.3986364 | 0.10077039 | 0.26138146 | 0.15561466 | 0.1057668 | 12 | 无 |
| ZM_2241 | S2 | 0.78802409 | 0.50049299 | 0.21969813 | 0.3763281 | 0.1269663 | 0.2493618 | 11 | 26 |
| ZM_2241 | S3 | 0.7681947 | 0.51615815 | 0.22553058 | 0.37620499 | 0.12897076 | 0.24723424 | 11 | 26 |
| ZM_2240 | S2 | 2.0690916 | 0.40895801 | 0.1119677 | 0.25409688 | 0.17220918 | 0.081887702 | 11 | 12 |
| ZM_2240 | S3 | 3.903744 | 0.43771665 | 0.12096938 | 0.25049246 | 0.29350148 | 0.043009017 | 11 | 12 |
| CSH_ZAD_029 | S2 | 523.83277 | 0.49187401 | 0.15848476 | 0.2892188 | 0.34813765 | 0.058918849 | 11 | 19 |
| CSH_ZAD_029 | S3 | 36013.095 | 0.47676856 | 0.15105557 | 0.29166291 | 0.39109443 | 0.099431514 | 11 | 19 |
| KS094 | S2 | 247.85058 | 0.44120557 | 0.12882022 | 0.25382451 | 0.21156682 | 0.042257687 | 10 | 4; 19 |
| KS094 | S3 | 1494.452 | 0.47372579 | 0.14627007 | 0.25111814 | 0.24738507 | 0.0037330717 | 10 | 4; 19 |

- **零方差排除**：所有 arm 的 `temporal_cov_rel_excluded_probes` 为空，即协方差相对范数使用全部 12 个 probe；`temporal_correlation_excluded_probes` 非空者原因是经验相关性对角方差非正（`emp_corr_ok=false`，`reason="nonpositive_diag"`，`emp_cov_min_diag=0.0`，`pred_corr_ok=true`）：
  - CSH_ZAD_029 S2/S3：probe 19；
  - KS094 S2/S3：probes 4, 19；
  - ZM_2240 S2/S3：probe 12；
  - ZM_2241 S2/S3：probe 26；
  - UCLA034 与 ZFM-02373 无排除。
  这些排除仅在相关性平均中生效（被排除 probe 的详细预测/经验值仍保留在 JSON）；不把零除所得非有限数写入结果，也没有用隐式 jitter 改变经验协方差。
- `B4-TEMPORAL=true` 只表示时间协方差/残差 lag 记录完整且全部有限；时间协方差相对误差（如 CSH S3 `36013.1`、KS S3 `1494.45`）、残差 lag-1 差值（最小 `0.00373`，最大 `0.24936`）清楚表明模型的时序依赖并未被这些指标证明校准。PIT 均匀性不能抵消这一缺陷。

## 7. 旧 P0-B/P0-D/P0-O 状态只读保留

- 旧 P0-D v2 cells 与 score/validation 未被修改；六只鼠的旧 verdict 与关键失败 gate 如下（`D2-ARCHIVE` 等 gate 均按原 JSON 值保留）：

| animal | 旧 P0-D v2 verdict | 失败 gate（false） |
|---|---|---|
| CSH_ZAD_029 | FAIL | `D2-ARCHIVE`, `D2-GH`, `D2-QUAD`, `D2-TAIL` |
| KS094 | FAIL | `D2-GH`, `D2-QUAD`, `D2-TAIL` |
| UCLA034 | FAIL | `D2-ARCHIVE` |
| ZFM-02373 | FAIL | `D2-ARCHIVE`, `D2-GH`, `D2-QUAD`, `D2-TAIL` |
| ZM_2240 | PASS | 无（全部 true） |
| ZM_2241 | FAIL | `D2-ARCHIVE`, `D2-GH`, `D2-QUAD`, `D2-TAIL` |

- 旧 P0-D v2 其余 gate（`D2-DATA`、`D2-MOMENT`、`D2-PROTO`、`D2-REPRO`、`D2-UNIT`）在 6 只均 true；旧 P0-D v2 protocol SHA 为 `688c8b66dd0132a9f7576bbe760f79508e916a6660f6b250dc6c5eb31380a873`。旧 P0-D v2 FAIL/PASS 原样保留，B2/B4 不重写。
- 旧 P0-D v1 score `results/magi_hg/p0d_quadrature_tail_audit_score.json`：`verdict=FAIL`，`G-ARCHIVE=false`、`G-QUAD=false`、`G-QUAD-XCHECK=false`、`G-TAIL=false`（其余 gate 为其原值）；未修改。
- 旧 P0-O score `results/magi_hg/p0o_gradient_mode_audit_score.json`：`verdict=FAIL`，`O-PROFILE=false`，其余 gate 为原值；B1 中只读保留。
- 旧 P0-B validation `results/magi_hg/p0b_distribution_ablation_validation.json`：`all_pass=true`，`branch_verdicts.latent_uncertainty_marginal="latent_uncertainty_marginal_supported"`、`branch_verdicts.shared_dependence_joint="shared_dependence_joint_not_supported"`。旧 P0-B score 顶层没有 `verdict` 或 `gates` 字段；不将 `shared_dependence_joint_not_supported` 改写为支持，也不编造顶层 verdict。
- 仓库搜索结果未定位到可独立核验的旧 R0-D 结果文件；本报告不给出 R0-D 判定，也不新建伪造的 R0-D 结果。所有已在 `nrc_v1_common.OLD_READONLY` 与协议 `readonly_sources` 中列出的旧文件 SHA 均由 B1–B4 `frozen_checks` 复核为原值。

## 8. 限制、解释边界与 HOLD

1. **同一 6 只小鼠**：B2/B4 的 S2/S3、H4/H8、PIT、联合协方差、共超、energy、时间协方差与残差 lag 都是同一批 6 只小鼠的不同端点/条件分布诊断；不是独立队列复制，不能外推为独立队列验证或一般化性能保证。
2. **B4 指标不能互相替代**：PIT 记录了边际分布检查且有 4 个原值和 20 箱频率差，但协议明确规定 PIT 均匀性不能替代 joint/temporal 检查；B4 联合协方差相对误差在 CSH/KS 上很大，energy skill 在部分动物为负，残差重尾与 pooled variance/Fano 极端，temporal 协方差相对误差与 lag-1 差均需与 JSON 的逐 probe 明细一起解读。`B4-JOINT=true`/`B4-TEMPORAL=true`/`B4-RESID=true`/`B4-PIT=true` 是完整性与有限性门控，不是科学通过声明。
3. **B2 精度**：`B2-GH=false` 是 GH order 1024 tail 绝对误差在 CSH/KS 困难点的真实失败；全局/模式自适应 quadrature 与 mpmath 参考、MOMENT/UNIT 检查另行通过，不能据此称 GH1024 全部满足容差。旧 P0-D v2 字段命名与 ZM_2240 S2 坐标/tie 差异均显式披露。
4. **B3 推断边界**：2×2 运行受 5 次 L-BFGS-B 预算限制且全部达到最大迭代（`status=1`）；非正定拒绝按协议惩罚处理，未做 jitter；RawParam `c0/cap` 与旧归档不同。结果不声称任何配置优于另一个，也不把 Fisher 结果称为 Exact。
5. **HOLD**：真实 6 只小鼠联合漂移拟合保持 HOLD；`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`scored=false`、`promotion="none"`。不启动 Phase 3A/3B/3C 或 `d=2` 参考推断，不修改冻结阈值。

## 9. 新文件 SHA-256 清单

以下为本次 Bridge 新增的 16 个既有文件（不含本报告自身；本报告 SHA 不能内嵌于自身而不改变哈希，已用外部 `sha256sum` 核验并在提交说明/最终状态中记录）：

| 文件 | SHA-256 |
|---|---|
| `docs/MAGI_HG_NRC_TO_PRODUCTION_BRIDGE_DESIGN.zh-CN.md` | `e308b6c965626c067728427e01e138b95f606a343ed89626a013ba57ace56b1e` |
| `results/magi_hg/nrc_bridge_v1_protocol.json` | `09834e817324f207cb16deba19504b3b1cf2cd47830c45f874f5a11b5ecb3e88` |
| `scripts/magi_hg_nrc_bridge_v1_freeze_protocol.py` | `e07beee04e32bde5bb0092ee6518f312ac018891d8e3fbcc6336a42d189122f0` |
| `experiments/magi_hg_round/nrc_bridge_common.py` | `90594318c46bffb22c4c7fa82be02d716009340ac6b69382c6233755c3e69e4a` |
| `experiments/magi_hg_round/nrc_bridge_b1.py` | `21494c54a78ccf9cef078dd3e0d0c3637780491b201f1314a3f58b4f8760612e` |
| `experiments/magi_hg_round/nrc_bridge_b2.py` | `9e7ea68d5da06d3f3bf824b3259d01bc820674f1abad55487cfa505b3fd80627` |
| `experiments/magi_hg_round/nrc_bridge_b3.py` | `7ef4ca8fc7b0c6a2f516c8de0bd7ae039d3c692a9da52f8fbe79d181512c4ece` |
| `experiments/magi_hg_round/nrc_bridge_b4.py` | `a4c4a5e1450f10cd4b981998fe1f1929e17ce43446a41b4036daef2b1e30838b` |
| `results/magi_hg/nrc_bridge_b1_score.json` | `7f8641a6bd3289a691541dd458ce71b15af54f186347b632d31383f944f17cc1` |
| `results/magi_hg/nrc_bridge_b1_validation.json` | `d407d0e2e1dec2c3817b94c1fb9f6e55c8cb78099f0fc51c798799da677a4bf5` |
| `results/magi_hg/nrc_bridge_b2_score.json` | `d0f74d8664cb3b6f39403f3e28f5337b4bb2dce6991dca9fe2e2073af6211ae7` |
| `results/magi_hg/nrc_bridge_b2_validation.json` | `8903543d9c4797009a027cc4bb53c878098001bd9b1b7bdc2febe94777aa0ef0` |
| `results/magi_hg/nrc_bridge_b3_score.json` | `b0429f162429eccd1985498f30628479ad3c6f84d40afe1952c292c29f4adc21` |
| `results/magi_hg/nrc_bridge_b3_validation.json` | `e51d5307d4969b0adf8fdd9d952d384b5fd5c6b40d75eb4d49003426c0da221e` |
| `results/magi_hg/nrc_bridge_b4_score.json` | `3fb35e52fc53f202d87b0de6505b877e721d65b5d48a9cfa641a4a99bedb5576` |
| `results/magi_hg/nrc_bridge_b4_validation.json` | `6c56dd3fb2622227584cd0395e340f003e6a807eff99bfd4866f822a22bb9f89` |

## 10. 复现与校验记录

- 模块运行方式：
  `PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m experiments.magi_hg_round.<module> run`
  以及对应 `validate`；正式结果未使用 `--quick`。
- B4 最终代码修改后的正式运行：`py_compile` 通过；`run` 与 `validate` 共耗时约 `13.13s`（每只动物约 `1.57–1.86s`）；validation `validated=true`、`all_checks_pass=true`、`all_checks_ok=true`、`failures=[]`，B4 score SHA `3fb35e52fc53f202d87b0de6505b877e721d65b5d48a9cfa641a4a99bedb5576` 与 validation 中 `score_sha256` 一致。
- 所有新 score/validation 均以 `B.write_json` 原子写入，禁止 NaN/Inf；每个 score/validation 的 `frozen_checks` 摘要均为 `all_ok=true`、`frozen_count=27`、`old_readonly_count=20`、`nrc_v1_count=3`。
- 提交前检查：仅新增 Bridge 文件进入 commit；无 `.npz`、`*.tmp`、`__pycache__` 被提交；旧文件保持未修改；推送后核验远端 HEAD 等于本地 commit 且工作区干净。本报告本身的 SHA-256 在最终写完后由外部核验并记录于提交说明/最终状态。
