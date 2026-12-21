# MAGI-HG ETGI v2 预注册设计文档（P0 数学与数值修复）

状态：P0 预注册设计；仅允许新增 `etgi_v2_*` 文件与产物。ETGI v1 全部历史文件、阈值、FAIL 记录与
协议哈希保持不变。v2 不回溯修改 v1，不改变 v1 的 `C=FALSE` 与 D–G blocked 结论，不进行 promotion。

## 0. 不可变历史与基线

- 基线提交：`7f3d0b4c4c2f218d54f75bbbae8759eb5794a372`。
- v1 修订提交：`2c76cd766bb3c19283ee381b67d1e0b84449b53e`、`2d96638ffd20bdae8a4f415de6844d70957aa8f6`。
- v1 design SHA：`bc3bdfbc560a215a16a579574f1c6505c9b80b126b38eba6bf5130824eae5196`。
- v1 protocol canonical body SHA：`c7e66e6d79619ddb60c178b6d18fb4b6028eb208ff6d0a6f489f75abfd06aa66`。
- v1 protocol file SHA：`b50917fe7d188bd0154f9d7e3c35e6da16e23200e3405eee4502a2c74a429d48`。
- v1 核心代码、v1 协议/设计/计划/结果/评分/验证、v1 C1/C2 产物以及 AMEI/STCA/Bridge/NRC/P0 外部文件均为只读历史；
  v2 freezer 记录并验证其 SHA256 不变。
- v1 参数阈值、恢复阈值、A–G 门、`C2_FIT_MAXITER=200`、`C2_KKT_TOL=1e-4`、`C2_FIT_GTOL=1e-4`、
  `D/E/F_KKT_TOL=1e-3`、`D_FD_TOL=1e-4`、`D_LBFGS_MAXITER=2000` 全部保持原值，不做任何提高或放宽。
- v1 `same_mice_caveat`、`G_DEV_CAVEAT`、`ETGI_STATUS_TEXT` 原样保留；v2 只增加独立的 v2 caveat。

## 1. P0 目标与非目标

P0 只解决四类数学/数值基础问题，并在 P0 全部门通过前禁止 P1 优化器预算实验、warm-start 研究、平滑候选控制实验
以及 P2 真实数据再拟合：

1. **ZFM-02373 失败点梯度定位与可复现 replay**：严格执行 v1 保存参数重建，区分默认模式求解与紧模式求解；
   记录默认 vs 紧模式差异、模式 Hessian 条件、梯度分量分解、全 73 维 raw 坐标 FD 验证以及所有拒绝/非收敛/Cholesky 失败。
2. **独立 Laplace 梯度验证**：用已安装 `torch 2.14.0` 自动微分 + 隐式函数公式，独立验证简单合成点与 ZFM 失败端点的
   全 raw 梯度；保留 float64、模式残差与 Hessian/logdet 对照。若 torch 路径不可用则必须显式记录失败，不得静默降级。
3. **`exp_linear` exact-vs-smooth 一致性审计**：量化 v1 中 exact `C.link_eval` 与 Laplace 平滑代理
   `width=0.05` 的差异（值、一/二/三阶导数、C1 似然/矩、C2 目标与 12 个拟合、ZFM 端点、跨动物 eta 与 kink 距离）。
   v2 冻结**单一概率律**：v2 所有生成器、预测与 Laplace/拟合/观测路径统一使用同一平滑 `exp_linear` 实现；exact
   版本仅作为历史对照保留，不再进入 v2 似然或预测。
4. **G 的完整联合解析协方差引擎**：按
   \[
   \operatorname{Cov}(Y_{h,i},Y_{k,j})
   =\operatorname{Cov}(\lambda_{h,i},\lambda_{k,j})
   +\delta_{hk}\delta_{ij}\mathbb E[\operatorname{Var}(Y_{h,i}\mid z_h)]
   \]
   计算同时间跨 probe 协方差、跨时间协方差与累计 `H=8` 双重求和；Poisson 条件噪声 `E[λ]`、NB 条件噪声
   `E[λ]+E[λ²]/r_i` 只加在匹配的 `(h,i)` 对角元。用独立 GH 阶数收敛与固定种子 Monte Carlo 验证；
   绝不修改 v1 G JSON。

非目标：P0 不提交 P1 优化器预算、warm-start、平滑候选控制，不运行 P2 真实数据 ETGI v2 fit，不改变 v1 门结论，
不宣称科学发现或 promotion。

## 2. v2 链接策略（先于审计冻结）

v1 已记录 rationale 35：C1 exact moments、D/G exact `C.link_eval` 与 Laplace smooth surrogate 使用不同的概率律。
v2 在审计前冻结以下策略：

- 唯一 v2 平滑链接定义（与 v1 Laplace 兼容）：
  `w=0.05, d=eta-tau, u=w*softplus(d/w), log g=tau+d-u+log1p(u), g=exp(log g)`；
  `l1/l2/l3` 由同一解析表达式给出，v2 所有路径调用 `etgi_v2_laplace.smooth_exp_linear_eval`。
- 配置 `tau=2.0`、所有 C2 fitted tau（含 ZFM `tau=0.6489244090527637`）与 ZFM 端点均须审计；
  但 v2 的链接策略不依赖审计结果是否接近：v2 全路径统一使用平滑链接。
- v2 audit 同时报告 exact 参考值；exact 与 smooth 的差异只作为 v1 历史解释与 v2 偏差量化，不修改 v1 结论。
- v2 不把 exact 与 smooth 混用于同一似然/预测/梯度表达式。

## 3. P0 门顺序与判定

v2 门顺序固定为：`V1-PRESERVE → P0-LINK → P0-GRAD-SYNTH → P0-GRAD-ZFM → P0-COV → P0-SCORE`。
D1 合成恢复、C2-v2/E、F、G 在 P0 全部门通过前不得执行；本轮不执行 D1 与任何 P1/P2。

### 3.1 V1-PRESERVE

- 所有 frozen v1 历史文件 SHA 与基线一致；v1 protocol/design/score/validation 字节不变。
- v1 `stage_gates` 保持 `A=true, B=true, C=false, D/E/F/G=false`；v1 `gate_pass=false`、`all_gates_true=false`。
- v1 C2 关键 FAIL 记录（ZFM-02373 `fit_ok=false`、`projected_grad_inf=883376.4452610813`、
  `objective=5358.184918921465`、`optimizer_reason=line_search_failed`）完整保留。

### 3.2 P0-LINK（exact-vs-smooth 一致性审计）

- 重建 C1 选中候选：selected `link=exp_linear`, `tau=2.0`, `family=nb`，72 个 animal×probe 单元；
  在 GH64/GH128 下复算 exact `nll_eval` 并与 v1 保存值核对（`abs<=1e-8, rel<=1e-8`，与 v1 一致性阈值一致）。
- 对每个单元，在 v1 selected delta 处计算 exact 与 smooth NLL；另在 smooth 自身最优 delta 上 profile；
  记录差值、相对差、剖面 delta 移动与失败标志。所有聚合必须保留单元级记录。
- 对选定一致性网格（origins `[0,59]` × horizons `[0,3]` × 12 probes × 6 animals）计算 exact/smooth
  条件均值与二阶矩；记录最大绝对/相对差。
- 对 12 个 C2 保存拟合（6 个 selected `exp_linear` + 6 个 baseline `exp`）：重建 `LaplaceProblem` 与保存参数；
  selected 端点比较 exact/smooth 的平滑目标、固定 z 的 NLL、logdet 与 exact 目标（若 exact Hessian Cholesky 失败则显式记录
  `status=cholesky_failed` 与错误信息，不得丢弃或改写为有限值）；baseline 记录 `link_split_applicable=false`。
- 全 6 个 selected fitted tau 的 eta 范围、`|eta-tau|`、`within 0.05/0.01` 计数，与 `tau=2.0` 配置值分别报告。
- 本门通过条件：所有要求记录完整且有限（允许显式记录的 exact Cholesky 失败/非有限标记，但不得静默缺失）、
  C1 复算核对通过、v2 单一平滑实现静态检查通过。exact-vs-smooth 数值大小本身不设隐藏阈值，也不允许据此回改 v1。

### 3.3 P0-GRAD-SYNTH（独立 torch 梯度验证：简单合成点）

- 使用固定种子构造 `T=20, m=3, d=2` 的稳定 nb/exp_linear 合成问题，`fit_flags` 覆盖全部参数块
  `A,Q,V0,mu0,C,b,r,tau`，`gauge_mode=free`；数据与初始参数确定性生成，`tau` 远离观测 eta kink。
- 用紧模式 `grad_tol=1e-13, step_tol=1e-15, max_iter=150` 求模式；记录模式收敛、`max_grad`、Hessian 最小特征值。
- 独立 torch float64 路径通过自动微分计算 `f`、`g_z`、稠密块三对角 Hessian、`logdet H`、`∂z logdet H`、
  `∂θ logdet H`，并求解 `u = 0.5 H^{-1} ∂z logdet H` 后计算
  `g_torch = ∂θ f + 0.5 ∂θ logdet H - u^T ∂θ g_z`；不使用 v1 的手写三阶导数/Gram 公式。
- 判定：模式 `max_grad <= 1e-10`；`torch g_z` 最大绝对值 `<= 1e-8`；torch 与 v1 tight analytic raw 梯度逐坐标有限，
  且对每个坐标
  `|g_v1 - g_torch| <= TORCH_ATOL + TORCH_RTOL * |g_torch|`，其中 `TORCH_ATOL=1e-2`, `TORCH_RTOL=1e-5`；
  torch Hessian 与 v1 Hessian 最大绝对差 `<=1e-5`，logdet 相对差 `<=1e-8`。另做下降方向检查（沿 `-g` 一小步目标下降）。

### 3.4 P0-GRAD-ZFM（ZFM-02373 失败点 replay 与 FD 验证）

- 失败点保存参数：`results/magi_hg/etgi_v1_c2_cells/etgi_v1_c2_ZFM-02373.json` 的 `models.selected.params`；
  重建 `LaplaceProblem` 与 raw 向量（73 维：C 0:48, b 48:60, r 60:72, tau 72:73），`init_raw(saved)` 必须精确复现
  saved 参数（最大绝对差 `<=1e-12`）。
- 默认 replay：`objective_grad_fresh(raw)`；必须复现保存的 `objective=5358.184918921465` 与
  `projected_grad_inf=883376.4452610813`（abs `<=1e-8`, rel `<=1e-12`）；记录模式信息与相比 tight 的 z 差。
- 紧模式 replay：`mode_solve(grad_tol=1e-13, step_tol=1e-15, max_iter=150)`；
  要求 `converged=true` 且 `max_grad<=1e-10`。记录 full raw 梯度、四块 `C/b/r/tau` 统计、分量分解
  （`_partial_grad`、`0.5*ld_p`、`g_imp`、`_backprop_raw` 后 raw 分量；`tau` 分量逐项列出）。
- 模式 Hessian 诊断：稠密 `T*d × T*d` 对称 Hessian 特征值最小/最大值、条件数、块 Cholesky 最小对角/失败记录。
- 独立 torch 隐式梯度验证：与 3.3 相同 torch 路径（ZFM 自由块 C/b/r/tau，其余固定），逐坐标判定使用同一
  `TORCH_ATOL=1e-2, TORCH_RTOL=1e-5`，并要求 `torch g_z <=1e-8`、Hessian 与 logdet 对照在上限内。
- 全 73 维 FD 验证：
  - 紧模式容差同上；扰动模式 warm-start 自 tight mode；接受成功判定：有限 z、有限目标、block Cholesky 成功（无 jitter）、
    模式 `converged=true` 或有限且 `max_grad<=1e-10`（若仅因 `max_iter` 但梯度已达标，必须原样记录 `reason=max_iter`）。
  - 坐标 epsilon 递增搜索表：`[1e-8, 1e-7, 1e-6, 1e-5]`；每坐标取首个两侧均可接受且
    `|f(θ+εe_j)-f(θ-εe_j)| >= 1e-8` 的 epsilon。所有更早尝试的拒绝原因（非收敛、exception、Cholesky 失败、
    objdiff 过小）逐条保存。若四个 epsilon 均失败则记录坐标失败，门失败。
  - 逐坐标判定：`|fd - g_tight| <= FD_ATOL + FD_RTOL * |g_tight|`，`FD_ATOL=1e-2`, `FD_RTOL=1e-3`；
    73/73 坐标必须通过且有限。
  - 额外预注册多尺度敏感性格：对代表坐标 `[16,52,64,72,63]` 在固定 epsilon `[1e-6,1e-7,1e-8,1e-9]`
    不做提前停止地计算，记录成功/失败、Cholesky exception 消息、Newton 迭代/最大梯度与 FD 值/相对差。
  - 默认模式容差说明：记录默认模式与 tight 模式 `z` 差、`g_imp` 量级与 Hessian 最小特征值，说明默认容差在近奇异方向
    的残差放大；不得仅以冻结模式的 FD 作为总导数参考。
- 保留 v1 FAIL：v2 不重跑 v1 拟合、不放宽 v1 KKT/tolerance、不改变 v1 FAIL。ZFM 在 v2 中只作为失败点 replay。

### 3.5 P0-COV（G 完整解析协方差）

- 实现完整解析联合协方差 `cov_full`（`H*m × H*m`），支持 `nb` 与 `poisson`：
  - 均值 `E[λ_{h,i}]`、同时间协方差 `Cov(λ_{h,i}, λ_{h,j})` 使用 GH 阶数 `G_COV_GH_ORDER=32`；
  - 跨时间状态交叉协方差通过 `A^{|h-k|}` 与 `P_{min(h,k)}` 计算，再以 GH 计算 `Cov(λ_{h,i}, λ_{k,j})`；
  - 条件噪声仅加到对角 `(h,i)==(k,j)`：Poisson `E[λ]`，NB `E[λ]+E[λ²]/r_i`；
  - 累计 `H=8` 协方差为所有 `(h,k)` 块之和。
- 验证（固定合成参数，NB 与 Poisson 两族）：
  - 对称性：`max|S-Sᵀ| <= 1e-10 * max(1, max|S|)`；
  - PSD：`min_eig >= -1e-10 * max(1, max_eig)`；
  - 对角条件噪声只出现在匹配 `(h,i)`：与纯 λ 协方差相比，非对角差矩阵严格为 0（容差 `1e-12*scale`）；
  - 对角元等于混合分布方差 `Var(E[Y|z])+E[Var(Y|z)]`（相对容差 `1e-10`）；
  - GH 阶数收敛：order 32 与 order 96 参考比较，全协方差与累计协方差 `rel_frob <= 1e-4`，均值最大差 `<=1e-5`；
  - 独立固定种子 Monte Carlo（`N=200000`, seed `20261221`）：全协方差 `rel_frob <= 0.08`、累计 `rel_frob <=0.05`、
    均值归一化最大误差 `<=0.10`；原始 MC 均值/协方差样本量固定，不丢弃样本；
  - 累计 `H=8` 结果对称有限 PSD；所有结果写入新 `results/magi_hg/etgi_v2_g_eval.json`；
    不修改 v1 G JSON，v1 G 仍 blocked。
- 数值积分实现细节：对 `eta=tau` 的平滑链接使用 v2 单一平滑 `exp_linear`；二维 GH 使用
  `roots_hermitenorm` 权重归一化，相关矩阵 `rho` 夹在 `[-1,1]` 仅作为数值积分协方差映射（记录最大违规）；
  不对观测计数、MC 样本或协方差做截断/丢弃。

### 3.6 P0-SCORE / validation

- 评分产物：`results/magi_hg/etgi_v2_p0_score.json`；验证产物：`results/magi_hg/etgi_v2_validation.json`。
- 必须包含：`schema`, `protocol_sha256`, `design_sha256`, `all_finite`, `real_panel_joint_fit_authorized=false`,
  `real_panel_joint_fit_executed=false`, `scored=false`, `promotion="none"`, v1 preserved 状态与 v2 P0 门状态。
- 严格有限扫描：所有 v2 JSON 不得出现 NaN/Infinity token；任何失败/非有限/拒绝记录必须以显式字段保留，
  不得替换为 0、删除或改写成通过。
- validation 检查 protocol/design SHA、frozen 历史 SHA 未变、v1 评分仍 FAIL/blocked、P0 各产物完整且门状态一致、
  未执行 P1/P2（无新真实数据 fit 产物）、未授权真实面板联合拟合、无 promotion。
- 只有 P0 全部门通过才可进入后续 D1 合成恢复；失败则记录明确失败门并停止后续阶段。

## 4. v2 产物与命名空间

- 文档：`docs/MAGI_HG_ETGI_V2_DESIGN.zh-CN.md`、`docs/MAGI_HG_ETGI_V2_EXPERIMENT_PLAN.zh-CN.md`。
- 冻结脚本：`scripts/magi_hg_etgi_v2_freeze_protocol.py`。
- 协议：`results/magi_hg/etgi_v2_protocol.json`。
- 代码：`experiments/magi_hg_round/etgi_v2_common.py`, `etgi_v2_laplace.py`,
  `etgi_v2_p0_grad.py`, `etgi_v2_p0_link.py`, `etgi_v2_g_eval.py`, `etgi_v2_score.py`。
- 结果：`results/magi_hg/etgi_v2_p0_grad.json`, `results/magi_hg/etgi_v2_p0_link.json`,
  `results/magi_hg/etgi_v2_g_eval.json`, `results/magi_hg/etgi_v2_p0_score.json`,
  `results/magi_hg/etgi_v2_validation.json`。
- 新文件只增不改；所有写入使用原子有限安全检查；临时诊断脚本不进入仓库。

## 5. 固定常量与阈值（P0 预注册）

- 模式：默认 `C.D_MODE_GRAD_TOL=1e-7`, `C.D_MODE_TOL=1e-9`, `max_iter=400`（仅 replay 对照）；
  tight `MODE_TIGHT_GRAD_TOL=1e-13`, `MODE_TIGHT_STEP_TOL=1e-15`, `MODE_TIGHT_MAX_ITER=150`,
  `MODE_ACCEPT_MAX_GRAD=1e-10`。
- FD：`FD_EPS_SCHEDULE=[1e-8,1e-7,1e-6,1e-5]`，`FD_OBJ_DIFF_FLOOR=1e-8`，`FD_ATOL=1e-2`, `FD_RTOL=1e-3`；
  多尺度敏感坐标 `[16,52,64,72,63]`，epsilon `[1e-6,1e-7,1e-8,1e-9]`。
- Torch：`TORCH_ATOL=1e-2`, `TORCH_RTOL=1e-5`, `TORCH_MODE_GRAD_MAX=1e-8`,
  `TORCH_H_ABS_TOL=1e-5`, `TORCH_LOGDET_REL_TOL=1e-8`, `TORCH_LINK_WIDTH=0.05`。
- 链接：`EXP_LINEAR_SMOOTH_WIDTH=0.05`；C1 重算容差 `1e-8/1e-8`；C1 网格 `origins=[0,59]`, `horizons=[0,3]`。
- 协方差：`COV_GH_ORDER=32`, `COV_GH_REF_ORDER=96`, `COV_MC_N=200000`, `COV_MC_SEED=20261221`,
  `COV_H=8`，对称/PSD `1e-10`，GH 收敛 `rel_frob=1e-4` / 均值 `1e-5`，
  MC `full rel_frob=0.08` / `cum rel_frob=0.05` / `mean normalized max=0.10`。
- 所有 v2 代码在 P0 阶段禁止调用真实数据重新拟合/优化器实验 API；允许读取 v1 保存参数与计数矩阵用于审计。

## 6. 设计修改记录（v2 rationale）

- R1：v1 C2 FAIL 冻结；v2 不改阈值/预算，单独 replay 定位梯度问题。
- R2：v1 默认模式容差过松在 ZFM 近奇异 Hessian 方向放大隐式项；v2 使用 tight 模式 + 独立 torch 隐式校验，
  不以冻结模式 FD 作为总导数参考。
- R3：v1 smooth/exact 混用；v2 在审计前冻结单一平滑链接，exact 仅作历史对照。
- R4：v1 G `_cov_pack` 对角近似缺少同时间/跨时间 λ 协方差；v2 实现完整联合协方差并用 GH/MC 独立验证。
- R5：P0 全部通过前不进行 P1/P2；v2 不 promotion。
