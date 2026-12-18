# MAGI-HG M6-3｜α-free PEM 重拟合审计（Alpha-Free PEM Refit Audit）设计稿

| 项目 | 值 |
|---|---|
| 性质 | 设计稿（纯仿真；零真实数据接触）；`scored=false` · `promotion="none"` |
| 状态 | 设计冻结前草案 v1（协议 SHA-256 先于执行冻结） |
| 动机 | 用户审计建议：现有 matched-PEM 冻结线性增益 $a$ 为线性基拟合值、仅拟 $d$，无法完全排除“基础线性参数估计误差与非线性补偿之间的交互”。本轮将线性增益 $\alpha$ 自由化重拟合，做严格嵌套模型比较，以检验幻影/功效结论是否对“$\alpha$ 误固定”敏感。 |
| 前置 | `results/magi_hg/m6_audit_v2_analysis.json`（特异性审计 v2 归档）；`docs/MAGI_HG_M6_SPECIFICITY_AUDIT_DESIGN.zh-CN.md` |
| 归档约定 | 负结果同等归档；全部端点预冻结；对比表端点对端点引用 v2 归档 |

## 1. 动机与用户审计原文

用户审计建议原文：

> 将 $f(z)=\alpha z+d(\tanh z - z)$ 作为候选参数化，在两种推断机器（laplace/grid）中均允许 $\alpha$ 自由估计，并比较 $d=0$ 与 $d\neq 0$ 的严格嵌套模型。动机：现有 matched-PEM 冻结 $a$ 为线性基拟合值、仅拟 $d$，不能完全排除“基础线性参数估计误差与非线性补偿之间的交互”。

M6 特异性审计 v2 结论（已归档）：

- 线性真值面板、ridge=10 主端点：Laplace 臂 $\Delta$ 中位 $-0.00218$（幻影，5/5 种子负）；网格臂 $\Delta$ 中位 $+0.00048$（近零，1/5 种子负）；满足“网格精确推断下幻影消失”。
- 非线性真值面板、ridge=10：matched-PEM 功率未存活（Laplace 中位 $-0.00128$、仅 3/5 种子负；网格中位 $+0.00103$、仅 2/5 种子负；oracle 功率中位分别 $-0.00334$ / $-0.00245$）。
- 算子误差 E3（ridge=10）：线性真值 $a\_err$ 中位 $+0.0329$（两臂相同）；非线性真值 $d\_err$ 中位 Laplace $+0.1758$、网格 $+0.1855$（$d_{\text{true}}\in[0.15,0.30]$，即 $|\hat d|$ 远小于真值），$a\_err$ 中位 $+0.0529$。

原有 matched-PEM 层把 $a$ 固定为线性基拟合值（`fit_linear_base_k1`），只优化标量 $d$。若线性基拟合的 $a$ 存在系统偏差，则 PEM 的非线性 $d$ 可能部分吸收该偏差，导致“幻影/功效/算子误差”三端点的归因不纯。本轮即针对这一交互做阴性可控的修订检验。

## 2. 与 v2 审计的差异表

| 维度 | v2 审计（归档） | α-free 修订（本轮，新建文件） |
|---|---|---|
| 线性增益 | 冻结 $a=\mathsf{linp}_A$（线性基拟合） | $a_{\text{total}}$ 自由估计；ridge 仅罚 $d$，不罚 $a_{\text{total}}$ |
| PEM 参数向量 | 标量 $d$ | $x=[a_{\text{total}}, d]$，双起点 $x_0=[\mathsf{linp}_A,0]$ 与 $x_0=[0.95,0]$ 取优 |
| 嵌套比较 | 仅全模型 | 每 cell 内加 $d=0$ 受限模型（$a_{\text{total}}$ 仍自由 PEM 拟合），维度差 1 |
| 参数化报告 | $(a_{\text{fix}}, \hat d)$ | $\alpha = a_{\text{total}} + d$；报告 $(\hat\alpha, \hat d)$ 及 $\hat a_{\text{total}}$ 分解 |
| oracle 层 | 真值参数仅打分 | 不变（真值参数，参照噪声地板） |
| 面板/种子/几何/ridge/拒绝采样/打分 | v2 冻结 | 逐位一致，复用冻结函数；G2 网格密度抽查引用归档不重做 |
| 协议/脚本 | `m6_audit_v2_protocol.json` 等 | 新建 `scripts/magi_hg_m6_3_alpha_free_freeze_protocol.py` 及结果 `results/magi_hg/m6_3_alpha_free_*` |
| 原始冻结文件 | `m6_audit_run.py` / `m6_audit_grid.py` / `m6_pem.py` / `m6_pem_fast.py` | 原样保留、只读复用纯函数；新建兄弟文件 |

## 3. 数学参数化与严格嵌套推导

候选参数化：

$$f(z) = \alpha z + d(\tanh z - z).$$

恒等改写：

$$f(z) = \alpha z + d\tanh z - d z = (\alpha - d) z + d \tanh z.$$

现有实现 `transition_matrix(a, d, Q, z, dz)`（`experiments/magi_hg_round/m6_audit_grid.py:40-46`）使用

$$f(z)=a_{\text{total}} z + d\tanh z.$$

因此两参数化完全等价，仅需映射：

$$a_{\text{total}} = \alpha - d \quad\Longleftrightarrow\quad \alpha = a_{\text{total}} + d.$$

真值生成：仿真以 $f(z)=a_{\text{true}} z + d_{\text{true}}\tanh z$ 直接给出 $(a_{\text{true}}, d_{\text{true}})$，故在 $(\alpha,d)$ 参数化下

$$\alpha_{\text{true}} = a_{\text{true}} + d_{\text{true}},\qquad d_{\text{true}}\ \text{不变}.$$

线性真值面板 $d_{\text{true}}=0$，则 $\alpha_{\text{true}}=a_{\text{true}}$；非线性面板 $d_{\text{true}}\in[0.15,0.30]$（符号随机），$\alpha_{\text{true}}=a_{\text{true}}+d_{\text{true}}$。

嵌套性质：$\tanh z - z$ 在 $z=0$ 处值 0、一阶导数 $\operatorname{sech}^2 0-1=0$，二阶项起主导。故

- $\alpha = \partial f/\partial z|_{z=0}$ 是原点处纯线性增益（斜率）；
- $d$ 是纯非线性增量，不改变原点线性斜率。

$d=0$ 恰好退化为线性模型 $f(z)=\alpha z$，全模型与受限模型严格嵌套（参数维度差 1，落在边界 $d=0$）。这使“$d=0$ 边界似然比”具有清晰含义：按 Self–Liang 混合卡方（50:50 $\chi^2_0$ 与 $\chi^2_1$）作描述性说明；**不做正式检验裁决**，主端点仍是 held-out NLL 差。

## 4. 分层设计

沿用 v2 三档结构，仅替换 matched-PEM 层：

1. **oracle 层（不变）**：参数为真值（线性真值 $d=0$；非线性真值 $d=d_{\text{true}}$），仅用两推断机器打分，不拟合；作为噪声地板与功率参照。
2. **matched-PEM-αfree 层（替换 d-only）**：线性基拟合 `fit_linear_base_k1(Yfit)`（`m6_audit_run.py:95`）给出并**冻结** $Q,C,b,\mu_0,V_0$；优化向量 $x=[a_{\text{total}}, d]$，目标为

   $$\mathcal{J}_{\text{ridge}}(x) = -\big(\mathrm{pll}(a_{\text{total}}, d) - \mathrm{ridge}\cdot d^2\big),$$

   其中岭项**只罚 $d$、不罚 $a_{\text{total}}$**。双起点：

   - $x_0^{(1)}=[\mathsf{linp}_A, 0.0]$；
   - $x_0^{(2)}=[0.95, 0.0]$。

   两起点均以 L-BFGS-B（数值差分，`eps=1e-6`，沿用 v2 的 `maxiter=200, ftol=1e-9, gtol=1e-5, maxfun=30·maxiter`）求解，取目标值更小者。起点 2 的 0.95 取真值区 $a\sim U(0.93,0.97)$ 的分布中值，避免仅依赖线性基拟合点。
3. **嵌套受限层（新增）**：同一 cell 内拟合 $d=0$、$a_{\text{total}}$ 自由的单参数模型（同一目标去掉岭项，即 $\mathcal{J}=-\mathrm{pll}(a_{\text{total}},0)$，仍用上述双起点取优）。记全模型为 NLfit，受限模型为 LINfit-d0-αfree。

**明确的范围限制（写入协议）**：$Q,C,b,\mu_0,V_0$ 仍冻结在线性基拟合值。线性**观测**参数（$C,b$）与初始化参数的误差交互**不在本轮检验范围**；本轮只检验动力学线性增益 $\alpha$ 的自由化。

## 5. 预冻结端点与判定规则

**共同定义**：每 cell、每推断机器（laplace / grid）、每 ridge：

$$\Delta = \mathrm{NLL}(\text{NLfit}) - \mathrm{NLL}(\text{LINfit-d0-αfree}),$$

其中 NLL 为 held-out（eval 400 步）精确网格滚动打分，沿用 `score_pair`（`m6_audit_run.py:226`）的主打分路径（grid-exact rollouts），MC 参考次要。按推断机器分层，主 ridge=10，全 ridge∈{1,10,100} 报告。

### 5.1 E1af（线性真值幻影）

- 线性真值面板（$d_{\text{true}}=0$），报告 $\Delta$ 的种子中位数、负值种子数、逐种子序列。
- 幻影定义沿用 v2：$\Delta < 0$（NL 优于 LIN）。幅度用 $|\Delta|$ 比较。
- **判定（预冻结）**：
  - 判据作用于**表现幻影的臂**（v2 归档中为 laplace 臂，中位 $-0.00218$；grid 臂归档中位 $+0.00048$ 本已无幻影，作为推断对照层报告，不参与缩减判定）：若该臂幻影幅度相对 d-only 归档缩减 $\ge 80\%$，或符号翻正 → 支持“幻影由 $\alpha$ 误固定补偿驱动”；
  - 若幻影依旧 → 幻影与 $\alpha$ 固定无关，机制归因收窄到滤波残差本身;
  - 功效侧联动解读：若 E1af 幻影消失且 E2af 真优势存活率相对 d-only 归档上升 → $\alpha$ 固定同时解释了幻影与功效失败；若幻影消失但功效仍不存活 → PEM 辨识失败独立于 $\alpha$ 固定（增益-非线性联合不可辨识），结论更强。

### 5.2 E2af（非线性真值功效）

- 非线性真值面板（$d_{\text{true}}\in[0.15,0.30]$），同 $\Delta$。
- **真优势存活标准（沿用 M6 审计，预冻结）**：种子中位数 $\le -2\times10^{-4}$ 且多数种子（$\ge 3/5$）为负。

### 5.3 E3af（算子误差，α 参数化）

- 以 $\alpha$ 参数化报告算子误差，同时给出 $a_{\text{total}}$ 分解：
  - $\hat\alpha = \hat a_{\text{total}} + \hat d$，$\alpha_{\text{true}} = a_{\text{true}} + d_{\text{true}}$；
  - $\alpha\_err = \hat\alpha - \alpha_{\text{true}}$，$d\_err = \hat d - d_{\text{true}}$，$a\_err = \hat a_{\text{total}} - a_{\text{true}}$；
  - 注意 $a\_err + d\_err = \alpha\_err$（恒等，可作一致性断言）。
- 延续 `operator_error`（`m6_audit_run.py:189`）的平稳测度加权 MSE 与符号对齐/标准化规范；增加 $(\hat\alpha\ \text{vs}\ \alpha_{\text{true}})$ 曲线误差报告。线性真值 $d_{\text{true}}=0$ 时 $\alpha_{\text{true}}=a_{\text{true}}$。
- 受限模型 $d=0$ 的算子误差亦报告（$\hat\alpha=\hat a_{\text{total}}$）。

### 5.4 对比表（d-only 归档 vs α-free 新鲜，端点对端点）

| 端点 | d-only 归档（v2，ridge=10） | α-free 本轮（ridge=10） |
|---|---|---|
| E1 线性真值 $\Delta$ 中位（laplace） | $-0.00218$（5/5 负） | 待测（预冻结判定见 5.1） |
| E1 线性真值 $\Delta$ 中位（grid） | $+0.00048$（1/5 负） | 待测 |
| E2 非线性真值 $\Delta$ 中位（laplace） | $-0.00128$（3/5 负） | 待测（存活标准见 5.2） |
| E2 非线性真值 $\Delta$ 中位（grid） | $+0.00103$（2/5 负） | 待测 |
| E3 线性真值 $a\_err$ 中位 | $+0.0329$（两臂同） | 待测（报告 $\alpha\_err$ 与 $a\_err$） |
| E3 非线性真值 $d\_err$ 中位（lap / grid） | $+0.1758$ / $+0.1855$ | 待测 |
| E3 非线性真值 $a\_err$ 中位 | $+0.0529$（两臂同） | 待测 |

对比表按端点、ridge、推断机器三向对齐；负结果与阳性结果同等完整归档（`results/magi_hg/m6_3_alpha_free_analysis.json` 及逐 cell JSON）。

## 6. 改造点清单（文件:行号级）

所有新建文件位于 `experiments/magi_hg_round/`，不修改冻结文件。

1. **Laplace 快速目标需扩展支持 $a_{\text{total}}$**：
   - `experiments/magi_hg_round/m6_pem_fast.py:164-168`：`pem_predll_fast(Dvec, base, Y, dt, shape)` 直接把 `base['A']` 传入 `filter_predll_nb`（`m6_pem_fast.py:167`），$a$ 写死在 base 中。需新增参数化版本（新文件或兄弟模块），签名允许同时传 $a_{\text{total}}$ 与 $d$（例如 `pem_predll_fast_ad(a_total, d, base, Y, dt, shape)`）。`ukf_predict_nb`（`m6_pem_fast.py:33-65`，预测步 `fpts = pts @ A.T + np.tanh(pts) @ D.T`）的组合语义为 $Az + D\tanh z$，故直接传 `A = [[a_total]]`、`D = [[d]]` 即得 $a_{\text{total}} z + d\tanh z$，与 `transition_matrix` 完全一致，无需任何变换；$\alpha = a_{\text{total}}+d$ 仅用于报告映射。扩展不得改变原 `pem_predll_fast` 行为；注意 numba 首次编译开销。
   - `experiments/magi_hg_round/m6_pem.py:150-156`（`pem_objective`）与 `:159-185`（`fit_pem_nl`）：v2 的 ridge 罚 `np.sum(x*x)` 且 `x0=zeros`。新函数 `fit_pem_nl_ad` 实现双参数目标，岭项仅 `ridge_d * d**2`，双起点取优；保留原 `fit_pem_nl` 不动。
2. **Grid 路径天然支持**：`m6_audit_grid.py:163-191` 的 `_pem_filter_core_numba(ll_tab, Tmat, prior)` 已按 `Tmat` 参数化；`m6_audit_grid.py:211-227` 的 `pem_predll_grid` 目前从 `base_params['A']` 取 $a$（`:217` 调 `transition_matrix`）。新函数 `pem_predll_grid_ad(a_total, d, base_params, Yfit, dt, z, dz, ridge, ll_tab=None, prior=None)` 把 `transition_matrix(a_total, d, Q, z, dz)` 作为参数传入，岭项仍只罚 $d$，复用同一 `_pem_filter_core_numba` 与预计算 `ll_tab`/`prior`。
3. **新 runner 与拟合器**：新建 `experiments/magi_hg_round/m6_audit_run_af.py`（复用 `m6_audit_run.py` 冻结常量 `T_SIM, FIT_SPLIT, N_SIM, DT, HORIZON_BINS, N_ORIGINS, ORIGIN_SPACING_BINS, N_GRID_MAX, GRID_ZMAX, GRID_M, RIDGES, SIM_SEED_LINFIT, VAR_FLOOR`、`make_truth_k1`、`simulate_regime_checked_k1`、`fit_linear_base_k1`、`score_pair`、`score_pair_mc`、`operator_error`、`with_d`、`lin_of`、`make_grid`、`transition_matrix`；参照 `m6_audit_run.py:102-124` 的 `fit_pem_grid` 与 `:247-345` 的 `run_cell` 新建 α-free 版本）。
   - 新 `fit_pem_grid_ad` / `fit_pem_lap_ad`：双起点 $[ \mathsf{linp}_A,0]$ 与 $[0.95,0]$，L-BFGS-B 数值差分（`eps=1e-6`），取目标较小者；
   - 每 ridge 额外拟合 $d=0$ 受限模型（$a_{\text{total}}$ 自由，双起点取优）；
   - 记录 $a_{\text{total}}, d, \alpha=a_{\text{total}}+d$、收敛诊断、`nfev`/`nit`/`fit_seconds`；
   - 每 cell 的 `linfit`、oracle、regime、`truth_params` 与 v2 一致并记录 `protocol_sha256`。
4. **冻结脚本**：新建 `scripts/magi_hg_m6_3_alpha_free_freeze_protocol.py`（参照 `scripts/magi_hg_m6_audit_freeze_protocol_v2.py:1-40` 的风格）：写入 `results/magi_hg/m6_3_alpha_free_protocol.json`，冻结种子 `[101,202,303,404,505]`、ridges `(1,10,100)`（若执行降载触发则按第 8 节规则记录冻结后修订）、面板几何、regime 拒绝窗 $3\le |z|_{\max}\le 6$ 且 $8\le y_{\max}\le 150$、全部端点与判定阈值、`scored=false`、`promotion="none"`，并计算协议文件 SHA-256 先于执行写入结果。
5. **结果文件**：`results/magi_hg/m6_3_alpha_free_cells/`（逐 cell）与 `results/magi_hg/m6_3_alpha_free_analysis.json`（端点汇总与对比表）。不触碰 `results/magi_hg/m6_audit_v2_analysis.json`。

## 7. 验收门（预冻结）

- **(a) 线性真值 sanity（不门控，仅报告）**：α-free 的 $d=0$ 受限模型在线性真值上 PEM 拟合应恢复 $\hat d\approx 0$（受限模型按定义 $\hat d=0$），且 $\hat\alpha$ 接近线性基 $a$（即 $|\hat\alpha-\mathsf{linp}_A|$ 小）。报告其分布，不设通过阈值。
- **(b) bitwise 复用验证（门控）**：α-free 复用的仿真面板与 v2 归档对应 cell 的 `Yfit`/`Yev` SHA-256 逐位一致（相同种子流构造必须逐位相同）；否则复用构造有误，停止并修正后重跑。SHA 记录在每 cell JSON 与汇总中。
- **(c) 数值归一化（门控）**：grid 路径滤波分布归一化误差 $<10^{-9}$（逐时间步检查 `_pem_filter_core_numba` / `filter_exact` 的后验和偏离 1；`m6_audit_grid.py:63-89` 的滤波与 `:163-191` 的 numba 核心均须满足）。同时 nll 有限、无 NaN/inf。
- **G2 网格密度**：不重做，引用 v2 归档（`gate_G2`）；若需要仅作附录引用。

## 8. 降载决策流程（执行前强制计时）

1. 在独立临时目录做单 cell 单 ridge 计时：seed 101、linear truth、ridge=10，分别测 laplace 与 grid 的 α-free 双参数拟合（含双起点、收敛）与 $d=0$ 受限拟合、打分，各记录 wall-clock 秒数（分开记 numba 编译首启与稳态）。
2. 按测量外推全量：$30\ \text{cells}\times 3\ \text{ridges}\times 2\ \text{machines}$（5 种子 × 2 真值 × 3 ridge）。写入 `results/magi_hg/m6_3_alpha_free_timing.json`。
3. **触发阈值（预冻结）**：若外推总 CPU 时间 $>90$ 分钟，触发预冻结降载二选一（按顺序优先级，不做临时裁量）：
   - 方案 A：ridge 网格缩到 `(1, 10)`（保留主 ridge=10 与弱脊对照）；
   - 方案 B：种子缩到 `[101, 202, 303]`（保留 3 种子，报告“多数种子”口径同步为 $\ge 2/3$ 负）。
   若单独方案 A 仍超时，再叠加方案 B；决策结果写入协议修订并重新计算 SHA-256，再启动执行。**不预先选定降载方案**；触发与否由上述计时输出决定。
4. 若外推 $\le 90$ 分钟，按全量执行，不降载。

## 9. 预算估计

- 每 eval 成本：L-BFGS-B 数值差分对 2 参数每步约 3 次全滤波（2200 步）目标评估（laplace numba 内核或 grid 矩阵-向量乘 241 维）；加上双起点和 $d=0$ 受限模型（1 参数 2 次 eval/步），单 cell 单 ridge 约 $2\times$（拟合次数）$\times$（数十至百次迭代）× 3 次评估 × 2200 步，另加打分（9 原点 × horizon 20 的精确网格滚动）。
- 参考基线：v2 归档单 cell 约为秒级到十秒级；α-free 因参数翻倍、双起点、新增受限拟合，预计单 cell 单 ridge 约为 v2 的 $4\sim6$ 倍。全量 150 次拟合（30 cell-ridge-machines）粗估在若干分钟至约 1 小时 CPU 量级；**精确数字以第 8 节单 cell 计时为准**，不在此预先承诺。
- numba 首次编译开销单列，不折入稳态外推；grid 路径注意预计算 `ll_tab`、`prior` 复用（每 cell 一次），避免每次目标评估重算发射表。

## 10. 边界与不做清单

- 纯仿真；零真实数据接触；`scored=false`，`promotion="none"`；负结果同等归档。
- 不修改任何冻结文件：`m6_audit_run.py`、`m6_audit_grid.py`、`m6_pem.py`、`m6_pem_fast.py`、`m6_plds.py`、`results/magi_hg/m6_audit_v2_*` 原样保留。
- 不检验线性观测参数（$C,b$）与初始化 ($\mu_0,V_0$) 的误差交互；它们仍冻结在线性基拟合。
- 不检验 $Q$ 的自由化（$Q$ 仍冻结）。
- 不做正式统计检验裁决（$d=0$ 边界似然比仅按 Self–Liang 混合卡方描述）；主端点为 held-out NLL 差。
- 不重做 G2 网格密度抽查（引用归档）。
- 不扩充种子/面板/几何/regime 拒绝窗/打分路径；与 v2 逐位一致。
- 协议 SHA-256 须先于任何执行写入；执行前强制计时与降载决策按第 8 节流程留痕。
