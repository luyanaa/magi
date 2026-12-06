# E6 命令几何实际结果

_2026-10-30；父级 GO 后执行的 command-only 连续时间设计审计。不是 E6 生物实验、神经输出分析或 transfer 结果。_

---

## 执行范围

实际结果文件：[command_geometry_result.json](command_geometry_result.json)，SHA-256 `533210035dd882e5b97ca8d38e8e92341fa14e38bfd439905e138b019710466a`。它绑定冻结 E6 协议、卡片、producer、schema 与 armed precompute manifest 的 SHA-256；完整矩阵、均值、原始/单位 L2 特征谱、所有 target `G_R` 矩阵及广义谱均以 JSON 为权威来源。未读入 `Y`、图像或采样时钟，未拟合 β、模拟响应或更改候选序列。

五个实际窗口为 source periodic/training-variable 各 `[420,960)` 540 s，target periodic/A/B 各 `[420,540)` 120 s。编码为 `u=(mM−50)/25`，滤波器从 session 0 的零态连续推进；二者是冻结软件约定，不代表物理神经初态。矩阵比较/PSD/广义谱容差按冻结卡片执行，没有事后阈值调整。卡片与代码没有重新生成或修改。

## 五个有限窗的秩与条件数

下表 `cond(G_raw/G_C/G_aug)` 是各未归一化矩阵的描述性条件数；`cond(R_raw/R_centered/R_aug)` 是单位 L2 Gram 在预定 rank=100 正谱支持上的条件数。原始条件数只在超过各自 PSD 技术界的支持上计算。括号中的秩按阈值系数 `10/100/1000 × p × ε64 × λmax` 顺序列出；所有五个 case 的 `R_raw` 与 `R_centered` 均为 `5/5/5`，`R_aug` 均为 `6/6/6`。

| case；窗口 | `cond(G_raw/G_C/G_aug)` | `cond(R_raw/R_centered/R_aug)` | rank (R_raw/R_centered/R_aug) |
|---|---:|---:|---|
| source periodic；540 s | 2,421.534 / 8,010.783 / 30,295.281 | 2,549.434 / 3,528.685 / 21,149.115 | 5/5/5；5/5/5；6/6/6 |
| source training-variable；540 s | 2,282.512 / 1,602.797 / 5,907.317 | 2,409.099 / 1,214.708 / 4,566.381 | 5/5/5；5/5/5；6/6/6 |
| target periodic；120 s | 2,421.534 / 8,010.783 / 30,295.279 | 2,549.434 / 3,528.685 / 21,149.113 | 5/5/5；5/5/5；6/6/6 |
| target heldout A；120 s | 2,238.994 / 1,554.278 / 5,730.517 | 2,357.232 / 1,217.842 / 4,491.159 | 5/5/5；5/5/5；6/6/6 |
| target heldout B；120 s | 2,198.664 / 1,367.740 / 4,991.892 | 2,335.268 / 1,122.507 / 3,956.580 | 5/5/5；5/5/5；6/6/6 |

完整原始特征 Gram 特征值与 `R_raw/R_centered/R_aug` 特征值、阈值和秩档位都保存在 JSON 的 `matrix_checks` 与 `spectral_diagnostics`。这些是指定有限命令窗的浮点秩/条件诊断；既不说明神经系数估计精度，也不构成统计功效或可检测性结论。

## 固定 60 s 周期时钟子空间

`G_R = ½∫₀⁶⁰ D(x)D(x)ᵀdx` 与中心化 `G_C` 的广义特征值给出各 resolved 系数组合在首 120 s 中无法由**任意固定 60 s 周期函数**解释的中心化形状能量比例。目标窗输出如下：

| target schedule | `||G_R||F` | resolved `rank(R_centered)` | `λ(G_R,G_C)` ascending |
|---|---:|---:|---|
| periodic bridge | `2.752951177916961×10⁻13` | 5 | `−9.057468×10⁻28, −4.983650×10⁻29, 2.447342×10⁻31, 1.278790×10⁻29, 1.307767×10⁻11` |
| heldout A | `32.080818696249` | 5 | `0.214227756, 0.249997881, 0.251146157, 0.484322140, 0.864943559` |
| heldout B | `31.658357116417402` | 5 | `0.220733863, 0.243649595, 0.250415015, 0.428522778, 0.884519750` |

A 与 B 的五个数值广义特征值均在 `[0,1]`；它们显示冻结输入滤波字典各个中心化方向均有非零的、clock-space 外几何分量。periodic 的微小负特征值绝对值小于预定广义技术界 `1.1102230246251565×10⁻13`，不能解释为负能量。其 `G_R` 有限历史残差**非零**，但在 binary64 中极端病态：PSD 界为 `3.0563897833923556×10⁻26`，只有最大特征值 `2.75295117791696×10⁻13` 超过该界；这不是 exact-rank 结论。另一个平方矩项 `G_R[f1,f1]` 因真实有限尾部平方而下溢，natural-log 绝对界为 `−901.38629436112`。没有把尾部裁剪或声明为精确零。

periodic 差分滤波初值与精确有限历史式的相对误差分别为：τ=1 s `3.859945×10⁻16`（δ420=`−3.693883×10⁻196`），3 s `7.346715×10⁻16`（`−7.174770×10⁻66`），10 s `6.638080×10⁻16`（`−2.720002×10⁻20`），30 s `9.582210×10⁻16`（`−1.933671×10⁻7`）；四个初值都在 binary64 中可表示。A/B `G_R` 和全部 `G_C−G_R` 的 PSD 检查均在各矩阵自身技术界内通过。完整矩阵与检查数据见结果 JSON。

冻结的**独立符号函数空间证明**另存于 [`../independent/PRESCORE_RANK_PROOF_REVIEW.zh-CN.md`](../independent/PRESCORE_RANK_PROOF_REVIEW.zh-CN.md)：预测 exact `rank(G_R,A)=5`、`rank(G_R,B)=5`、`rank(G_R,periodic)=4`，所有五个有限窗 `rank(G_C)=5`、`rank(G_aug)=6`。这是条件于冻结命令编码和零初态的解析结论，不是本次浮点矩阵秩，也不是实测 plant/神经秩；该推导由代理执行，不是外部人工审批。

## 独立第二数值实现回执

revision 4 的第二实现使用直接事件卷积与合并事件区间上的 128 点 Gauss–Legendre 积分；仅 direct-X phase-fold residuals 用 stdlib Decimal 80 位，按 `T=Decimal.from_float(node_t)`、`T+Decimal(60)`、整数命令边界/τ计算后转 Float64 外积。计算前绑定 checker SHA-256 `d63a30bfede23b37fe4b673fa41349be9a910c254e85b6c1fe0d606222a5d458` 与 proof SHA-256 `52ea9294a415945930be3445d34eaf918a7db72aeedbad955ad03c3b65cdbf0b`。结果 [`../independent/command_geometry_independent_result_revision4.json`](../independent/command_geometry_independent_result_revision4.json) SHA-256 `22f98fc9b8a97d9f8cac5695ae476665f69a5a859fdd1cebf3615694200227f3`；binding [`../independent/command_geometry_independent_result_revision4.json.binding.json`](../independent/command_geometry_independent_result_revision4.json.binding.json)；完整 diagnostics/comparison receipt [`../independent/command_geometry_independent_result_revision4.json.diagnostics.json`](../independent/command_geometry_independent_result_revision4.json.diagnostics.json) SHA-256 `d208a1056f7f4d1fa489641bcd4bf8b9545b854328724ff3e1f873bf3a0883a3`。

实际 CLI exit 0，overall `NUMERICAL_AGREEMENT`：self-audit 43 passed、0 mismatch、0 unresolved；五 case 的矩阵/谱/clock-geometry 比较均通过，1685/1685 数值项有限（两侧皆如此）。最大 Frobenius 差 `3.208633511439223×10⁻12`、最大相对 `G_R` 差 `8.252668718794927×10⁻15`、最大谱绝对差 `1.2356782264077992×10⁻13`。三个 target direct-X phase-fold 残差：periodic `1.8339263819544281×10⁻16`，A `3.7910141895469204×10⁻17`，B `1.1331100862175846×10⁻16`，均通过未放宽的 `1×10⁻9` 标准。独立 target 广义特征值为：periodic `−1.48287508×10⁻29, −4.84890718×10⁻31, 1.77475227×10⁻30, 1.25652586×10⁻27, 1.30776713×10⁻11`；A `0.214227756, 0.249997881, 0.251146157, 0.484322140, 0.864943559`；B `0.220733863, 0.243649595, 0.250415016, 0.428522778, 0.884519750`。比较使用矩阵/谱/几何数值准则而不要求 contract 描述字符串逐字相等；不比较特征向量符号/顺序。

rev4 的 direct-X phase-fold 精度修复只用于残差/外积审计，不改稳定差分滤波 Gram、积分节点、时钟、阈值或数据。τ=1 的极小平方尾在 Float64 外积仍可能下溢；其边界仍由独立 analytic log bound 报告，不声称 direct subtraction 捕获了所有显著位。rev3 超阈值结果及旧 checker/diagnostics 失败保留在复现 changelog；rev4 不代表神经/动物实验结果。
## 对迁移假说的判别边界

命令几何支持一个窄的前置判断：冻结 A/B 在指定首 120 s 上并非固定周期函数的输入几何别名；周期对照则存在仅因有限历史而来的微小非零尾部。故后续 E6 的 `H_transfer` 可检验为：在同 assay、因果在线 YFP/CFP 与同步实际命令/图像时钟条件下，由 source-training 动物冻结的输入模型能否在动物不重叠的 held-out A/B 同历史首 120 s 上，比冻结的 phase/clock 竞争器更好地预测**观测读出**。

若这种模型级优势可评估且出现，最多支持这个有限 predictor 的命令→可观测系统短时迁移；不能证明内在神经机制、固定共享核或输入必要性。若可评估但无优势，只削弱此冻结 predictor，不否定所有可能输入规律。若测量契约失败、事件/图像时钟不同步或读出不可估，则不能把它解释成零增益/无迁移。这里未选 A/B 胜者、未给科学 pass/fail 或功效门槛。

本命令几何不区分固定核与时间变化增益/适应状态、非线性响应、递送延迟/浓度差、报告器动力学、测量漂移或通道/身份误差；亦不验证 classical PE 对所有移动窗口的均匀性，也不自动满足 Willems finite-data WPE[^1]。相关公开证据、来源定位与可用数据限制见 [`../literature/EVIDENCE.zh-CN.md`](../literature/EVIDENCE.zh-CN.md)。

[^1]: Borghesi et al. (2025), “On Sufficient Richness for Linear Time-Invariant Systems,” arXiv:2502.04062, https://arxiv.org/abs/2502.04062.