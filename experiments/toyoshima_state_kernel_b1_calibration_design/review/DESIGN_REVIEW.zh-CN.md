# B1 状态闭合区分校准设计审查

_范围：对候选 README、实验卡与机器协议作一次有界数学/设计审查；本审查不授权执行。_

---

## 🔍 审查结论

两张卡的核心解析构造成立。**最终审阅状态：设计已定稿，可供后续实现参考。**以下关闭记录依据主协调助手本轮对修订版 README#2603、实验卡#CAFF、相关协议字段与 `design_checks.json#230F` 的核对证据；本次没有重新审查候选文件或重跑检查。初审的 6 项问题均已对应解决，见逐项记录。

本轮仍仅限设计，不自动授权实现、模拟或训练；`execution_release=false`。该状态也不授权生成轨迹、真实数据解码、replay 或实验；任何执行仍需独立明确 release。未读取 stimulus payload。

| 初审项 | 状态 | 关闭依据 |
|---|---|---|
| B1-CAL-1 输入路径 | 已解决 | record 6/4 stimulus 的 path、bytes、SHA 与只读 metadata source identity 匹配；payload 未加载。 |
| ΔNLL 符号与条件期望 | 已解决 | `comp−direct` 统一；保留依赖 `rho` 的 conditional KL，另列 stationary expected gap。 |
| Oracle 数值容差 | 已解决 | `abs(log-density difference)≤1e−10` 锁定为 numeric-only gate。 |
| 样本量极限措辞 | 已解决 | 已更正为“趋于无穷”。 |
| C2 跨臂判读 | 已解决 | 预定 `g`、独立臂 MCSE、R=100、failure-not-estimable 与单臂频率 MCSE 边界齐全。 |
| 有限 excess log-score | 已解决 | 明确有限值可为负，并与 analytic/population expected KL 区分。 |

审查对象：[README](../README.zh-CN.md)、[实验卡](../EXPERIMENT_CARDS.zh-CN.md)、[机器协议](../protocol.json)。参考的 B1 输入/模型契约：[B1 模型协议](../../toyoshima_state_kernel_b1_design/model_protocol.json)；未重新审计旧实现或结果。

## 📋 初审问题历史与关闭记录

以下各项保留初审问题与推导；标题状态及上表记录关闭结论，不代表仍待修订。

### 1. B1-CAL-1 必须使用并只读固定原 B1 输入路径 — 已关闭

实验卡 L40 与 `protocol.json` `/shared_design/nominal_input/synthetic_full_path` 将 `u_nom(t)` 定为 `sin(phi(t))`。这与既有 B1 协议要求逐行保留原始 `stored_nominal_input` 不同；而 CAL-1 的 `G` 又是从使用该原输入路径拟合的 `state_h` 头反推出来的。因此目前的闭合正对照虽然是数学上有效的已知路径 DGM，却不是对本轮 B1 原路径上的校准，不能把其结果称作匹配原 B1 输入路径的校准。

冻结前应在卡片与 JSON 中改为引用现存 record `6`/`4` 的 `stored_nominal_input`，记录只读元数据路径与 SHA-256，并规定授权执行时读取该既有数组；**本设计审查不读取数值 payload**。卡片和 README 需同步说明这项来源约束。B1-CAL-2 的有限谐波 `m_t` 可保留；它不替代拟合器可用的已知输入路径。

### 2. B1-CAL-2 的 ΔNLL 符号和期望对象必须写成同一契约 — 已关闭

实验卡 L157 的表达式和数值采用 `ΔNLL = NLL_comp − NLL_direct`，但 L177 表格标题写成 `direct−composition`。主配对契约以及 JSON 其他位置均采用 `comp−direct`，故表标题会反转结果解释。JSON 中 `direct_vs_composition_expected_delta_NLL` 等字段名也应显式写出 `comp_minus_direct`，避免把零值或正值绑定到未定义方向。

对固定 `S_t,D`，令 `ρ=x_(t−h)−m_(t−h)`、`σ²=1−λ²`。应分别写清：观测到某个目标后的点态 log-score 差 `ℓ=NLL_comp−NLL_direct` 是随机量；其条件期望为

`E[ℓ | S_t,D] = KL(p_2h(·|S_t,D) || p_comp(·|S_t,D)) = ½[λ²||ρ||² − 3λ² − 3 log(1−λ²)]`。

再在平稳 `ρ∼N(0,I₃)` 的状态分布上平均，才得到

`E_S E[ℓ | S,D] = −(3/2)log(1−λ²)`。

因此 `λ=0` 时两 oracle 密度相同，点态 gap 为零；`λ=0.5` 的 `0.43152310867767135` 是平稳状态平均的**期望** gap，不是每个 origin、每条轨迹或每个观测都固定为该值。均值/协方差 KL 分量 `0.375` 与 `0.05652310867767135` 同样是状态平均分量。

### 3. Oracle gate 的浮点容差须从“建议”改为冻结数值规则 — 已关闭

实验卡 L131 仍称沿用 `1e−10` 为“建议”，而 JSON 已将其写成使用固定 K1 fixture 的数值检查。请在卡片和 JSON 一致锁定为 `1e−10` 的 log-density 数值容差，并明确比较量/条件（仅固定解析 oracle 实现检查）。它只能是浮点实现 gate，不能被解释为真实分布的科学等价界或跨模型接受阈值。

### 4. 修正样本量极限的反向措辞 — 已关闭

实验卡 L79 的“样本数趋于无”应为“样本数趋于无穷”。正则化/温度造成的非零总体 excess 不会因样本量趋于无穷而消失；当前措辞会把结论说反。README 与 JSON 中相应边界应继续保持一致。

### 5. 给 B1-CAL-2 预先指定跨臂量，并锁定独立臂误差解释 — 已关闭

目前“finite 没清楚分开则敏感度不足”的判读没有预先指定数值汇总，容易变成看图判断。对每个 `template × fold × K bracket`，先依冻结汇总规则在每个 replicate 得到一个 cycle-equal test `ΔNLL`，再固定报告

`g = mean_R(ΔNLL_{λ=.5}) − mean_R(ΔNLL_{λ=0})`

及其独立臂 Monte Carlo 标准误

`MCSE(g)=sqrt(s²_{.5}/R + s²_0/R)`，其中 `s²` 是各臂独立 replicate-level `ΔNLL` 的样本方差，`R=100`。

两臂独立生成流已在卡片和 JSON 中声明；这是以不使用 common random numbers 换取更简单、可审计种子命名的精度取舍。不得据此计算配对 MCSE，也不得把单臂 binary frequency 的最坏 `0.05` MCSE 套到两臂频率差上。继续报告两臂各自 replicate 分布；如报告频率差，应按独立臂误差处理。`g` 与 MCSE 是预先指定的描述性敏感度量，不设统一科学胜出阈值，也不要求拟合 `g=0.431523`。

### 6. 不把有限样本 excess log-score 当成逐条非负 KL — 已关闭

有限 replicate、origin 或 cycle 的 `NLL_law−NLL_true` 是抽样分数差，可能为负；不能逐行套用 population KL 的非负性作为 gate 或失败条件。只在固定真值与固定预测律下对目标分布取期望后，excess log-score 才等于 `KL(p_truth||q)≥0`。请在卡片与 JSON 输出说明中区分 analytic/oracle 或 population expected KL 与 finite sampled excess score，保留负的有限值与其汇总，不设逐 replicate 非负门。

## 📚 接受的推导与范围

### B1-CAL-1 闭合正对照

将 `t=r+29k` 分成 29 条 h 步链，并直接定义宏步 AR(2)：`x_(t+h)=b+A x_t+B x_(t−h)+G D_h(t)+ε_(t+h)`。在伴随矩阵 `F=[[A,B],[I,0]]` 稳定、残差状态初始化协方差 `P` 满足 `P=F P Fᵀ+W`、同一 residue 的创新块跨宏步独立时，给定同链 `S_t,D` 的两步 law 精确由两个 h 核组成。对目标顺序 `(x₂,x₁)`，其协方差

`[[Q+AQAᵀ, AQ], [QAᵀ, Q]]`

与 chained Gaussian 一致。`K⊗P` 的初始跨 residue 协方差及 `K⊗Q` 的同宏步噪声相关只改变 residue 间依赖；在宏步创新块独立且 oracle 只条件于同链 `S_t,D` 时，不改变该边际因子分解。把 native-frame VAR(2) 每 29 帧抽样并直接称为此状态的 Markov 模型则不成立，一般需要更多状态。

从保存的 K1 joint Gaussian 导出 `A,B,G,b,Q` 的条件化/输入缩放公式、保存温度对 `Q` 的作用、later segment 使用 `D_h(t+29)`，以及解析 oracle、总体 K1 shrinkage/expected calibration、有限候选选择三层分开报告，数学结构均成立。`η>0` 的总体联合协方差收缩一般会改变条件律；温度仅缩放方差，不能普遍消除均值偏差。总体温度网格校准是另一个确定性层，不等于有限 calibration 选择，也不等于 oracle。它不构成严格可加的 bias–variance 分解。

### B1-CAL-2 匹配的一步律与隐藏旧滞后

对每条宏步链，`r_(k+1)=λr_(k−2)+sqrt(1−λ²)ε_(k+1)` 在所声明初始分布下有单位边际方差，且相邻宏步 `r_k,r_(k−1),r_(k−2)` 独立。因此给定本链 `S_t,D`，两个 λ 臂的一步律确为 `N(m_(t+h),I₃)`；其 phase-indexed `S_t` 边际也相同。直接两步 law 在 `(x₂,x₁)` 顺序下的均值及协方差为

`(m₂+λρ,m₁)`，`diag((1−λ²)I₃,I₃)`，

而 reduced-state composition oracle 为均值 `(m₂,m₁)`、协方差 `I₆`。这是一项特定 lag-3 构造，不是“任意 AR(3) 都破坏 CK”的主张。跨 residue 的 `K⊗I₃` 与独立宏步块维持每条链的这些边际律；它们不意味着给定完整 interleaved raw past 时两臂同律。候选已把 oracle 条件集限定为同链 `S_t,D`，并明确不作 full-past 结论。

增广 `Z_t=(x_t,x_(t−h),r_(t−2h))` 后，oracle h 核保存所需旧 residual；组成后随机六维 `(x₂,x₁)` joint law 与同一增广初态下的直接真值一致。确定性 lag 复制不应作为 Lebesgue 密度坐标。这个 oracle 检查定位了所构造负对照的遗漏变量。

### 观测图、评分、重复与机器契约

按保存 chart 的逆变换构造 `Y=μ_src+Lx`，其中 `L=diag(s_src)V₃diag(sqrt(λ₃))` 满列秩；在无传感器噪声、rank-3 前缀且只保留三个正特征值时，训练前缀重拟 PCA3 是阶段内可逆仿射坐标变化。对同臂、同目标的 `ΔNLL` 和 `NLL_law−NLL_true`，共同 Jacobian 抵消；绝对 NLL 不跨图池化，ES/ED 只作臂内诊断、不跨图比较。候选采用这一限制且不增做 latent 重评分，正确。

README、卡片和 JSON 的 `DESIGN_ONLY_NOT_RUN`、`execution_release=false`、禁止解码/模拟/拟合/重放、h=29/2h=58、两折共同 stride-1 support、K/η/T 网格、native calibration、validation 选择、自由生成顺序、失败保留、R=100 独立完整数据集及无统一科学 pass gate 基本一致。K2 拟合 seeds 固定为 `0..7`，DGM/forecast 流按 card/template/replicate/arm/law namespaced，符合既有 B1 拟合器与避免旧 MC seed 碰撞的要求。单臂 binary frequency 的最坏 `MCSE=sqrt(0.25/100)=0.05` 数值正确，但仅适用于单臂频率估计。

## 🔢 数值核验与审查边界

确定性高斯代数核验（无轨迹、无随机抽样）：在 `λ=0.5` 时 `σ²=0.75`，真 direct 协方差为 `diag(0.75I₃,I₃)`，composition 协方差为 `I₆`，交叉块为零；平稳状态平均 KL 为 `−1.5 log(0.75)=0.43152310867767135`，分量分别为 `0.375` 与 `0.05652310867767135`。这是初审核验记录；所指 ΔNLL 符号与条件期望措辞问题已按顶部关闭记录修正。

未生成任何合成数据或轨迹，未拟合、未运行 Monte Carlo、未解码真实数据、未访问网络/安装依赖/Git；本次仅新增本审查文件。该审查不设统一科研胜出门；修正上述契约后，后续执行仍需另行授权。
