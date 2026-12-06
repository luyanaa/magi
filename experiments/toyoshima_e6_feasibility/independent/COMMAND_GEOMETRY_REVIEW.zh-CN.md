# E6 命令几何独立复核（仅解析审查）

**状态：解析复核与独立 checker 已完成；数值 CLI 尚未运行。** 已只读查看当前 card、result schema 与 producer 源文件以对齐接口；checker 不导入/调用 producer 的 moments/statistics 函数，不读取/生成神经响应。

## 结论先行

给定本轮定义

\[
X(t)=[u(t),f_1(t),f_3(t),f_{10}(t),f_{30}(t)]^T,\qquad
D(s)=X(420+s+60)-X(420+s),\quad 0\le s\le60,
\]

以及在 120 s primary window 上的中心化 Gram

\[
G_C=\int_0^{120}(X(420+s)-\bar X)(X(420+s)-\bar X)^T ds,
\]

所提

\[
G_R=\tfrac12\int_0^{60}D(s)D(s)^T ds
\]

中的 **`1/2` 因子正确**，前提是 `G_R` 代表把两个 60-s 周期投影到同一个任意固定周期函数后，两个周期的未归一化残差 Gram 之和。它不是“每个周期单独的平均 Gram”；如换成按时长归一化的协方差，必须对 `G_R`、`G_C` 使用相同分母。

令 `x₀(s)=X(420+s)`、`x₁(s)=X(480+s)`、`m(s)=(x₀+x₁)/2`，则逐相位最优固定 60-s 模板为 `m(s)`，残差分别为 `−D/2` 和 `+D/2`。因此

\[
G_C=2\int_0^{60}(m(s)-\bar X)(m(s)-\bar X)^Tds
      +\tfrac12\int_0^{60}D(s)D(s)^Tds,
\]

也即 `G_C−G_R` 是相位均值的 Gram，故在连续精确积分下

\[
0\preceq G_R\preceq G_C.
\]

这证明它是**命令特征轨迹**在 120-s primary window 内、剔除所有任意固定 60-s 周期函数后的残差能量，而不是拟合到某一有限谐波模板后的剩余量。有限谐波 clock 子空间小于“所有 60-s 周期函数”；因此其残差可以比 `G_R` 更大，不能把 `G_R` 当成某个有限相位模型的精确残差。

## 广义特征值应如何解释

只在 `range(G_C)` 上定义广义 Rayleigh 商：

\[
\lambda_{\max} = \sup_{a:\,a^TG_Ca>0}
\frac{a^TG_Ra}{a^TG_Ca}.
\]

它是任意输入特征线性组合中，中心化总能量可能有多大比例无法由**任何**固定 60-s 周期函数解释的上界/最大值；精确值应位于 `[0,1]`。若 `G_C` 有零空间，零能量方向上的 `0/0` 不等于比例为 0，须先限制到正特征值子空间，不得用 ridge 把零空间抬高。精确关系 `G_R≼G_C` 也蕴含 `ker(G_C)⊆ker(G_R)`；若浮点实现观测到 `G_R` 向 `ker(G_C)` 泄漏，应视为数值/实现问题，而非加正则化修补。

该谱是**设计矩阵几何**：它不说明神经响应是否含有对应成分、不估计 plant/神经核，也不证明有无输入的因果作用。输入日志仍是计划的名义命令；当前配置根没有同步图像时钟，不能把该几何读作真实图像测量结果。

## 不变量、奇异边界与瞬态

- 对任意可逆特征坐标变换 `X′=A X+b`，中心化消去常量 `b`，`G′=A G Aᵀ`；广义特征值在精确算术下不变。仅对现有特征加常量偏移也不改变 `D` 或 `G_C`。另加一个常量特征会产生共同零行/列，必须作为 null direction 处理。重复/线性相关列是非可逆变换，应在其支持空间陈述秩与谱。
- `G_R`、`G_C`、`G_C−G_R` 都应对称半正定；一次计算应报告 `G_C` 有效秩、受支持谱及 `λ∈[0,1]` 检查。舍入容差需预先明确；不裁剪小特征值、不做 ridge、不把病态周期 arm 强制成与 A/B 相同的秩。
- causal filter 从 session 0 取零状态并连续运行。即使 periodic 命令本身严格 60-s 周期，零 pre-session 输入与有限 420-s warm-up 仍会产生指数尾部；其小幅 `D_f` 不可假设已 settled、置零或裁剪。A/B 在连续时间设计上可能有满秩，而 periodic 的 `D` 可能只剩 finite-initialization transient；数值秩因此可能不同，须按实际精确合同区分“解析零”与“浮点小尾部”。

## 独立 checker 实现状态（等待 parent GO）

`verify_command_moments.py` 已实现五个 schema 规定的 case：source periodic/training-variable 全 540 s，target periodic/A/B 首 120 s。它直接从 protocol dwell 数组重建半开区间命令；`u` 卷积从 session 0 开始，差分 `v=u(t+60)-u(t)` 的卷积历史起点明确为 `−60 s`，不会误用原始输入的 0 起点。

`G_raw/G_C/G_aug/M1` 及稳定 `G_R` 均通过原命令事件分段的 128 点 Gauss–Legendre 求积，并在每个事件区间二分后复算收敛残差。另一路直接卷积 `X(t),X(t+60)` 构造两个 phase-fold 残差，用于对照 `½∫DDᵀ`；矩阵身份、PSD、Loewner、有限瞬态与 underflow log-bound 均按卡片容差记录。

跨实现比较使用 schema 的 case 列表和当前字段名，比较 `M1`、moment/normalized Gram、`G_R` 与 generalized eigenvalues；resolved basis 不按向量符号或排序逐项比较，而检查支持子空间 projector 与度量恒等式。归一化 raw/centered/augmented 三组秩敏感性与条件数按当前 schema 输出。

脚本缺少 `--go` 时仅报告等待状态；数值输出还要求预评分代码/card/protocol hash binding 与 parent 的 `ARMED_NO_SCORES` precompute manifest。当前本地尚未看到该 manifest，故不运行，不生成矩阵或分数。

## 与实际 E6 的边界

E6 协议要求跨 source-training、calibration、periodic bridge 与 novel test 使用同一 causal Y；实际图像与命令事件时间戳必须同步，转变可发生于两帧之间。当前本地资料只有旧的已处理比值及 nominal schedule 元数据。因此即使今后 command-only `G_R/G_C` 谱通过，也只能支持预注册的**时序设计可分性几何**；不能宣称有实测 clock、植物传递成功、神经机制、模型预测效能或动物级证据。
