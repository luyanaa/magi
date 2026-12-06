# E6 连续时间命令几何预评分卡（等待父级 GO）

**状态：只冻结问题与估计量，未计算任何矩阵、秩、条件数或几何分数。** 这是纯 command-only 设计审计：不得读取/生成神经 `Y`、拟合 β、模拟响应、调整数组或从结果中选阈值。它不是 E6，也不替代 E6 的 held-out 生物实验。

## 1. 唯一问题与冻结输入

问题：在 E6 已冻结的有限滤波器组中，A/B 首 120 s 的命令特征有多少形状能量无法由**任意固定 60 s 周期函数**解释？并在其真实有限 exposure 上审计输入列与截距的秩/尺度。

只读 `experiments/toyoshima_state_recency_design/protocol.json` 的 E6 定义，不改动 schedule/model：

- 同一 420 s 公共前史：每 60 s 周期为 25 mM 30 s、50 mM 30 s，从 session 起点连续执行；4 个 warm-up 周期 + 2 个 calibration 周期 + 1 个 guard 周期。420 s 是共同操作性历史，不预设状态已稳定。
- 命令输入编码为 `u=(mM−50)/25`，25 mM→−1、50 mM→0；`fτ(0)=0`，`τ fτ′=u−fτ`，τ=`1,3,10,30` s，跨所有事件和阶段连续、不重置。此编码与滤波零初值是 command-design/software 初值约定，不是物理神经状态，也不声称输入起点/原点不变性。
- 每只动物后续一个 540 s suffix；primary 只取 global session `[420,540)`，即 suffix 首 120 s。其首四 dwell 分别为 periodic `[30,30,30,30]`、A `[20,20,40,40]`、B `[40,40,20,20]`，每段浓度仍从 25 mM 起交替。不要把余下 420 s 并入 primary。
- 唯一特征 `X_s(t)=[u_s(t), f_{1,s}(t),f_{3,s}(t),f_{10,s}(t),f_{30,s}(t)]ᵀ`；列为无量纲；不引入额外特征、harmonic 截断、图像采样率或实测鼻尖浓度。

## 2. 主要 clock-subspace 估计量

对 periodic、A、B 各自的确切 420 s 前史与首 120 s 后缀，改用 suffix-local `x∈[0,120)` 记号，`X_s(x)=X_s(420+x)`。定义

\[
D_s(x)=X_s(x+60)-X_s(x),\qquad 0\le x<60,
\]
\[
G_{R,s}=\frac12\int_0^{60}D_s(x)D_s(x)^\top\,dx,
\qquad
\bar X_s=\frac1{120}\int_0^{120}X_s(x)\,dx,
\]
\[
G_{C,s}=\int_0^{120}(X_s(x)-\bar X_s)(X_s(x)-\bar X_s)^\top\,dx.
\]

对 `x∈[0,60)` 定义 `m_s(x)=[X_s(x)+X_s(x+60)]/2`。投影残差的两段积分恒等式为

\[
G_{R,s}=\int_0^{60}\{(X_s(x)-m_s(x))(X_s(x)-m_s(x))^\top+
(X_s(x+60)-m_s(x))(X_s(x+60)-m_s(x))^\top\}\,dx.
\]

它等于 `½∫₀⁶⁰ D_sD_sᵀdx`；显式只在首周期相位上定义 `m_s`，避免未声明的周期延拓。

因此 `G_R` 是对完整、无限维固定 60 s 周期函数空间投影后的残差 Gram，而不是对 1/3/5 阶谐波基的残差；任意固定周期时钟项都会被移除，不需要假设 settle 或 harmonic 数量。`G_C` 是相同有限窗总中心化能量。两者 PSD，精确算术下 `G_R ⪯ G_C`。

在 `G_C` 的正特征值子空间上计算对称广义特征值 `G_R v = λ G_C v`（或等价的白化矩阵特征值），全部报告及 `λ_min, λ_max`。对任意对应非恒定组合 `K=βᵀX`，Rayleigh 比

\[
\frac{β^\top G_Rβ}{β^\top G_Cβ}
\]

是其首 120 s 中落在**所有固定 60 s 周期函数空间之外**的中心化形状能量比例。广义特征值对可逆特征重基/缩放不变，对给 `K` 加常数不变；分母为零的常量/空方向不得纳入比例。`G_R` 的绝对尺度也须报告，因为能量比例本身不表示可测幅度或功效。

不得把 `G_R/G_C` 写成 `Cmean`、`ΔL` 或损失份额；这里仅为两个 PSD 输入能量矩阵，不涉及任何 `Y` 或预测损失。

## 3. 同一输入上的有限滤波器组秩/尺度诊断

另按每个确切 schedule 在自己的有限 exposure 上做描述性输入几何，不把目标窗偷换成训练窗：

- source-support：训练 variable 与 periodic 两个完整冻结 540 s suffix `[420,960)`；target-support：periodic/A/B 各自 primary `[420,540)`。所有窗都先从 session 0 连续构造同一 420 s 前史及其指定完整 suffix 的 filter states，再只在该窗口积分；不得从 420 s 初始化或重置。
- 每窗输出 `M1=∫Xdt` 与 `mean=M1/T`、`G_raw=∫XXᵀdt`、`G_C=G_raw−M1M1ᵀ/T`、`G_aug=∫[1;X][1,Xᵀ]dt=[[T,M1ᵀ],[M1,G_raw]]`。单位 L2 矩阵明确分为 `R_raw=S_raw⁻¹G_rawS_raw⁻¹`（**uncentered**，`S_raw=diag(sqrt(diag G_raw))`）、`R_centered=S_C⁻¹G_CS_C⁻¹`（**centered**，`S_C=diag(sqrt(diag G_C))`）及 `R_aug=S_aug⁻¹G_augS_aug⁻¹`（**augmented `[1,X]`**，`S_aug=diag(sqrt(diag G_aug))`）；零范数列单独标记，归一化输出不静默删除。
- 每个 case 持久化 `G_raw/G_C/G_aug` 原始特征谱和 `R_raw/R_centered/R_aug` 单位 L2 谱；归一化谱分别报告阈值系数 `{10,100,1000}·p·ε64·λmax` 下的数值秩、阈值与 rank=100 support condition number。raw 矩阵 condition number（可计算时）只作基依赖描述，并仅在超过该矩阵自身 PSD 技术界的谱支持上计算；`G_C` 广义谱支持只由 `R_centered` 的 rank=100 阈值决定。
- `G_raw/G_C/G_aug` 元素单位为 `s × feature_i × feature_j`（列无量纲），三个归一化 Gram 无量纲。不得用 determinant、ridge 或经验阈值；rank `<5` 时 generalized bounds 只适用于 resolved support。

这些矩阵只能说“这个冻结命令设计在指定连续窗中是否提供线性独立/钟表外特征”。它们不检验有限岭惩罚 `0.001` 的 neural β 估计，不估计输出噪声、动物间误差或可检测性。

## 4. 数值路线、数值契约与独立验证

**稳定差分状态。** 对所有 arms 同一算法，不作 periodic 特判。令 `u_s(t)=0` 对 `t<0` 且 `fτ(t)=0` 于 session 0 初始化。对全局 `r∈[-60,480]`，

\[
v_s(r)=u_s(r+60)-u_s(r),\qquad
\delta_{τ,s}(r)=f_{τ,s}(r+60)-f_{τ,s}(r).
\]

有 `δτ,s(−60)=0` 且在合并原事件与 `−60 s` 平移事件后的每个常值片段上 `τδ′=v−δ`。`D_s(x)=[v_s(420+x),δ_{1,s}(420+x),…,δ_{30,s}(420+x)]ᵀ`。从 `−60` 连续解析推进到 `480 s`；不以固定步长伪造图像时钟。source/target feature states 也从 session 0 连续推进过前史及完整 suffix 后才截取积分窗。

**预声明数值契约（不得看分数后放宽）。**

- raw/centered/augmented/full moment 矩阵比较用 Frobenius norm：`||A−B||F ≤ 1e−10 s + 1e−10·max(||A||F,||B||F)`；归一化无量纲矩阵用相同相对项，绝对项为 `1e−10`。解析 producer 与独立 quadrature 的矩阵残差及其事件分段嵌套阶数/细分收敛残差分别报告；积分收敛误差不等于浮点秩容差。
- 对非零 `G_R`，跨实现比较用 `||G_R,prod−G_R,ind||F / ||G_R,ind||F ≤ 1e−9`，以独立矩阵自身范数归一；不得用较大的绝对容差让 tiny periodic tail 的零矩阵通过。若参考范数因 binary64 下溢为零，比较标记 unresolved，并报解析 log-bound，不能判 pass。
- periodic arm 的每个 τ，在 `t=420` 检查差分滤波初值与零 pre-session 历史的精确式
  `δτ(420)=exp(−450/τ)·expm1(−30/τ)`；对可表示非零值报告分量相对误差，预定上限 `1e−9`。其后 `δτ(420+x)=δτ(420)exp(−x/τ)`（`0≤x≤60`）。若状态或平方积分不可表示，输出 log-bound/underflow 标记，不裁剪成精确零。
- 每个矩阵 `M` 的 PSD 技术残差界预定为 `100·p·ε64·||M||₂`（`p=矩阵阶数`）；对 `G_R`、`G_C`、`G_C−G_R` 分别用各自范数。Loewner 检查以 `G_C−G_R` 的同一界判断；超界即 implementation failure，不做 eigenspectrum clipping。
- 对 `R_raw/R_centered/R_aug` 的数值秩分别报告 `{10,100,1000}·p·ε64·λmax` 三档；条件数限定在 rank=100 的正谱子空间。广义谱 support 单独使用 `R_centered` 的 `100·p·ε64·λmax(R_centered)`，保留特征向量 `V` 并以 `β=S_C⁻¹V` 映回原系数空间；不对 `G_C` 加 ridge。若 `G_C` 数值 rank `<5`，所有 generalized bounds 明确限定为 **resolved support only**，不得称为全体 β；只有五个方向均解析/证明后才可声称 full 5D。
- 在解析 support 上以 `R_C` 白化 `R_R=S_C⁻¹G_RS_C⁻¹` 后求 generalized spectrum；跨实现的维度无关特征值比较绝对误差上限为 `1e−8`。原始 `G_R` 仍须通过自身范数的相对比较。特征值超出 `[0,1]` 的 technical bound 预定为 `100·p·ε64·max(1,||R_C^{-1/2}R_RR_C^{-1/2}||₂)`；不靠 ridge 或经验放宽。

解析积分按常值事件片段积分 `u` 与各指数状态及其乘积。独立 A 路径以另一实现的事件分段 Gauss–Legendre quadrature/嵌套细分收敛核验；节点是积分节点，不是采样帧。另核对 `½∫DDᵀ` 与两周期 phase-fold 残差、`G_C−G_R` PSD、`G_aug` 截距块和 `G_C=G_raw−M1M1ᵀ/T`。quadrature 收敛、binary64 rank 容差、解析 full-rank 证明是三件不同的事。

可能的符号 full-rank 路线（非预设结论）：若组合 `βᵀD=0` 几乎处处，先用 `D_u` 跳变约束 `β_u`，再用无事件区间上不同 `e^(−x/τ)` 系数约束各滤波列；须证明对应有限历史系数非零，不能只凭 τ 不同宣称 full rank。

**不加 nuisance。** 主估计量只投影掉任意固定 60 s 周期函数，不投影趋势/drift。若以后增加 nuisance，须先冻结并另行报告，不改变 E6 的 primary `input_gain` 对 phase/clock 预测对比。

## 5. 可解释边界与不得越界项

- 若 `G_R` 在某个非恒定方向严格为零，该滤波组合在这两个周期的有限窗内与某个固定 60 s 周期函数完全别名；若精确正值，只意味着 command-only 模板有钟表外形状分量，可与任意固定周期函数几何区分。它不说明动物/神经输出会表达、测得或预测该分量。
- A/B 相对同历史 periodic 的广义谱和绝对 `G_R` 可诊断“哪些已冻结的输入方向有机会在两周期 target 上脱离 clock”。它不能识别 `K=0`、β/增益、神经噪声、MSE/MAE、动物数、统计功效或阈值，也不能保证新因果 measurement pipeline 成功。
- E6 生物 primary 保持原样：source-training 动物冻结有限输入模型；held-out periodic/A/B 同历史、同校准；在首 120 s 评估 `input_gain` 对冻结 phase/clock。命令矩阵几何正值不是 primary win；几何退化也不自动裁定所有其他输入规律无效。
- 不生成输出、不跑回归、不优化序列、不变更 ridge、时常数、候选或纳入标准；不定义全局科学 pass/fail。父级 GO 前不执行数值几何计算。
