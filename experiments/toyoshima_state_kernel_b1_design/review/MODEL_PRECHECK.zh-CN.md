# B1 核模型家族独立预检

_范围：模型族、特征、选择与校准建议；不是 `MODEL_SPEC`、正式审查或执行放行。训练仍保持 HOLD。_

---

## 🎯 推荐的单一模型族

建议采用对联合高斯混合做解析条件化的模型族，固定比较 `K∈{1,2}`：拟合 `g_K(z,y)=Σ_k π_k N([z,y]; μ_k,Σ_k)`，再使用精确的 `g_K(z,y)/g_K(z)` 得到 `y|z`。`K=1` 是条件线性高斯锚点；`K=2` 的条件分量均值随 `z` 仿射变化、后验分量权重也随 `z` 变化，满足分离状态依赖均值的需要。其 log-density 用 Cholesky 与 log-sum-exp 计算；精确抽样为按条件分量权重抽分量、再抽未截断多元高斯。该模型只接收声明的状态与驱动，不引入持久 mode 或隐含记忆。

固定无损驱动特征为 `z_h=[S_t, u_nom[t:t+h), sinφ(t), cosφ(t)]`，`z_2h` 同理使用完整 58 行 `u_nom` 路径。已知 `p_round` 后，起点相位对足内全部相位对是充分且无损的确定性编码；不输入 raw/unwrapped angle、周期号或未来神经状态。一步输出为 `x1`；直接两步输出严格按 `[x2,x1]` 顺序。`S+Y` 参考用 `[Y_t,x_(t−h)]`，不重复加入 `x_t`；全 `Y` 不做输入 PCA。

坐标必须保持 B1 的白化 PCA 图：`prepare_joint` 的输入缩放只在 fit 块拟合；对一步 `x1` 和直接 `[x2,x1]` 均显式传入 3D/6D identity `y_scaler`，不得再各自拟合输出尺度。否则会改变状态坐标和协方差正则化含义。

## ⚙️ 选择与校准建议

- 预先固定 `K={1,2}`、现有 `η={0.05,0.10,0.25,0.50,1.00}`；一步配置按 inner-validation 的 composed 6D joint NLL 选择，先在 inner-calibration 用原生 3D 一步 NLL 选单一协方差温度，再将同一已校准核用于两步组成。
- 温度只把每个条件高斯分量的协方差乘以 `T`，不改均值、权重或分量数；建议预先固定小网格 `T∈{0.5,0.75,1,1.5,2}`，并规定并列时优先最接近 1。直接 `q₂` 及参考模型分别用原生 6D calibration NLL 校准，按各自 6D validation NLL 选择；不得另校准 composed law 或按 CK gap 选型。
- 所有 validation 选择按预定周期先算均值、再等周期汇总；test 不参与选择。候选并列时预定优先较小 `K`、再较大 `η`，避免结果后择规则。
- 联合 GMM 同时拟合 `p(z)`，高维当前 `Y` + 完整未来 `u` 可能使全 `Y` 预测参考吃到额外估计负担。建议保留全 `Y` 与 `[Y_t,x_(t−h)]` 的直接条件线性高斯/Ridge 锚点，用相同 6D 目标按 inner-validation 选正则并原生校准；这不是新的主核家族，也不能看 test 后挑胜者。

## 📊 随机评分与 PIT 边界

主 NLL 由精确 log-density 计算，不需 Monte Carlo。Energy score 的模型间配对差可用共同随机数降低数值误差，但需保持各自边际抽样律不变。Energy distance 的 cross 项 `E||C−D||` 必须用两个模型相互独立的样本流；`E||C−C′||`、`E||D−D′||` 也各用模型内独立 replicas。不得将 CRN 配对的 `C_i,D_i` 填入 cross 项，否则同分布时会系统性低估距离，有限估计甚至可为负。可用独立批次估计 MCSE；它只描述采样数值误差，不是生物学置信区间，负 finite-sample ED 不截为零。

若报告 joint Rosenblatt/PIT，对 composed law 按 `x1→x2`、各三维块内固定坐标序计算：第二步因子可条件于真实 `x1` 求 joint diagnostic，但这不等于末端边际 forecast。该计算不改变主 NLL，也不得把真实中点用于 free-run 轨迹。


## 🔍 现有实现的复用边界

现有 [`density.py`](../../toyoshima_mode_transition_round/density.py) 的输出维度泛化，解析条件化可处理 3D/6D；`prepare_joint` 接受显式 `y_scaler`，所以数值原语可复用。它当前固定 `K=2`，未实现 `K=1`；K2 使用 8 个固定起点、最多 500 次 shrinkage-EM 更新、`0.05`–`0.95` 混合权重裁剪及对标准化联合协方差的 `ηI` 收缩。此更新不是普通单调 ML-EM，也不保证全局最优；起点按训练联合 log-likelihood 选，而非条件 validation。正 `η` 使联合协方差在数学上正定，但 `conditional` 仍需 Cholesky 分解 `Σzz` 和 Schur complement；数值失败必须显式报告，不得静默加 jitter、删维或换分布。实现本身没有 sampler，不能宣称现有 API 已满足抽样契约。

按上述无损编码，主 `S` 两步 GMM 联合维数为 72；sample6 全 `Y` 参考为 149，`S+Y` 为 152（sample4 分别为 124、127）。因此无通用维数硬上限不等于数值/算力稳定保证；最终卡需固定维数相关失败状态与诊断，不得临时改变输出 scaler 或协方差方案。若沿用现有 K2 拟合，训练联合分数选起点可以作为冻结的既有算法规则，但外层配置仍必须按上述 held-out 条件 estimand 选择。

不得复用 `gkdr.py` 的有界拒绝抽样及均值 fallback：其采样 law 与未截断 GMM log-density 不同（参见 `~/Documents/elegans/bakeoff/gkdr_lab/gkdr.py:215–256`）。B1 sampler 必须按 log-sum-exp 权重精确抽未截断高斯分量，无 fallback。`rslsd_freerun.py:69–81` 的持久 mode 会改变状态；不扩展状态就不能称为本协议的纯 `S∈R⁶` 核。其 `0.95ρ` cap/稀疏分量 fallback 也不是可自动移植的数值规则。不得将 `lab_a.py:30,37` 的旧 R² 当本卡证据；已知其 subsample 行位置映射和 interleaved chronology 不符合本卡切分。

本预检未读取神经数值/NPZ，未训练、运行、校验或分析结果，也未解除 HOLD；最终模型规格仍需冻结完整初始化、优化/停止、Cholesky 失败与精确采样规则。

## 📌 主审决策更新

最终特征保留起点相位的 harmonic `k=1..4` 共八列；这不增加相位信息，而是保留有限 Ridge 的函数容量。此前两列 phase encoder 及其维数是初步建议，现由主 `h` joint 46、`2h` joint 78、sample6 full-Y/Y-history 155/158、sample4 full-Y/Y-history 130/133 取代。
