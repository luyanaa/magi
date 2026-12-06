# Toyoshima 形状实验的数学范围

_本说明界定两张已完成卡片的有限误差风险数学对象、解释边界与已封存的后续路线。_

---

## 📚 条件误差密度的数学范围

令 `I` 表示本卡可用的信息，`S` 表示给定的均值/来源政策，且 `m_{P,S}(I)` 是该政策给出的共享 P 条件均值。Card A 的 `S` 是原始本地 full-P policy；Card B 的 `S` 是在对向 AN 拟合和选择的 `Ppolicy(S)`。两臂在各自卡片内共享均值，但 A、B 的均值策略不同。shape 条件为 `x_0=(B,Vprefix)` 与 `x_1=(B,Vprefix,d)`；`d` 已参与两个卡片的 P 均值预测，因此这不是整套 forecast 的 d-free 对照。定义 `e_S=Y-m_{P,S}(I)`。固定 `x` 下的受限 K2 shape 密度为

$$
q_{K2}(e\mid x)=\sum_{k=1}^{2}\gamma_k(x)\,\mathcal N(e;0,\Sigma_k),
\qquad \gamma_k(x)\ge 0,\quad \sum_k\gamma_k(x)=1,
$$

其中门控权重在给定 `x` 时固定，且每个 `Σ_k` 正定。记 `φ_k(e)=N(e;0,Σ_k)`，则

$$
e^\top\nabla_e q(e\mid x)
=-\sum_k\gamma_k(x)\,\phi_k(e)\,e^\top\Sigma_k^{-1}e < 0
\quad(e\ne 0).
$$

因此对固定 `x`，沿任一从 `e=0` 出发的射线，密度随半径严格下降；误差密度只有一个众数 `e=0`，且中心对称 `q(e\mid x)=q(-e\mid x)`。这不意味着跨不同条件 `x` 汇总后的 `Y` 只有一个众数。两个协方差分量表示误差宽度/形状的混合；本模型没有生物状态标签或状态转移动力学，因此不能据此识别生物学状态。这个模型边界既不检验、也不否认其他带非零分量均值或时间状态的模型。

零条件均值本身并不要求每个分量均值都为零。若分量误差均值为 `\tilde μ_k(x)`，只需

$$
\sum_k\gamma_k(x)\,\tilde\mu_k(x)=0.
$$

对 native P，这里的分量均值是**先以完整条件均值 `m_P(I)` 居中后的分量误差均值**，不是原始 `Y` 尺度上的分量均值；历史 K2 shape 头把各分量均值固定为零，这是该模型的特定限制，并非一般 GMM 的要求或总均值为零的必要条件。

因此旧 K2 的模型密度满足 `E_q[e_S\mid x]=0`，这是拟合模型自身的条件均值性质；它不是对真实物理残差 `Y-m_{P,S}(I)` 无偏、或 `m_{P,S}(I)=E[Y\mid I]` 的经验保证。历史 shape 头与协议保持不变，本轮没有把该约束推广到新模型。

若 `b_S(I)=E[Y\mid I]-m_{P,S}(I)`，则

$$
E[e_Se_S^\top\mid I]
=\operatorname{Cov}(Y\mid I)+b_S(I)b_S(I)^\top.
$$

故共同 P 均值偏差可进入误差二阶矩；若 shape 输入 `x` 比完整信息 `I` 更粗，`Cov(e_S\mid x)` 还会汇集未条件化信息的变异，不能直接等同于 `Cov(Y\mid I)`。

## 🎯 两张卡片的可解释范围

冻结的 [`matched_eta` Card A](matched_eta/EXPERIMENT_CARD.zh-CN.md) 与 [`transport` Card B](transport/EXPERIMENT_CARD.zh-CN.md) 是已暴露 processed cohort 上的不同有限风险比较。A 固定原始本地 full-P 均值；B 的 P/G 均值政策由对向 AN source-only 拟合与选择。两臂在各卡片内共享其均值，但两卡不共享同一个 P policy。B 的零目标域拟合只指当前 processed inputs 之后的参数拟合/选择；目标 observed prefix 可用于推断，不用于拟合。上游 detrend、归一化、filter/fill 及其时间/域支持未知，因此两卡均不识别普适控制律、在线/因果动力学、神经噪声机制或潜在状态生成律。

实际结果分别见 [Card A 结果](matched_eta/RESULTS.md) 与 [Card B 结果及独立 Gate3 复核](transport/RESULTS.zh-CN.md)；legacy native-P 密度参考见 [mode-transition 结果文件](../toyoshima_mode_transition_round/results.json)。K2 零分量均值族不是 native P 一般密度的扩展。

## 🔒 Residual-shape 路线已封存

不再开展本地 residual-shape 框架的 feature、lambda、模型族或阈值搜索，也不启动新的拟合或实验。后续另行审查单动物延迟/名义相位增广的预测与生成闭合，侧重可验证的预测/生成而非唯一机制识别；联合状态空间是可选模型路线，不预设实测输入或大模型，未声称新实验已完成。该审查不等于实现/实验授权，也不构成新的模型卡。
