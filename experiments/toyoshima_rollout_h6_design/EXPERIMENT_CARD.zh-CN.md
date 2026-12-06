# Toyoshima H6：冻结状态核六宏步生成诊断

_状态：`frozen_for_this_run`；科学协议已冻结，执行尚未开始。仅对已有 processed 读出做冻结模型生成诊断。_

---

## 📋 状态与问题

设计状态为 `frozen_for_this_run`，执行状态为 `not_started`。本轮不训练、不选参、不重校准、不创建新模型头、不增加 lag，也不读取 raw CFP/YFP；不安装包、联网、调用 git，且不修改任何旧 experiment、数据或授权。数值数据读取须等本协议与实现通过父级检查后，由父级启动。

问题限定为：用 B1 已训练并保存的 `state_h`，从观测初态与之后已知的 nominal drive 递推六个 $h=29$ 帧宏步时，其 18D 生成路径对既有 processed 目标的 proper-risk 和路径矩诊断如何？这不是新留出，也不是检验 closure、条件独立或生物机制。

B1 真实训练已实际完成；规范来源是 [B1 实际训练结果](../toyoshima_state_kernel_b1_round/RESULTS.zh-CN.md) 及其 `training_run_current_readiness/record_{4,6}_outer_{1,2}_parameters.json` 四个冻结参数文件。B1 设计文档中的历史 `HOLD` 不代表真实训练未运行。每折各用自己的 PCA3 白化图、input scaler、native covariance 与 `fit_heads.*.temperature`；温度取已保存的 final 字段，不得用 inner `selected_configuration.temperature` 替代。

现有 CH-1 的四折结果没有平均净历史收益（`history−baseline` 四折均值为正；record 4 / fold 2 仅局部 3/5 cycles 为负）。本卡因此不扩展历史或重拟合，只检查现有状态核能否生成多步路径。已知 CAL known-closed 与 CH-1 null fixture 都出现过非零有限拟合分数差；拟合 gap 本身不是 closure 或 CMI 证据。

## 🎯 数据与模型

只涉及既有 `cleandata_smoothened2` processed record 4（58×6000）和 record 6（83×6000），以及原样保存的 nominal drive 与旧 manifest。圆整分析相位字段分别为 record 4 `(171.409, 171.409)`、record 6 `(171.256, 171.256)`；它们用于构造模型相位，精确资格时钟只用于既有周期/资格边界。nominal drive 不等同于测得刺激递送。

主生成模型为四折冻结的 `state_h`，四折均为 K=1。每个读出 $x_j$ 为 3D；增强状态 $S=(x_{current},x_{previous})$ 是 6D。每条路径只在起点读取 $S_0=(x_u,x_{u-h})$；第 $j$ 步以生成状态 $(x_{j-1},x_{j-2})$ 与 $D_h(u+(j-1)h)$ 预测 $x_j$，其中 $j=1,…,6$。随后仅作确定性移位 $S_j=(x_j,x_{j-1})$。未来观测 $Y/x$ 仅用于评分，不进入递推、纠偏或 teacher forcing。

每步的 $D_h$ 由对应的 29 个原始 `u_nom` 行和该步起点圆整相位的 1–4 阶正余弦组成，共 37 维；每一步必须取完整新片段，不能重建刺激、重复初始 $D_h(u)$，也不能用精确资格时钟替代圆整相位。模型输出是三个 PCA 坐标的粗粒度读出，不是完整 $Y$。

```mermaid
flowchart LR
    accTitle: Frozen H6 Forecast Flow
    accDescr: Frozen B1 parameters and observed initial state drive six-step state and clock forecasts; the future observed path enters scoring only.

    parameters[(Frozen B1 parameters)] --> initial_state[Read initial S0]
    known_drive[Stored D_h per segment] --> state_chain[Generate six state_h steps]
    initial_state --> state_chain
    known_drive --> clock_product[Generate clock_h product6]
    state_chain --> state_path[18D state_h path]
    clock_product --> clock_path[18D clock path]
    observed_path[Future observed path for scoring only] --> compare[Score and diagnose]
    state_path --> compare
    clock_path --> compare
```

`clock_h` 的六步独立乘积是一个明确的弱输入/节律对照，不代表所有 clock-only 过程。若 `state_h` 更好，只能相对这一对照描述。另保留 B1 已保存的 `state_plus_Y_GMM_direct_2h` 作同 chart 的短程 fullY+recent 锚：只读现有 per-origin score 并限制到 H6 origins，不重算/不重拟合；其 6D 两步 target/time 与 H6 18D score 不同，不能相减或用来声称 H6 fullY 优势。无 H6 fullY generator。本卡是有限范围 falsification 诊断，不作长程优势主张。

## 🔍 H6 支持与目标

$h=29$ 帧，六步共 174 帧（约 30 秒）。每个冻结 test block `[a,b)` 的合法起点为整数 $u\ge\max(a,h)$ 且 $u+174<b$。允许过去上下文早于 test block；按 $u$ 归属 cycle；路径可跨单个 cycle，但不能跨 test block。H2/H4/H6 endpoint 诊断共用这一 H6 合法起点集，不能要求整条 path 留在单一 cycle。

| Record / fold | H6 起点总数 | 按起点所属 cycle 的数目 |
|---|---:|---|
| 4 / 1 | 512 | 10: 343；11: 169 |
| 4 / 2 | 1540 | 12: 343；13: 342；14: 343；15: 343；16: 169 |
| 6 / 1 | 511 | 10: 342；11: 169 |
| 6 / 2 | 1538 | 12: 342；13: 343；14: 342；15: 343；16: 168 |

预期支持数必须从冻结边界重新枚举并核对；不得沿用 B1 的 H2 支持。每个路径目标按时间顺序为 $W=(x_{u+h},…,x_{u+6h})\in\mathbb R^{18}$；另描述 $x_{u+2h}$、$x_{u+4h}$、$x_{u+6h}$ endpoint。六点宏步链不构成原生 5.7 Hz 连续采样序列，因此不估 PSD、Lyapunov exponent 或长期稳定性。

## 📊 主分数与诊断

主分数是完整 18D path 的多变量 energy score，不是逐步 marginal ES 的平均。每个 origin、每个模型用两组相互独立的 256 条 conditional paths，$A_i$ 与 $B_i$ 独立：

$$\widehat{ES}=\frac1{256}\sum_{i=1}^{256}\left(\lVert A_i-W\rVert_2-\frac12\lVert A_i-B_i\rVert_2\right).$$

模型使用独立的 model-specific random streams（不使用 common random numbers）；随机种子命名空间包含 record、fold、origin、model 与 A/B stream，不得因结果有利而重抽。有限样本 ES term 或估计值可以为负，不裁剪、不判为失败。定义 $\Delta ES=ES_{state\_h}-ES_{clock\_product6}$，负值仅表示该有限支持上的 state_h ES 较低；$\Delta ES$ numerical MCSE 由两个独立模型 MCSE 按平方和开根号合并。报告每 origin 和逐 cycle 描述值及 numerical MCSE；MCSE 只代表固定观测路径下的数值积分误差，不是生物置信区间。数值精度不足时如实报告，不增加 draw 寻找赢家。

同时按六步和每个 fold PCA 坐标报告 forecast mean bias、predictive variance、50/80/90% central interval width 与观测 coverage；coverage 可逐 cycle 描述性平均。各 origin 的 forecast paths 可独立生成以估计该 origin 的条件预测、ES 与 numerical MCSE，但真实 origins 重叠，且没有底层 29-residue 序列的联合生成律；不得把独立窗模拟拼成周期均值的 data-prediction CI。任何 band 只表示单一 origin 的模型预测区间，不是动物不确定性。

残差诊断固定使用冻结 `clock_h` 的条件均值 $m_j=E_{clock_h}[x_j\mid D_h(u+(j-1)h)]$，观测与两模型均减同一个 $m_j$；不新拟合 phase mean。令 $r_j=x_j-m_j$，报告

$$M_\ell=\frac1{6-\ell}\sum_{j=1}^{6-\ell}r_{j+\ell}r_j^T,\qquad \ell=0,1,2,3.$$

这些是相对冻结均值的交叉矩，不称真 conditional covariance；$\ell>0$ 保留 later-by-earlier 方向、不对称化。模型期望须同时计入 $\operatorname{Cov}(X_{j+\ell},X_j)$ 与 $(\mu_{j+\ell}-m_{j+\ell})(\mu_j-m_j)^T$。按 cycle 报告 exact model expectation − observed moment 的点差，不附生物 CI。

## 🧮 解析矩与控制

K1 `state_h` 的条件均值为输入的仿射函数；取保存 final temperature 后，每步协方差为 $T\Sigma_{cond}$。用递推精确传播六步 joint-Gaussian mean 与完整 18×18 covariance。`clock_h` K1/K2 的每步 mixture mean/covariance 可解析，K2 必含组件间 covariance；`clock_h product6` 的跨步 conditional covariance 为零。验证温度只乘 conditional covariance 一次，shift 的复制分量不加入新噪声。

确定性控制只核对矩阵/概率恒等式，不生成新 6000 帧 DGM、不 fit、不做 R=100/FPR/power：稳定 VAR(2) 的独立完整矩阵创新与递推 $\mu,\Sigma$；非正交 source→chart 的 $M^TQM$ covariance pushforward 与密度 Jacobian；以及 $\lambda\in\{0,0.5\}$ 的 lag-3 residual 控制。$\lambda=.5$ 且 $S_0=(r_0,r_{-1})=0$、$r_{-2}\sim N(0,I)$ 时，真实未来六点均值为 0，lag-3 covariance blocks 为 $(.5,.375,.375)I$，平均 $M_3=5/12I$；匹配 order-2 projected kernel $N(0,I)$ 递归 iid 的 $M_3=0$。$\lambda=0$ 时两者相同。具体矩阵恒等式和核对路径见 [验证计划](./VERIFICATION_PLAN.zh-CN.md)。

## 🚫 解释边界

结果最多支持：在已看过的固定 processed record/fold H6 支持上，冻结的有限生成模型相对本卡指定对照的 proper-risk/描述矩表现。不同 fold 的 PCA chart 不跨折对齐；不做跨记录合并、cycle/origin IID 检验、显著性检验或统一科学 pass/fail，也不要求所有记录胜出。

不能由此推断 closure、CMI、Markov/state sufficiency、物理 memory、因果控制、动物间 transfer、完整神经活动生成、autonomous attractor 或在线无泄漏预测。上游 `cleandata_smoothened2` 的因果性未知，nominal drive 不是实测递送；受迫周期不等于自主吸引子。旧 test 已被查看。该设计不提供 H6 fullY 对照，不能作长程优势主张。
