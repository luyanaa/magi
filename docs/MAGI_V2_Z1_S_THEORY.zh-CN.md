# MAGI v2｜Z1-S-Theory：同步误差分解与估计—同步权衡

_适用于有限恢复窗口。逐路径恒等式、匹配模型的协方差定理与离线实测诊断分别陈述。_

---

## 1. 定理一：逐路径同步误差递推

令 $g$ 为经历空窗的接收端，$r$ 为无损参照，$d_t=\hat x_t^g-\hat x_t^r$。两分支使用同一状态坐标、预测矩阵 $A_t$ 和共同已知输入 $u_t$。恢复期选中的物理通道由参照观测 $(y_t,H_t)$ 表示。若接收端只收到其中一部分，把 $K_t^g$ 嵌入相同的列坐标，未交付的列为零；整帧未交付时 $K_t^g=0$。这只是记号，不要求接收端读取参照数据。

设 $\bar x_t^a=A_t\hat x_{t-1}^a+u_t$，$\nu_t^r=y_t-H_t\bar x_t^r$，$\Delta K_t=K_t^g-K_t^r$。在共同交付的通道上，两分支用于滤波的观测值相同，则

$$
d_t=\Phi_t d_{t-1}+\Delta K_t\nu_t^r,
\qquad \Phi_t=(I-K_t^gH_t)A_t. \tag{1}
$$

**证明。** 两预测之差为 $A_t d_{t-1}$；接收端更新为 $K_t^g(\nu_t^r-H_tA_t d_{t-1})$，参照更新为 $K_t^r\nu_t^r$。相减得到 (1)。该式不依赖高斯性、模型正确性或增益相等。整帧未交付时，传播为 $A_t d_{t-1}$，注入为 $-K_t^r\nu_t^r$，即参照更新而接收端未更新。

记 $F_{t:s}=\Phi_t\cdots\Phi_s$，空积为 $I$，$M_t=F_{t:1}$。逐步展开得

$$
d_t=M_t d_0+\sum_{s=1}^t F_{t:s+1}\Delta K_s\nu_s^r. \tag{2}
$$

第一项只传播初始差；第二项把每次新注入传播到同一评价时点。$\Phi_t d_{t-1}$ **不是**初始项，因为 $d_{t-1}$ 已含过去注入。

## 2. 定理二：匹配模型下的嵌套协方差分解

在固定设计 $\mathcal D$ 下，额外要求：

1. 状态、初始观测历史与恢复观测服从同一匹配线性高斯模型。过程和观测创新满足标准独立噪声假设；参照创新的条件协方差为 $S_t^r=H_t P_{t\mid t-1}^r H_t^\top+R_t$。
2. 给定 $\mathcal D$，物理时钟、命令、可用性和滤波系数是确定的。可以条件在外生到达日程上，包括只随过去 ACK 改变的发令规则；掩码本身不额外透露状态。依赖荧光的选道或信息性失包不能未经论证套用此条件。
3. 两分支均为各自信息集下的精确条件均值，$\mathcal F_t^g\subseteq\mathcal F_t^r$（含 $t=0$）；恢复使用定理一的共同观测表示。$P_t^a$ 是相应的后验误差协方差，不是任意指定的正定矩阵。

令所有矩均条件在 $\mathcal D$ 上，$C_0=P_0^g-P_0^r$，则

$$
\begin{aligned}
\operatorname{Cov}(d_t\mid\mathcal D) &= P_t^g-P_t^r = \Sigma_t^{\mathrm{init}}+\Sigma_t^{\mathrm{gain}},\\
\Sigma_t^{\mathrm{init}} &= M_t C_0 M_t^\top,\\
\Sigma_t^{\mathrm{gain}} &= \sum_{s=1}^t F_{t:s+1}\Delta K_s S_s^r\Delta K_s^\top F_{t:s+1}^\top. \tag{3}
\end{aligned}
$$

**证明。** 令 $e_t^a=x_t-\hat x_t^a$，则 $e_t^g=e_t^r-d_t$。嵌套性使 $d_t$ 对参照信息可测，而 $\mathbb E[e_t^r\mid\mathcal F_t^r,\mathcal D]=0$，故交叉项为零；两分支都是条件均值，因而 $\mathbb E[d_t\mid\mathcal D]=0$。由此得到 $P_t^g-P_t^r=\operatorname{Cov}(d_t\mid\mathcal D)$。再由 $\mathbb E[\nu_t^r\mid\mathcal F_{t-1}^r,\mathcal D]=0$，参照创新与过去的 $d_{t-1}$ 正交。(1) 的协方差递推只有 $\Phi_t\operatorname{Cov}(d_{t-1}\mid\mathcal D)\Phi_t^\top$ 和 $\Delta K_t S_t^r\Delta K_t^\top$ 两项；展开即 (3)。

**嵌套不是数值半正定门。** 若 $x\sim N(0,1)$，两分支分别只看 $x+\epsilon_g$、$x+\epsilon_r$，两噪声独立且方差为 1，则 $P_g=P_r=1/2$，但 $\operatorname{Var}(d)=\operatorname{Var}((\epsilon_g-\epsilon_r)/2)=1/2$。信息不嵌套时，连 $P_g-P_r=0$ 也不能推出同步。

### 目标及可比条件

固定任务读出权重 $W\succeq0$（例如 $m$ 个探针的 $W=L^\top L/m$）、物理时域与时间权重 $w_t\ge0$：

$$
\begin{aligned}
J_{\mathrm{est}}&=\sum_t w_t\operatorname{tr}(W P_t^g),\\
J_{\mathrm{op}}&=\sum_t w_t\operatorname{tr}(W\Sigma_t^{\mathrm{init}}),\\
J_{\mathrm{gain}}^{\mathrm{prop}}&=\sum_t w_t\operatorname{tr}(W\Sigma_t^{\mathrm{gain}}),\\
J_{\mathrm{sync}}^{\mathrm{model}}&=J_{\mathrm{op}}+J_{\mathrm{gain}}^{\mathrm{prop}}.
\end{aligned}
$$

因此每条策略在模型内满足 $0\le J_{\mathrm{op}}\le J_{\mathrm{sync}}^{\mathrm{model}}\le J_{\mathrm{est}}$。这些是**同一策略内的界**，不是跨策略排序。$J_{\mathrm{sync}}^{\mathrm{model}}$ 还取决于参照的绝对误差；不能把「接近一个差的参照」当作估计准确。$C_0$ 固定时，单独抬高恢复期的 $P_t^r$ 不会改变 $J_{\mathrm{op}}$，但这不保证纯算子目标能选到总同步最优的通道。

## 3. 实测注入与 Z1-P3 的适用边界

在实际轨迹上令 $c_t=\Phi_t d_{t-1}$、$\iota_t=\Delta K_t\nu_t^r$。共同输入下的逐时损失为

$$
\|d_t\|_W^2=\|c_t\|_W^2+\|\iota_t\|_W^2+2c_t^\top W\iota_t.
$$

实际数据的交叉项可以非零。实测 $J_{\mathrm{sync}}$ 是探针投影后的轨迹能量在物理时间上的累计；`empirical_j_gain_inj` 累计的是**当步** $\|\iota_t\|_W^2$，不含未来传播，不等同于 (3) 的 $J_{\mathrm{gain}}^{\mathrm{prop}}$，也不是总损失减去算子损失。设计用任务探针权重与未见探针评分权重也应分开报告。

**掩码化 EWMA。** [Z1-P3](../experiments/zebrafish_v2_round/z1_p3_mask_causality.py) 分别维护接收端和参照基线。同一个已交付原始 ROI 值可产生两个归一化输入。在相同 $A_t,H_t$、相同滤波坐标下，令 $\delta y_t=y_t^g-y_t^r$（只需定义已交付行），相减得到

$$
d_t=\Phi_t d_{t-1}+\Delta K_t\nu_t^r+K_t^g\delta y_t. \tag{4}
$$

原始信息掩码可嵌套，但这不能消除 (4) 的预处理差异项，也不能证明归一化后的滤波器仍是匹配模型的精确条件均值。若两分支使用不同观测模型或不能对齐通道，须从各自更新式重新推导。不能把共享输入的 (3) 直接套在掩码化 EWMA 上。

## 4. 反例一：匹配高斯下三个名义目标选出三个通道

一次恢复更新，$A=I$、$Q=0$、$W=I$，预算为一条通道。候选 $e_1,e_2,e_3$ 分别观测一个坐标，噪声方差都为 1。更新前

$$
P_g^- = \operatorname{diag}(5/4,3,4),\qquad
P_r^- = \operatorname{diag}(1/4,9/4,15/4).
$$

这是真正的嵌套模型：以 $P_g^-$ 为先验，参照事先多收一次观测矩阵为 $I$ 的独立测量，噪声精度为 $(P_r^-)^{-1}-(P_g^-)^{-1}=\operatorname{diag}(16/5,1/9,1/60)$。若被选坐标的先验方差为 $p_g,p_r$，该坐标的接收端后验为 $p_g/(1+p_g)$，初始项为 $(p_g-p_r)/(1+p_g)^2$，总同步为 $(p_g-p_r)/[(1+p_g)(1+p_r)]$；其余坐标不变。

| 通道 | $J_{\mathrm{est}}$ | $J_{\mathrm{op}}$ | $J_{\mathrm{gain}}^{\mathrm{prop}}$ | $J_{\mathrm{sync}}^{\mathrm{model}}$ |
| --- | ---: | ---: | ---: | ---: |
| $e_1$ | 68/9 | **97/81** | 64/405 | 61/45 |
| $e_2$ | 6 | 83/64 | 9/832 | **17/13** |
| $e_3$ | **101/20** | 44/25 | 1/1900 | 669/380 |

纯收缩选择 $e_1$，但相对 $e_2$，$J_{\mathrm{op}}$ 降低、传播后的注入增大、总同步反而变差。最小绝对估计风险的是 $e_3$。反例不依赖模型失配、掉帧或归一化。**它否定排序等价，不主张任意系统都存在冲突。**

## 5. 反例二：名义更快的排程在单帧丢失下排序反转

一个静态标量状态（$A=1,Q=0$），初始 $P_g=2,P_r=1$。参照事先独有一次单位载荷、噪声方差为 2 的观测，故信息嵌套。恢复两帧每帧发一个命令：强通道 $H$ 的载荷为 2，弱通道 $L$ 的载荷为 1，均为单位方差独立观测噪声。比较两条固定排程，参照始终收到各自发出的命令；两种单帧丢失均为外生，不补发。更新按精度加法计算：对已交付的载荷 $h$，$1/P^+=1/P^-+h^2$；接收端丢帧时不加。

对 $w_1=w_2=1,W=1$ 的累计 $J_{\mathrm{sync}}^{\mathrm{model}}$：

| 排程 | 无丢帧 | 丢第 1 帧 | 丢第 2 帧 | 单帧丢失最坏值 |
| --- | ---: | ---: | ---: | ---: |
| $H\to L$ | **37/990** | 23/10 | 7/90 | 23/10 |
| $L\to H$ | 2/11 | 14/9 | 2/3 | **14/9** |

$H\to L$ 在名义累计同步上更优，但在两种单帧丢失的最坏值上更差。丢第 1 帧时，两参照的终点方差同为 $1/6$，接收端终点同步损失仍为 $1/2$ 对 $1/18$；反转不只是参照初期质量不同。**鲁棒性是对事先指定故障集合或分布的另一项风险，不能由名义排序推出。**

## 6. 实现与证据账本

- [同步模块](../decoder/sync_operator_selection.py)的 `rollout_filter_operators` 在名义共享观测上计算 (3)；验证模式独立递推 $\Sigma^{\rm gain}$ 校验恒等式。`decompose_empirical_sync_step` 在既有共享输入回放中校验 (1)，并逐步返回注入和交叉项；Z3 在评分层累计注入。掉帧步的 `nominal_exact_sq` 不作为有效输出。两条路径都不能替代 (4) 的新诊断。
- [回归测试](../tests/test_v2_z1_s_sync_objective.py)检查三通道解析表，并用精确匹配一、二阶矩的确定性点检验有／无丢帧路径，不把测试容差当数学证明。
- [Blind-6 v1 原始 JSON](../results/magi_v2/z3_blind6_v1/z3_blind6_confirmation_results.json) 的 H4c 支持压力下纯 `sync_op` 的逐步注入更高（Raw 约 $1.56\times$，历史 EWMA 约 $3.56\times$）。同一比较中记录的算子损失也升高，未复现反例一中「算子损失下降、总同步损失上升」的方向；历史 EWMA 仍只作全 ROI 历史可用的离线对照。
- **主文口径（Synchronization–Estimation Trade-off）**：明确区分绝对估计、初始差收缩、包含新注入的总同步以及指定故障条件下的鲁棒性。定理和反例不证明某条联合排程全局最优，不更改 H4 判定、冻结权重或实时放行状态。

## 7. 掩码化 EWMA：基线子状态与第三个强迫项

用 $\xi_t^a=(\hat x_t^a,b_t^a)$ 描述分支 $a\in\{g,r\}$ 的滤波状态和预处理记忆。$b_t^a$ 是由本分支已交付数据确定的软件状态，不是待识别的神经或漂白潜变量。保留基线状态不等于允许接收端访问参照的基线。

令 $f_t$ 为共同原始 ROI 向量，$D_t^a$ 为本分支交付掩码的对角矩阵，$\eta=1-\exp(-\Delta t/\tau)$。按 [Z1-P3](../experiments/zebrafish_v2_round/z1_p3_mask_causality.py) 的实现，先更新基线再归一化，未交付时保持基线。写 $\delta b_t=b_t^g-b_t^r$：

$$
\begin{aligned}
b_t^a &=(I-\eta D_t^a)b_{t-1}^a+\eta D_t^a f_t,\\
\delta b_t &=(I-\eta D_t^g)\delta b_{t-1}
  +\eta(D_t^g-D_t^r)(f_t-b_{t-1}^r). \tag{5}
\end{aligned}
$$

首式逐坐标只在已交付行读取 $f_t$；第二式是可用完整参照的分析恒等式。逐时相减即得 (5)。若共同原始值相同，每一坐标的齐次传播因子为 $(1-\eta)^{N_j^g(t,s)}$，其中 $N_j^g(t,s)$ 计数 $(s,t]$ 的实际交付次数。两端都收到时基线差缩小，只有参照收到时会新注入，两端都没收到时保持差值。**当前 EWMA 的收缩时钟是交付次数，不是距上一次交付的物理时长。** 即使近期多次共同交付，同一时点的归一化误差也还取决于荧光幅值和分母。

对共同交付的坐标，记 $B_a=\max(|b_{t,j}^a|,\epsilon_b)$，$s_j>0$ 是两端共享的训练尺度。训练中心相消，$b\mapsto\max(|b|,\epsilon_b)$ 是 1-Lipschitz。拆开归一化分子及分母的差：

$$
|\delta y_{t,j}| \le
\frac{|\delta b_{t,j}|}{s_j}
\left(\frac{1}{B_g}+\frac{|f_{t,j}-b_{t,j}^r|}{B_g B_r}\right). \tag{6}
$$

式中括号乘以前项；若两基线均在正的分母下限以上，精确值为 $|\delta y_{t,j}|=|f_{t,j}\delta b_{t,j}|/(s_j b_{t,j}^g b_{t,j}^r)$。因此可在交付子集上用 (5)–(6) 和实际增益范数界定 $\|K_t^g\delta y_t\|$；下限只控制除法，不代替对原始荧光或创新幅度的约束。

**最小例。** 取共同初始基线 10、$\eta=1/2$、单位训练尺度和零中心。第一帧只有参照收到 14，基线变为 $(10,12)$；第二帧双方收到 16，基线分别为 $(13,14)$，滤波输入差仍为 $3/13-1/7=8/91$。增益相等且 $A_2=0$ 时，第二帧的差仍为 $K_2^g\,8/91$。此例只隔离机制，不改变冻结 EWMA 参数。

生成主线用 Raw 的固定训练尺度，在观测模型中显式估计慢漂移；同一已交付原始值不会因分支预处理历史不同而产生 $\delta y_t$。掩码 EWMA 保留作工程对照。若分析 $(\hat x,b)$ 的联合收缩，需先定义分别适用于潜态和原始荧光计数的尺度；不能把两种单位直接拼起来取一个欧氏范数，也不能把这样的扩展状态直接代入匹配线性高斯定理。

## 8. 失配下的有限时域风险界

### 分支模型不同时的逐路径递推

固定共同物理时钟与对齐的状态、观测坐标。分支预测为 $\bar x_t^a=A_t^a\hat x_{t-1}^a+u_t^a$，更新为 $K_t^a(y_t^a-H_t^a\bar x_t^a)$；增益仍对未交付行补零。记 $\delta A_t=A_t^g-A_t^r$，$\delta H_t=H_t^g-H_t^r$，$m_t=\delta A_t\hat x_{t-1}^r+(u_t^g-u_t^r)$，$B_t=I-K_t^gH_t^g$。沿用 $\nu_t^r=y_t^r-H_t^r\bar x_t^r$，则

$$
\begin{aligned}
d_t &= \Phi_t d_{t-1}+e_t^{\rm gain}+e_t^{\rm prep}+e_t^{\rm model},\\
\Phi_t&=B_t A_t^g,\qquad
e_t^{\rm gain}=\Delta K_t\nu_t^r,\qquad e_t^{\rm prep}=K_t^g\delta y_t,\\
e_t^{\rm model}&=B_t m_t-K_t^g\delta H_t\bar x_t^r. \tag{7}
\end{aligned}
$$

**证明。** 预测差为 $A_t^g d_{t-1}+m_t$；两创新之差为 $\delta y_t-\delta H_t\bar x_t^r-H_t^g(A_t^g d_{t-1}+m_t)$。代回更新差即得。式 (4) 是 $e_t^{\rm model}=0$ 的特例。真实系统可以失配于两端共同使用的滤波模型；这不产生额外的**分支**模型差项，却仍能改变实际创新与误差幅度。即使 $\delta A_t,\delta H_t$ 有界，若要界定 $e_t^{\rm model}$，也还需要参照状态幅度或矩的界。

### 逐时与累计风险：不要求误差独立

记 $\Gamma(t,s)=F_{t:s+1}=\Phi_t\cdots\Phi_{s+1}$、$\Gamma(s,s)=I$，$E_s=\|e_s^{\rm gain}\|+\|e_s^{\rm prep}\|+\|e_s^{\rm model}\|$。向量范数取欧氏范数，矩阵取对应诱导范数。展开 (7)，用三角不等式：

$$
\|d_t\| \le \|\Gamma(t,0)\|\|d_0\|+\sum_{s=1}^t\|\Gamma(t,s)\|E_s. \tag{8}
$$

这对任意**实现路径**成立，不要求高斯、独立、匹配或系数事先确定；只要求 (7) 中的对齐和更新形式。它不是协方差加法，也不保证不同项不相消。

对评价时域 $1{:}T$，设 $J_T=\sum_{t=1}^T w_t\|W^{1/2}d_t\|^2$，$w_t\ge0,\ W\succeq0$。定义 $\mathcal T_s$ 的第 $t$ 块行为 $\sqrt{w_t}W^{1/2}\Gamma(t,s)$（$t<s$ 为零块，$s=0$ 时从 $t=1$ 开始）。将读出沿时间堆叠，同样有

$$
\sqrt{J_T}\le\|\mathcal T_0\|\|d_0\|+\sum_{s=1}^T\|\mathcal T_s\|E_s. \tag{9}
$$

该式直接界定任务读出，不需要 $W^{-1}$，适用于探针秩不足。若传递算子只有随机的实现值，不能把它从期望中当常数提出来；若有确定性上包络 $a_s\ge\|\mathcal T_s\|$，对 (9) 用 $L^2$ 三角不等式，可界定 $\sqrt{\mathbb E J_T}$ 为 $a_0\|d_0\|_{L^2}+\sum_s a_s\sum_k\|e_s^k\|_{L^2}$（$k$ 为三个强迫项），仍不需要独立假设。

### 怎样为一条排程提供收缩保证

先锁定可允许的失配、漏帧及选道历史。若在该集合上统一满足 $\|\Gamma(t,s)\|\le C\rho^{t-s}$（$C\ge1,\ 0<\rho<1$）、$\|d_0\|\le D_0$ 和 $E_s\le E$，则

$$
\|d_t\|\le C\rho^t D_0+CE\,\frac{1-\rho^t}{1-\rho}. \tag{10}
$$

这一保证把初始误差的衰减和持续强迫的上界分开。要放行终点容差 $\varepsilon$，需使 (10) 在指定 $t=T$ 处不超过 $\varepsilon$；有界强迫不保证趋于零，更不保证每帧单调下降。没有幅值或矩条件，就没有统一有限风险上界。例如 $A=0,\ H=1,\ K_g=1/3,\ K_r=2/3$ 且输入相同，齐次传播为零，但 $d_t=-\nu_t^r/3$，仍可任意大。

一个可检查的充分条件：对所有允许的完整历史及起点，长度 $L$ 的**实际增益**传播乘积范数至多 $\beta<1$，不足 $L$ 步的乘积至多 $C_{\rm tail}$（含空积）。分块相乘给出 $C_{\rm tail}\beta^{\lfloor (t-s)/L\rfloor}$ 的包络。逐帧谱半径小于 1 不够：$\left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ 与 $\left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ 的谱半径都为 0，但后者乘前者的谱范数是 4。

下一步按固定策略、固定任务读出和事先声明的故障集合，先在开发或合成世界核验乘积包络与三个强迫预算，再对照实测累计损失。超过预算的掉帧、未知可用性及不受约束的非平稳性不在证书内。不把既有 21 组压力比较当作最坏情形保证，不在 Blind-6 上选阈值或重调排程。
