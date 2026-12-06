# Toyoshima H6 验证计划

_状态：`frozen_for_this_run`；本文件规划父级在协议与实现审查后执行的证据路径，不发放运行权限。规范定义见 [protocol.json](./protocol.json)，科学范围见 [EXPERIMENT_CARD.zh-CN.md](./EXPERIMENT_CARD.zh-CN.md)。_

---

## 📋 设计与执行边界

当前只冻结验证办法，不读任何神经数值、不训练、不重校准、不运行 rollout，也不沿用旧 execution authorization。旧 B1 四折实际训练及 no-refit replay 已在 [B1 实际结果](../toyoshima_state_kernel_b1_round/RESULTS.zh-CN.md) 记录；实现必须加载已保存的四个 `record_{4,6}_outer_{1,2}_parameters.json`，不得把 B1 设计文件的历史 `HOLD` 误读为没有既有模型。

协议、实现与 source/metadata preflight 经父级检查后，才可由父级启动本地数值 decode 与生成诊断。启动时只核实来源身份并写入轻量 run manifest；不新造 hash/auth 框架，不读取 raw CFP/YFP、不联网、不装包、不调用 git、不改旧目录/数据/授权。执行范围仍是已看过 test periods 上的回顾性探索诊断，没有科学 pass/fail 门槛。

## 🔍 来源、冻结模型与起点支持

1. **核对来源身份。** 按 [协议](./protocol.json) 中的本地 manifest、processed signal、labels、stored `u_nom` 与 trial metadata 路径核对 record id、shape、源字段和 stimulus metadata；所有 `source_identity` runtime paths 与 `frozen_models.parameter_directory` 均以 `project_root`（包含 `experiments/` 的仓库根目录）为基准，`source_documents` 仅是相对 design 目录的文档导航。只可使用既有 processed record 4（58×6000）、record 6（83×6000）及存储 drive；不得重建 stimulus。manifest 和每折参数路径写入该次 run manifest。
2. **加载保存模型，不拟合。** 对四个 parameter JSON 核对 `record_id`/`outer_fold`、保存状态、PCA3 图、coordinate contract、input scaler、conditional covariance 和 `fit_heads.*.temperature`。每折各用自己的 PCA chart；四个 `state_h` 都须为 K1；`clock_h` 仅 record 4 / fold 1 为 K2，其余为 K1。只取 final `fit_heads.*.temperature`，不可使用 inner `selected_configuration.temperature` 重新替代；不调温、不选参、不做 PCA 重估。
3. **建立一致 origin 集。** 从各冻结 test block `[a,b)` 重新按 `u >= max(a,29)` 且 `u+174 < b` 枚举整数起点；按 origin cycle 归属，允许路径跨 cycle、禁止跨 test block。核对协议预期的四个总数与 cycle counts；H2/H4/H6 endpoint 使用完全同一 H6 支持。不得拿 B1 的 H2 origin 列表平移、截短或充作 H6 支持。
4. **核对模型信息边界。** 起点仅用观测 `x_u,x_(u-29)`。每个读出为 3D PCA 坐标，增强状态 pair `(x_current,x_previous)` 为 6D。六步分别从原始 `u_nom[u+(j-1)29:u+j29]` 与冻结 rounded phase 产生新 `D_h`（37D）；断言后续输入状态全部来自模型生成，未来观测只被送进 scoring/coverage，不进入递推。拼接顺序严格为 `x_(u+29),…,x_(u+174)`（18D）。
5. **短程 fullY 锚隔离。** 只读取 B1 保存 test artifact 中 `state_plus_Y_GMM_direct_2h` 的既有 per-origin score，在 origins 的精确 H6 交集上描述；不得重算、新拟合或与 H6 18D ES 相减。若保存 artifact 缺少所需 per-origin score，记为该锚不可报告，不得回退到重算。

## 🧮 解析矩与确定性控制

所有矩阵 oracle 使用 float64 确定性计算；数值容差只针对实现误差，不是科学等效界限。无需生成大数据或读取真实 Y。

1. **冻结 K1 state transition。** 从保存 `state_h` 的 joint Gaussian 分块、input scaler 与 final temperature 恢复原始 predictor 坐标下的仿射均值和条件协方差。每步 $Q_j=T\Sigma_{cond}$；以增广态 $Z_j=(x_j,x_{j-1})$ 的线性递推独立推导 $E[W]$ 和完整 $18\times18$ `Cov(W)`，并与直接递推协方差块的结果逐项一致。验证跨步协方差方向为 `Cov(X_later,X_earlier)`；移位部分是确定复制，创新只进入新的前三坐标。
2. **冻结 clock K1/K2。** 用既存 `clock_h` 对固定 probe drivers 计算 K1/K2 每步的 mixture weights、means 与温度调整协方差。用全概率公式核对 mixture mean/covariance（包含 between-component 项）；乘积六步应有块对角协方差。K2 分支必须由 record 4 / fold 1 的已保存 clock 参数覆盖，不可另行拟合或近似为 K1。
3. **VAR(2) 正控制。** 固定 $A_1=\operatorname{diag}(0.25,0.20,0.15)$、$A_2=\operatorname{diag}(0.08,0.05,0.03)$、$Q=\begin{bmatrix}1&0.2&-0.1\\0.2&1&0.15\\-0.1&0.15&1\end{bmatrix}$；创新逐步独立。每个标量 companion 根均在单位圆内。固定非零 $(x_{-1},x_0)$ 后，以逐步 $\mu,\Sigma$ 递推与增广态 block-matrix 的六步 joint law 独立计算并比较；该检查还要能检测非对称跨时 covariance block 被错误转置。
4. **非正交 chart/Jacobian。** 固定可逆非正交 $M=\begin{bmatrix}1&0.2&0\\0&1&0.3\\0.1&0&1\end{bmatrix}$，令 $x=M^Ts+c$。核对 $E[x]=M^TE[s]+c$、$Cov(x)=M^TQM$ 以及 $\log p_x(x)=\log p_s(s)-\log|\det M|$；避免只检查正交变换或只推 covariance。
5. **lag-3 负向机制控制。** 对 $\lambda=0,0.5$ 按协议 recurrence 做解析 moment 传播，初始仅固定 $S_0=(r_0,r_{-1})=0$，并取 $r_{-2}\sim N(0,I_3)$。$\lambda=.5$ 的真实未来 mean 必为 0；$M_3$ 的三个 later-by-earlier covariance blocks 必为 `(.5,.375,.375)I3`，平均为 `5/12 I3`。匹配的 order-2 projected reference kernel 每步为 $N(0,I_3)$ 并递归 iid，故 $M_3=0$；$\lambda=0$ 时两条 law 一致。不得把 stationary/state-averaged `.5 I3` 当成此初态条件下的六点平均，也不得把该 projected kernel 误称为完整 lag-3 DGM 的多步条件律。
6. **温度与移位。** 对 K1 与 K2 检查每个组件 covariance 仅乘一次保存的 final $T$，组件均值/权重不因温度而重估；sample factor 等价于 $\sqrt T\,chol(\Sigma)$。检查 augment-state 的旧状态复制块没有附加 noise，亦不把温度重复乘到已有 covariance 上。
7. **边界恒等式。** 对 residual $M_\ell$ 明确按 `later × earlier^T` 汇总；预测期望逐项包含 covariance block 与 residual mean product。只做解析恒等式和原有 helper 的 deterministic probe，不新建 6000-frame DGM、不 fit、不估 R=100/FPR/power，也不增加新的实验、指标或 lag。

## 📊 分数、区间与数值误差

1. 每个 origin / model 生成两套互相独立、各 256 条的 conditional path blocks A、B；seed 标识包含 protocol、record、fold、origin、model、stream，origin 间及模型间均使用独立数值流，不使用 common random numbers。对每一对 $(A_i,B_i)$ 用完整 18D 欧氏范数计算冻结 estimator。禁止 retry/redraw、截断、clipping，有限样本 score term 或 ES 估计为负都仍是有效数值。
2. 每 origin 的 numerical MCSE 从 256 个独立 pair contribution $g_i=\|A_i-W\|-0.5\|A_i-B_i\|$ 的样本 SD 除以 $\sqrt{256}$ 得到。cycle-mean ES 的 MCSE 仅合并该 cycle 内独立 origin 的数值误差：若有 $n_c$ origins，则为 $\sqrt{\sum_i MCSE_i^2}/n_c$。定义 $\Delta ES=ES_{state\_h}-ES_{clock\_product6}$；模型 streams 独立，因此每 origin 及每 cycle 的 $MCSE(\Delta ES)=\sqrt{MCSE_{state\_h}^2+MCSE_{clock\_product6}^2}$。这只量化固定观测路径下积分误差，不是 cycle/animal 的 sampling uncertainty；不得为“消除差异”增加 draws。
3. 六步、每个 PCA 坐标都报告 bias、预测 variance、50/80/90% interval width 和对应观测 coverage；interval/coverage 从已生成的 conditional draws 作 per-origin/per-coordinate 计算，再逐 cycle 描述性平均。不要将独立 origin 窗拼接为 cycle-mean data-prediction CI；可显示的任何 band 必须明确是单一 origin 的模型 predictive interval。coverage 不能脱离 interval width 作为校准通过门。
4. 对观测与两个生成模型均以同一冻结 `clock_h` $m_j$ 定义 residual，并报 $\ell=0,1,2,3$ 的 $M_\ell$。K1 state 的六路径 Gaussian moments、clock product 的 mixture moments 都能精确给模型期望；cycle 报告 `exact model expectation − observed M_l` 点差，无生物 CI。ES 的 cycle MCSE 仍只属于固定数据上的独立数值积分。
5. 结果按 record/fold 分开，展示逐 cycle 描述量与 support，不做 pooled record 分数、origin/cycle IID p 值、bootstrap 或动物层面 CI。没有统一科学验收分数，不要求所有记录赢；precision 不够时如实说明，不增加计算轮数。

## 🚫 解释和失败报告

若某个固定参数文件缺失/身份不符、边界重枚举不符、输入 drive/phase 错序、未来观测泄漏进递推、exact moment 不一致、抽样失败或分数不全，应保留准确失败状态并停止该受影响任务；不得训练新模型、换参数、回退不同 support、重试抽样或用新分析替代。实现问题由父级决定是否修改后再审，不应把失败改名为生物阴性结果。

即使 `state_h` H6 ES 低于 `clock_h product6`，结论也只限于这四个已看过 record-fold tasks、指定弱对照与 processed readout。它不是 closure、Markov/state sufficiency、CMI、物理 memory、因果 control、transfer 或长期稳定性证据；`state_plus_Y_GMM_direct_2h` 只保留为异目标短程锚。不得推导 5.7 Hz PSD/Lyapunov，也不得将受迫周期解释为自主吸引子。
