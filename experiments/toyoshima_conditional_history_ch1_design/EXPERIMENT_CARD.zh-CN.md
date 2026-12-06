# CH-1：新预测起点的一步条件历史增量

_固定有限预测模型的回顾性探索性再分析设计；真实 B1 测试周期已在前序研究中查看，不是未触碰的研究层面确认集或外部预注册。_

---

## 📋 状态与目的

CH-1 将预测原点移到新起点 $u$，比较下一步目标 $x_{u+h}$（$h=29$）在完整当前神经观测、近期状态和相同已知输入条件下，是否因只加入一个更早 lag 而获得更低的 held-out 条件密度 NLL。它是对冻结有限模型预测效能的比较，不是条件独立检验。

- 真实记录结果若执行，将是**模型级 held-out、研究层面回顾性/探索性**结果。
- CH-1 在本卡执行前冻结；这不等于外部 preregistration。
- 四个 synthetic source templates 是两条记录 × 两个 fold，不是四只动物。
- 本卡不改 B1 原数据、协议或 readiness；不扩展到 3h、AR4、其他模型族或其他历史。

完整字段、源参数、折分、支持数、profile 和权限以 [protocol.json](./protocol.json) 为规范；实现验证路径见 [VERIFICATION_PLAN.zh-CN.md](./VERIFICATION_PLAN.zh-CN.md)。

## 🎯 比较与主要 estimand

| 臂 | 输入 | 目标 |
| --- | --- | --- |
| Baseline | 完整 literal $Y_u$ + $x_{u-h}$ + $D_h(u)$ | $x_{u+h}$，3D |
| History | 同一 baseline 输入，末尾只追加 $x_{u-2h}$ | 同一 $x_{u+h}$，3D |

`Y_u` 使用 record 6 的全部 83 个通道或 record 4 的全部 58 个通道，不另加重复的当前 PCA 坐标 $x_u$。$D_h(u)$ 严格为 stored `u_nom[u:u+29]`（含原点 $u$ 的 29 个值）后接由冻结 rounded phase clock 计算的 $\phi(u)$ 的 8 个正弦/余弦谐波，共 37 维；不使用精确资格时钟重建 phase。输入顺序与维数均由 [protocol.json](./protocol.json) 冻结。

对每个 record × outer fold，按 origin 配对计算

$$\Delta_{\mathrm{CH}}=\operatorname{heldoutNLL}_{\mathrm{history}}-\operatorname{heldoutNLL}_{\mathrm{baseline}}.$$

负值表示 History 的 held-out 3D NLL 较低。先在每个 origin-cycle 内平均，再对该 fold 的 test cycles 等权平均；分别报告四个 record-fold task，不跨记录合并，不对 frame、origin 或 cycle 做 IID 检验，也不设“每条记录都必须赢”的门槛。

## ⚙️ 支持、坐标与拟合

沿用两个 record、两个 outer fold 及其 inner/final cycle 边界；不移动 fold。每个 stage frame block $[a,b)$ 的新 origin 列表是整数

$$\max(a,58)\le u<b-29,$$

即 $u\ge58$ 且 target $u+29<b$；过去上下文可早于 stage block。按新 $u$ 本身归属 origin-cycle。必须由该规则重新枚举全部 fit/calibration/validation/test 支持，不能继承旧 $b-58$ origins，也不能将旧 $t$ 列加 29 后平移 fold。两臂共用 chart、origins、target、cycle weights；History 仅末尾追加 3 维 $x_{u-58}$。

每个 stage 继续使用 B1 fit-frame-only channel scaling 和 PCA3，输出是共享 fold-specific whitened PCA 坐标、3D、identity scale。各臂独立拟合自己的 input scaler 与 GMM 参数；不跨 fold 对齐 PCA chart。

两臂都使用 B1 primary GMM 完整候选流程：$K_{mix}\in\{1,2\}$、五个冻结 $\eta$ 值、native 3D calibration 的 81 点温度网格、native 3D validation NLL 选参、原 tie-break 和失败规则。Validation 必须对同一个直接 3D target 打分；不得沿用旧 `state_h` 的 composed 6D 选择语义。单个预先声明的 candidate/start failure 只审计并排除失败项，继续考虑其他预先定义的有效候选；全 grid 无效则失败。选中配置的 final refit、final calibration 或 score 失败为终态，不得换 runner-up；unexpected exception 不得伪装成候选失败。主指标是精确 NLL，不新增 ES、ED、sampler 或额外头。

## 🧪 解析 synthetic controls

| Control DGM | oracle 的 History − Baseline | 作用与解释边界 |
| --- | ---: | --- |
| 匹配 sourceVAR2 | $0$ nats | 完整 rank-3 无噪声 instantaneous observer 下，$Y_u$ 可恢复 $x_u$；VAR2 的一步真值只依赖 $x_u,x_{u-h},D_h$，older lag 不增益 |
| 匹配 residual lag-3，$\lambda=0$ | $0$ nats | 与 $\lambda=.5$ 匹配 baseline 边际及 one-h law 的充分 null |
| 匹配 residual lag-3，$\lambda=.5$ | $-0.43152310867767135$ nats | oracle History 条件分布使用 $x_{u-2h}$ 的 residual；作为已知不充分方向控制 |

对 lag-3 控制，令 $\rho=x_{u-2h}-m_{u-2h}\sim N(0,I_3)$。Baseline oracle 为 $N(m_{u+h},I_3)$，History oracle 为 $N(m_{u+h}+\lambda\rho,(1-\lambda^2)I_3)$，故

$$\mathbb E[\Delta_{\mathrm{CH}}]=\tfrac32\log(1-\lambda^2),$$

$\lambda=0$ 时为 0，$\lambda=.5$ 时为负的 0.4315231087 nats。旧 CAL2 的 composed-minus-direct 方向是相反符号；CH-1 不复用旧卡分数作证据。$K_I$ 与 $K_{AR095}$ 只表示宏创新跨-residue 相关敏感性括号，不是 calcium noise 估计。解析控制只校准合成方法，不提供生物留出证据。

## 🔐 正式 scope 与权限

正式 scope 仅含四个真实 record-fold tasks（record 4/6 × fold 1/2）、本卡两份非生产 synthetic fixtures 和确定性 oracle checks。真实 test periods 的 CH 模型可按独立 fit/selection/calibration 支持严格 held-out，但这些周期已在前序研究中查看，所以真实结果仍是回顾性探索性分析。两份 synthetic fixtures 只验证工程通路与解析条件律，不能估计有限拟合误差或假阳性率；旧 CAL Monte Carlo 结果不是 CH-1 证据。

实现/验证阶段不 decode 真实 Y。protocol 的 design-only execution/training/decode/replay flags 均为 `false`；两份 fixture 的运行权限及之后四个真实 task 的权限由独立 runtime receipt 绑定，不由本设计文件发放。source/metadata preflight 与 Phase 1 verification 通过后，DIRECTOR 将依据用户对紧邻 CH-1 提案的明确“同意。”，为四个 record-fold tasks 发行新且独立的 `execution_authorization`；不迁移旧 CAL 授权，也不伪写“请开始训练”。本卡不含 R=100 或其他 Monte Carlo profile。

## 🚫 结论边界

真实记录即使 $\Delta_{\mathrm{CH}}<0$，也只能支持本卡冻结有限模型在已提供 processed 序列上的探索性 held-out 预测风险改进。真实信号 origin 为 `cleandata_smoothened2`；本卡不验证上游平滑/预处理是否严格因果，不据此声称从原始采集时钟起的在线无泄漏预测，也不能排除上游时间混合。无需 raw CFP/YFP 或新增数据；这个未知项不是停实验理由。全当前 $Y_u$ 并不保证有限函数族充分；函数失配、估计误差和校准/选择偏差仍是解释。结果不能被写成拒绝条件独立、$\mathrm{CMI}>0$、真实状态不充分、非 Markov、物理记忆或跨动物迁移。synthetic controls 可验证这些指定 DGM 下的解析 oracle 和方法流程，不会把已看过的真实 test periods 变成新的生物留出。
