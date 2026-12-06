# B1 核心纯合成预核验

_限于只读 `kernel_core.py` 的小型独立数值 probe；不是正式 Gate 1，也不解除真实预检或训练 HOLD。_

---

## 📋 Probe 范围

- 之前核心 probe 对应 SHA-256：`b6e7df61edd7f04c0227b9b60ad390bb03d30c4402cf2122023bf1de64d2f692`；补充的大公共负偏移上尾边界 probe 对应 `ae7d0b19d999ace4c18415283b003b333cc0408dc3560be1da8d513da5ed7f98`，各自运行前后 hash 均相同
- 使用现有 `.venv`、NumPy/SciPy 和固定低维合成输入；未读真实数据、未改源码、未运行真实预检或训练
- 校验基于独立 SciPy Gaussian logpdf/CDF 与直接 Schur 公式；严格 JSON `allow_nan=false` 后重载

## ✅ 已通过的数值检查

| 路径 | 独立检查 |
| --- | --- |
| `PCAChart` | 256×6 合成帧（5 个变化通道和 1 个常量通道）；前三白化坐标 population covariance 与 `I₃` 在 `2e−12` 内一致，符号方向、常量尺度及 JSON 重载变换一致 |
| K1 条件 GMM | 固定非对角 joint Gaussian；与 Schur 条件均值/协方差、SciPy Gaussian logpdf 和 temperature-scaled 两坐标 PIT 一致；JSON 往返结果一致 |
| K2 条件 GMM | 对 256 行、1D 输入/2D 输出的固定 PCG64 合成数据实际拟合一次 `K=2, η=0.5`；未比较组件标签或 pin 选中起点。拟合后输入后验、Schur 条件参数、mixture logpdf、`T=10^0.25` 的 Rosenblatt PIT 与独立 SciPy/解析公式一致，JSON 往返结果一致 |
| K2 PIT 上尾 | 单个普通输入 `x=0`、普通前缀值和极大末坐标 probe：输入 posterior 权重和误差为 0，PIT 为 `[0.5064885395025431, 1.0]`，未触发上界误报；仅是一个点，不证明普遍边界安全 |
| Ridge Gaussian consumer | 一个显式序列化仿射 Gaussian 参数例；预测、temperature logpdf、两坐标 Gaussian PIT 与独立公式一致，JSON 往返一致；未验证 Ridge 拟合程序 |

第一次 probe 与 Producer 同时改动 `ConditionalMixture` 时遇到旧构造器/新字段不匹配并中止；该次不计作数值结果。按新快照重读后才运行上述 probe，hash 在该次运行期间稳定。

## ⚠️ 大公共负偏移的概率归一化发现

按要求只跑一个不同边界点，源 SHA-256 `ae7d0b19d999ace4c18415283b003b333cc0408dc3560be1da8d513da5ed7f98` 前后稳定。构造 K2：`π=(0.5,0.5)`，两组件输入均值/边际方差相同 `(0,1)`，两组件 joint covariance 均为 `I₄`、输出均值均为零；取 `x=√2000`、输出 `[1000,1000,1000]`、`T=1`。两个输入 log component weights 均为 `−1001.6120857137647`，理论 posterior 恰为 `(0.5,0.5)`，各坐标组件 CDF 为 1。

实际 `log_weights` 为 `[-0.6931471805598903, -0.6931471805598903]`，线性权重各 `0.5000000000000275`，和为 `1.000000000000055`；`rosenblatt` 因严格 `u>1` 检查抛出 `NumericalFailure(status="nonfinite_score")`。这是大公共负偏移相减的归一化舍入，不是稀有输入组件或目标翻转；该次错误如实保留，未 clip 或抑制。应在概率域用稳定归一化（例如对 log weights 先减行最大值再 softmax，或对加权 CDF 除以后验质量），并保留真正非法概率的 typed failure。

## ⏳ 正式阶段审查仍需的证据

- 未触碰已知稀有组件 posterior-underflow 回归分支；其修复不由本次普通 posterior/上尾 probe 证明，也未重跑已报告的失败情形
- 等 pipeline 修复后，direct GMM 与 Ridge 的 6D joint Rosenblatt 要把观测和 law 的 mean、covariance 一并按 `[3,4,5,0,1,2]` 重排，再以非对称均值/非平凡协方差的独立 6D Gaussian Cholesky-Phi 结果核对；NLL 仍使用 native `(x₂,x₁)` 顺序，不 pin order 字段
- 可复现 oracle 取非对称 `μ=[0.7,−0.4,1.2,−1.1,0.3,0.9]`、`y=[0.8,−0.1,1.0,0.5,−0.7,0.2]`，令 `Σ=L Lᵀ`，其中 `L=[[1.2,0,0,0,0,0],[0.15,0.9,0,0,0,0],[−0.2,0.1,1.1,0,0,0],[0.4,−0.1,0.2,0.8,0,0],[0.1,0.25,−0.15,0.3,1.3,0],[−0.05,0.2,0.35,−0.12,0.4,1.0]]`；以 `p=[3,4,5,0,1,2]` 同步取 `μ[p]`、`Σ[p,p]`、`y[p]`，独立算 `u=Φ(solve(cholesky(TΣ[p,p]), y[p]−μ[p]))`，再比实际 direct-GMM/Ridge Rosenblatt 结果。数值 fixture 用来检验接线，不读取或 pin 任何模型的 order 元数据。
- 还需以实现的实际 data→forecast adapter 和共享 sampler 做未来真值 mutation：固定 chart/PCA、参数、驱动、origin、seed 与合法过去输入，仅改 origin 后合成 neural 值；自由生成必须不变，truth 反映改值，NLL 可变化，不能用孤立 unused-field 或 mock/echo 测试替代
- 本次不含完整 K1 VAR(2) 131072-draw oracle、K2 production grid、synthetic pipeline/CLI 证据或正式 Gate 1；这些仍按阶段计划集中审查