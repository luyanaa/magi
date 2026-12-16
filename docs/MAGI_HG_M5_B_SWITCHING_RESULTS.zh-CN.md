# MAGI-HG M5-B 结案报告｜小鼠 Switching 方向正式关闭（HB_close）

> ⚠️ **勘误（2026-12-16，代码级审计）**：本报告的 S3 模型身份映射错误——M5-A `C2` 实为 `smooth_nonlinear`（平滑非线性残差动力学），非完整 SLDS。Δ_full 的语义、以及 HB_close 作为「完整 switching 已被否决」的覆盖性结论**失效**；均值/噪声切换两条结论不受影响。完整勘误见 [`MAGI_HG_M5_B_MODEL_IDENTITY_ERRATUM.zh-CN.md`](MAGI_HG_M5_B_MODEL_IDENTITY_ERRATUM.zh-CN.md)。以下原文保留作为 provenance，判读以勘误为准。

`scored=false` · `promotion="none"` —— 机制归因轨道终章，不构成 leaderboard 候选。

- **预注册**：[`MAGI_HG_M5_B_SWITCHING.zh-CN.md`](MAGI_HG_M5_B_SWITCHING.zh-CN.md)
- **协议**：`results/magi_hg/m5b_switching_necessity_v1_protocol.json`（SHA-256 `0c0aecc27d32167e149627ca6978fb1d655af8bf776f8bca8f024be671d412d4`）
- **测量继承**：M5-A 冻结归档 `results/magi_hg/m5a_coarse_graining_v1_results.json`（SHA-256 `c0255beea75d2af4828a17bfdd5078205c38d1e2b5b3d20af5bc9e20426b209d`，双亲哈希执行时逐项核验通过）——本实验未重新拟合任何模型
- **分析归档**：`results/magi_hg/m5b_switching_necessity_v1_analysis.json`
- **执行成本**：纯分析层，秒级；零拟合、零传输

## 1. 判定（预注册判据逐字执行）

**HB_close：小鼠 switching 动力学方向在 1000ms/NL1 率接口/K=2 口径下正式关闭。**

三个成分比较（K=2 主判定）无一存活：

| 比较 | 成分含义 | 有效动物 | 跨动物 mean gain | uninformative-void | 存活（≥1%） |
| --- | --- | --- | --- | --- | --- |
| Δ_mean（S1−S0） | 均值切换 | 5/6 | **−4.77%** | 否 | **否** |
| Δ_cov（S2−S0） | 噪声切换 | 1/6 | −4.12%（单动物） | **是**（1<4） | **否** |
| Δ_full（S3−max(S1,S2)） | ~~完整 SLDS 增量~~ **实为平滑非线性残差增量（勘误）** | 5/6 | **−12.14%** | 否 | **否** |

K=3 敏感性：全部三个比较 uninformative-void（有效动物 2/0/2），不影响关闭判定——与预注册"K3 仅描述性"一致。

## 2. 逐动物明细（K=2，1000ms，负 gain = switching 输给基准）

| 动物 | Δ_mean | Δ_full |
| --- | --- | --- |
| CSH_ZAD_029 | −1.52% | −5.81% |
| UCLA034 | −2.16% | **+4.45%** |
| ZFM-02373 | −4.48% | −10.39% |
| ZM_2240 | −6.65% | −5.74% |
| ZM_2241 | −9.02% | −43.24% |

- Δ_mean 全部 5 个有效动物为负（Wilcoxon 单侧 p=1.0——方向根本不在 switching 侧）。
- Δ_full 唯一正单元 UCLA034 +4.45% 超过 1% 门槛，但跨动物均值 −12.14%，且预注册判据为**跨动物 mean gain ≥ 1%**——单动物阳性不满足；作为个体异质性现象归档备查，不构成方向存活。

## 3. 关闭证据链汇总（跨实验）

1. **斑马鱼 NL1（连续观测）**：switching 增益 ≤ +0.115%，switch_mean +0.086%、slds 生成 −5.88%——全灭。
2. **小鼠 M5-A（计数粗粒化）**：C2 在最高频 100ms 处 gain 均值 −3.55%，趋势方向跨动物不一致；HM1 undecided 源于 EM 不可辨识而非正向证据。
3. **小鼠 M5-B（本轮，确认性）**：在唯一尚存正信号的分辨率（1000ms）上，全部成分增量为负或不可辨识；Δ_mean 5/5 有效动物一致为负。

两条物种线、两种观测制度下结论一致：**regime 切换动力学对所测神经群体的预测无必要成分**。**【勘误修订】**均值切换不但无益而且有害（过拟合/不可辨识的代价）——此条成立；「完整 SLDS 的增量伤害更大（−12%）」**失效**：−12% 实测为平滑非线性残差模型的增量，完整 SLDS 与 rSLDS 在小鼠线从未被拟合或评估，switching 科学问题重新开放（见勘误 §4 状态表）。

## 4. 归因边界（预注册 §5 逐字生效）

- 关闭仅覆盖：**计数 1000ms、NL1 区域均值率接口、K ∈ {2,3}、EM 100 步容差**口径。不排除行为条件化、其他脑区、其他观测制度下的 switching 信号。
- Δ_cov 的 uninformative-void 参与关闭是预注册冻结的**实践必要性**解释：5/6 动物无法 EM 拟合噪声切换成分——理论可能性（"成分真实但不可辨识"）作为边界声明归档，不推翻关闭。
- 后续若要重开此方向，必须携带新拟合器件（如计数似然切换滤波）并重新预注册；严禁在本归档内追溯修改任何判据。

## 5. 边界声明

- `scored=false`、`promotion="none"`；关闭判定不构成任何 leaderboard 条目的晋升或降级依据。
- 负结果（方向关闭）按纪律与正结果同等归档：逐动物、逐比较、逐 K 值全部数值可复核。
- UCLA034 Δ_full +4.45% 个体阳性未删改、未排除，原样归档。
