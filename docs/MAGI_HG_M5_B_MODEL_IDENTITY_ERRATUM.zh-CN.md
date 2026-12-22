# MAGI-HG M5-B 模型身份勘误（Audit Erratum）｜S3 ≠ 完整 SLDS

**审计来源**：用户代码级审计，2026-12-16（直接检查 M5-A 执行器 / M5-B 分析器 / M5-B 冻结设计，而非仅结果报告）。
**性质**：实质性模型身份映射错误，非报告措辞问题。原始归档全部保留、逐位不改；本勘误为文档层修正。

## 1. 证据链（代码逐行）

| 位置 | 事实 |
|---|---|
| `experiments/magi_hg_round/m5a_coarse_graining.py:161` | C0：`family = "linear"` |
| 同文件 :162-166 | C1_mean：`family = "switch_mean"`；C1_cov：`family = "switch_cov"`（`fit_switching`，真实切换模型） |
| 同文件 :171-172 | **C2：`model = arms.fit_smooth_nonlinear(z_fit, linear, rank=2, ridge=0.001, qfloor=1e-6)`，`family = "smooth_nonlinear"`** —— 平滑非线性残差动力学，**无任何离散 regime 切换结构** |
| `experiments/magi_hg_round/nl1_models.py:482` | `fit_rslds` 存在于库中，但 M5-A **从未调用** |
| `scripts/magi_hg_m5b_significance.py:32` | `ARMS = {"S0": "C0", "S1": "C1_mean", "S2": "C1_cov", "S3": "C2"}` —— S3 被映射到 smooth_nonlinear |
| `docs/MAGI_HG_M5_B_SWITCHING.zh-CN.md:25`（冻结预注册） | S3 = `C2` 被标注为「**完整 SLDS**」——**错误被冻结进预注册本体** |
| `docs/MAGI_HG_M5_B_SWITCHING_RESULTS.zh-CN.md:21` | Δ_full 标注为「完整 SLDS 增量」，均值 −12.14% |
| 同文件 :13, :44 | 「HB_close：小鼠 switching 动力学方向正式关闭」「完整 SLDS 的增量伤害更大」 |

## 2. 正确映射表（修订）

| M5-B 名义模型 | 实际继承模型（M5-A family） | 身份是否匹配 |
|---|---|---|
| S0：线性 | C0 `linear` | 是 |
| S1：均值切换 | C1_mean `switch_mean` | 是 |
| S2：噪声切换 | C1_cov `switch_cov` | 是 |
| S3：完整 SLDS | C2 `smooth_nonlinear` | **否** |

## 3. 影响分析

**Δ_full = −12.14% 的真实语义**：平滑非线性残差动力学模型相对于较优部分切换模型的风险差。**不是**完整 Switching Dynamics 相对于部分切换模型的增量风险。完整 SLDS 与 rSLDS 在整个小鼠线中**从未被拟合、从未被评估**。

**逐项影响**：

| 结果 | 影响 |
|---|---|
| Δ_mean（S1 vs S0） | 不受影响——C1_mean 确为 switch_mean，均值切换结论的证据基础成立 |
| Δ_cov（S2 vs S0） | 身份不受影响，但原本即 void 主导（5/6 动物 EM 不可拟合） |
| Δ_full（S3） | **语义整体失效**——数值本身忠实于 M5-A 归档，但测量的是错误的模型对比 |
| HB_close | **不能作为「完整 switching 已被否决」的科学结论**。关闭判定的 S3 支柱建立在身份错误之上 |
| 逐位继承核验 | 依然成立但**不构成辩护**：SHA 一致/逐位复现只能证明数字继承正确，不能证明继承的模型具有正确的科学含义 |

**HB_close 中仍然成立的部分**：均值切换无益且有害（Δ_mean −4.77%，5/5 有效动物全负）；噪声切换实践不可拟合。这两条不依赖 S3 身份。

**HB_close 中失效的部分**：「完整 SLDS 增量伤害更大（−12%）」「regime 切换动力学对所测神经群体的预测无必要成分」作为对完整 switching 形式的覆盖性结论——该覆盖不存在。结论 48 行的边界声明（「关闭仅覆盖 K∈{2,3} 等口径」）不足以挽救：问题不是口径边界，而是**被测对象身份错误**。

## 4. 修订后结论状态表

| 结论 | 修订后状态 |
|---|---|
| 均值切换 | 有限证据不支持 |
| 噪声切换 | 多数动物不可拟合，证据不足 |
| 平滑非线性残差 | 当前条件下不支持（即原 Δ_full 的真实内容） |
| 完整 SLDS | **尚未真正执行** |
| rSLDS | **尚未真正执行** |

小鼠 switching 科学问题**重新开放**。是否/何时以正确模型回答，取决于观测接口演进（见 7.3 方向讨论：泊松计数观测律下的 M6-3 Count Switching LDS 才是合格的检验场所，而非 1000ms 池化率上的 SLDS 重跑）。

## 5. 处置

- 原始归档一字节不改：`m5a_coarse_graining_v1_results.json`、`m5b_switching_necessity_v1_analysis.json`、两个冻结协议 JSON、冻结预注册文档（含错误本体，作为 provenance 保留）。
- `MAGI_HG_M5_B_SWITCHING_RESULTS.zh-CN.md` 加勘误横幅与判读修正（归档数字保留，原计算逻辑不重跑）。
- 负结果纪律不变：本勘误本身按同等标准归档。

## 6. 元教训（流程层）

冻结链保证了**执行完整性**（不可篡改、逐位复现），但不能捕获**映射层语义错误**——本错误在预注册撰写时即引入并被冻结流程忠实保全。后续协议在 freeze 时应增加**模型身份断言门**：分析器 ARMS 映射逐项对照执行器 `family` 标签自动核验（机器可查的不变量），不一致即冻结失败。此门不依赖人工审计运气。
