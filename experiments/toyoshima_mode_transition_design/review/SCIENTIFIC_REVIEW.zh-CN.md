# Toyoshima 双通道窗均值预测设计：独立科学审阅

_仅审阅固定 DRAFT 文本；这是有限命题与方法边界审阅，不是结果分析、科学验收或选胜者。_

---

## 📋 审阅范围与版本

本次仅只读审阅以下两份 DRAFT，不查看 metadata inventory、信号 payload、gallery、results、loss 或 performance 输出：

| 文件 | 本次审阅的 SHA-256 |
|---|---|
| `experiments/toyoshima_mode_transition_design/DESIGN.zh-CN.md` | `6fd09eab190dbb6b899c69f0f581376f1a5af0bc1c3325251b1911247b1e6038` |
| `experiments/toyoshima_mode_transition_design/protocol.json` | `0363270c517d582c2147923b6521c1b51612d8fb656b9400ce35fedb3ec615f4` |

二者在所读版本中分别标为 `DRAFT` 与 `DRAFT_FOR_PARENT_REVIEW_NO_RESPONSE_READ_OR_FIT`。本审阅 pin 的是这两个精确内容版本；若后续只改变状态字段，须另记新 artifact hash，不能把本文件冒充为对未见新 hash 的复核。审阅在本次 closeout 会话中完成；未在本文件写入精确墙钟时间。

## 🔍 设计核查结论

对本卡明确限定的主要估计量，未发现 material contradiction 或会使该有限预测比较无法解释的 blocker。具体而言：

- **预测对象已收窄。** `Z∈R²` 是 RIMR/RMED 在固定名义 10 秒窗的两通道均值向量；目标是紧接下一窗的联合密度，不是原始轨迹、窗内波形、wholebrain state 或离散生物 regime。文稿承认窗口均值会丢弃窗内顺序与快速瞬态，且 10 秒只是采样几何，不是生理时间常数。因此合适的科学措辞是“已处理双通道窗均值表示上的一步条件预测”，而不是泛称预测 raw mode 或完整神经模式。
- **有限比较与符号明确。** `Δ_mode=NLL₂(Mt)−NLL₂(Mb)`；只有 `Δ_mode<0` 才是 Mt 的评分增益。正值表示 Mt 较差，零附近表示此固定流程没有可见的平均增益。NLL₂ 是二维联合密度 proper score 的每维缩放，不是均值误差。该比较能约束此 exposed cohort、此表示、此预测时距和这组固定拟合策略的外层留一动物预测风险；不能识别因果特征效应或生物机制。
- **source-only 与时间边界已写清。** 外层按物理动物留出且跨记录、跨 AN 排除；内层选择和 G 的 whole-animal nuisance cross-fit 继续按物理动物嵌套。目标的 `g_j`/`d_j` 只用截至当前 origin `Z_j` 的 prefix，模型/scale/shrinkage 不用目标拟合。与此同时文稿诚实说明 legacy whole-trace detrend、标准化及未知 median/fill/filter 时间支持阻断 online/causal 解释；nominal phase/time 不是实测时钟、鼻尖浓度或独立盐效应。
- **G 与 density 的解释范围一致。** G 被写成 pooled joint-2D prefix-mean/random-intercept 的 BLP 工作观察器，而非完整控制所有 record variance/slow volatility/measurement/preprocessing。`Mt` 的 `d_j=Z_j−g_j` 来自含当前观测的 prefix，且 `g`/GMM 参数不确定性不积分；文稿正确把解析 Gaussian conditional density 限定为给定 fitted parameters 与 plug-in `g` 的密度，而不称为真实无条件未来 law。`K=2` 也明确不是生物 regime 数。
- **support 与失败规则不是 effect veto。** 共同面板固定为 `[RIMR, RMED]`；record 24 因缺 RIMR 预先 unsupported，record 23 仍支持 animal 23 / AN0。primary 注册支持明确固定为 17 animals、19 units、19 joint-panel records、1,176 target rows；权重固定 animal→unit→record→window。任一技术失败使完整 registered-support mean unavailable，而不是按剩余对象重归一化；available-paired 汇总须另标 exploratory 并报告变化后的分母/权重/原因。有限极差分数保留，不以单个动物、stratum 或多数胜出设效果门槛。这是 estimand 可用性规则，不是科学结果的一票否决。
- **rivals 与边界已有覆盖。** protocol 列出稳定背景、共同未观测输入与相位/时间相关、慢漂移/非平稳/测量变化、上游全迹线处理及有限 source/分布偏移等解释，并规定负、非负与 persistence 对比的解释边界。正的预测增益仍不能区分有序时间耦合与背景、慢变、测量或处理来源；不胜 P 也不否定 dynamics。该卡作为同 cohort 的 exploratory analysis，而非新 cohort replication。

## 🧭 非阻塞的收尾澄清

以下不改变 primary estimand，但建议在最终冻结文本中把输出口径写得同样可复现：

1. protocol 已定义 marginal central-50%/central-90% interval coverage 的构造，但尚未明确若报告 pooled coverage 时是否使用与 primary 相同的 registered row weights/support，或按动物汇总后再等权。建议明确沿用固定 registered weights；若有技术缺失，则 full-support coverage unavailable、available-paired 另标 exploratory；也可改为只报告逐动物/逐单位的覆盖计数与分母，避免未定义的 pooled coverage。
2. `d_j` 的计算式是当前窗观测减去包含该观测的 prefix-background BLP，并非通常意义上仅由严格过去值形成的 one-step forecast innovation。公式已明确，所以不影响当前有限预测比较；为避免术语暗示潜在状态或预测误差，叙述上可优先称为“当前窗相对 prefix 背景的偏差/残差”。标题及正文对“模式”的限定也应继续和二通道窗均值定义绑定。

这些澄清不要求改结果规则或增加新分析。若最终决定不报告 pooled interval coverage，第一点可记为不适用。

## ⚠️ 结论与限制

本审阅没有读取实际标签库存、信号值、结果或损失，因此只检验文档内部定义与解释边界，不确认 cohort 几何的外部事实、不评价模型拟合可行性或实际预测效果，也不选择科学 winner。DRAFT→FROZEN 不能被本审阅解释为科学接受；若冻结内容有任何科学定义变化，应以新 artifact hash 重新 pin 并判断是否需要复审。精确墙钟审阅时间未记录在此文档中。

## 🔄 后续限定复核（两项澄清）

收到当前 DRAFT 的变更证据后，仅复读 protocol 的 `.scores_and_reporting.secondary_diagnostics` 与 `.predictors.Mt_mode` 两处；没有重审其他设计内容，也未读取代码、metadata、信号、loss 或 outcomes。依此窄范围复核：

- **Coverage 汇总口径已澄清。** 每个模型、每个registered target row及坐标计算各coverage指标，并按primary固定行权重汇总；同时报逐animal/unit计数。对某密度若required registered诊断行有技术缺失，则其full-support coverage unavailable；available-paired另标exploratory并报告变化后的support/weights/denominator，不影响有效primary NLPD。
- **`d` 命名已澄清。** Mt称其为“current prefix-background deviation”，并明确`g`的prefix含当前`Z_j`，所以它不是past-only innovation，也不保证独立、正交或white noise。

这两项在上述当前 DRAFT 段落中已解决。该补充仅确认所读的两个段落，不构成对整份更新协议的复审、冻结审阅或新的input-hash pin。初始审阅仍对应本文件前列的两份 DRAFT 哈希；变更通知所报当前 protocol SHA-256 为 `b0a4634b109b098fdeaf00b3589887b17283b16ec7c12d86e19c28ae8df4ae25`，本次未独立重算该哈希。
