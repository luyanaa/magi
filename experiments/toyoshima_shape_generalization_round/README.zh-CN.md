# Toyoshima shape generalization round：封存结果

_两个有限风险比较及独立技术复核均已完成；研究解释仍受已处理 cohort 与来源策略限制。_

---

## 📚 结果入口

| 卡片 | 主要问题 | 实际主要结果 | 完整报告 |
| --- | --- | ---: | --- |
| `matched_eta`（Card A） | 固定原始 full-P 均值与源误差栈，仅按 source-only X0 选出的共同 eta 重拟合 X1 | X1−X0 = **−0.00037590141055685223**；原始 X1−X0 = −0.010256022793909914 | [Card A 实际结果](matched_eta/RESULTS.md) |
| `transport`（Card B） | 对向 AN source-only 完整政策下，X1−X0 的固定目标权重 centered-error NLL2 | **−0.0010841759214935687**（独立复核 −0.0010841759214934676；差 `1.01e−16`）；NLL2 X0/X1 = 0.7802995750784141 / 0.7792153991569205 | [Card B 实际结果与 Gate3 复核](transport/RESULTS.zh-CN.md)

两卡均覆盖同一已处理目标支持：1,176 行、19 个 `animal|AN` 单元、17 个物理动物。A 的 P 均值是原始本地 full-P mean；B 的 P/G 政策是在 opposite-AN source roster 上建立。两臂在各自卡片内共享均值，但 A 与 B 的均值来源不同，因此 B−A 的绝对 NLL 不构成均值不变的受控比较。A 的 AN0/AN1 matched 差值分别为 −0.0115986027 / +0.0156565290；B 的两个来源方向也异号（见 Card B 表），不据此做 veto。

## 🧭 解释边界

观测到的全局负差值是本 cohort、固定权重与冻结来源策略下的有限风险线索，不识别因果效应、唯一 d 信息、纯协方差传输、潜在生物状态或动力学。共享均值本身使用 `d`；中心化误差二阶矩仍可能含均值偏差。历史 native full-P NLL2 `0.41850060344543255` 低于两卡的 shape-head 结果；该对照只作描述，且 B 改变了来源均值策略。

两卡 Gate2 / Gate3 的技术与数值闭环已由 Main 接受，**没有统一科学 PASS**。同一 processed cohort 已暴露，上游时间/域支持未知；这不是在线、因果、Markov、普适控制律或新鲜重复证据。

## 🔒 SEALED 决定

本地 residual-shape 路线已封存：不再做 feature、lambda、模型族、阈值或同类预测头搜索，也不启动新的拟合、打分或实验。后续另行审查单动物延迟/名义相位增广的预测与生成闭合，侧重可验证的预测/生成而非唯一机制识别；联合状态空间是可选模型路线，不预设实测输入或大模型，未声称新实验已完成。该审查不代表实现或实验已获授权。

## 📐 数学范围与审计证据

- [数学范围、零中心混合与均值偏差说明](MATHEMATICAL_SCOPE.zh-CN.md)
- [Gate1 冻结协议复核](review/gate1_protocol_review.json)
- [Card B Gate3 完整数值复核](review/gate3_real_audit_attempt8.json)
- [Main 技术闭环 disposition（非科学 PASS）](review/gate3_main_disposition.json)
- [Card A 结果与独立 Gate2 结论](matched_eta/RESULTS.md)
- [Card B 结果、执行绑定与竞争解释](transport/RESULTS.zh-CN.md)
