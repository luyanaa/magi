# Toyoshima B1 状态核设计

_科学问题与拆分已定义，模型规范已定义；本目录仍非执行发布包。_

---

## 📋 状态

| 项目 | 状态 |
|---|---|
| 科学与模型规范 | `MODEL_SPEC_DEFINED_NO_EXECUTION_RELEASE` |
| 训练与真实数据数值解码 | **HOLD；未执行** |
| 可执行 runner、模型实现与执行卡 | 尚不存在；`model_protocol.json` 是规范，不是可执行程序 |
| 旁路 A：共同协方差评分归因诊断 | 未执行 |
| 独立数学审查 | 已完成；不构成执行发布 |
| 模型规范审查 | 见审查与修订处置记录，不代表执行发布 |

规范一致性回执记录为 63 PASS / 1 FAIL（exit 1）；唯一 FAIL 是无效文字匹配断言，不应表述为全部检查通过。修订处置见[模型规范审查](review/MODEL_SPEC_REVIEW.zh-CN.md)。

## 🔗 导航

- 主科学协议：[B1_PROTOCOL.zh-CN.md](B1_PROTOCOL.zh-CN.md)
- 已定义的模型规范：[MODEL_SPEC.zh-CN.md](MODEL_SPEC.zh-CN.md)
- 规范性机器可读 JSON：[model_protocol.json](model_protocol.json)（不是可执行程序）
- 规范一致性回执：[model_spec_check.json](model_spec_check.json)
- 既有窗口分析：[实验卡](../toyoshima_pattern_window_round/EXPERIMENT_CARD.md)、[结果与限制](../toyoshima_pattern_window_round/RESULTS.zh-CN.md)
- 既有两帧联合与组成比较：[Card A 结果](../toyoshima_closure_pilot_round/RESULTS_A.zh-CN.md)
- 规范审查与预检：[模型规范审查/修订处置](review/MODEL_SPEC_REVIEW.zh-CN.md)、[MODEL_PRECHECK](review/MODEL_PRECHECK.zh-CN.md)
- 科学数学审查与预检：[B1 数学正式审查](review/B1_MATH_REVIEW.zh-CN.md)、[B1 数学预检](review/B1_PRECHECK.zh-CN.md)

本科学稿定义候选 delay state、`h=29`/`2h=58` 帧目标、受驱动一步核组成、直接两步分布与对照/估计量；两记录在拟合阶段分别重拟 PCA，“同一坐标”只指同一阶段内的 direct、composed 与参考模型。模型规范已选择解析条件化的 joint shrinkage GMM（`K=1/2`），并纳入 full-Y/nested 同族 GMM 参考与 full-Y Ridge 锚；超参数、选型、校准、采样与失败规则以模型规范及规范性 JSON 为准。规范定义不等于 runner、模型实现、合成数值验证或执行发布，训练保持 `HOLD`。
