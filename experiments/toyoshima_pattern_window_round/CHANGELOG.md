# 变更记录

## Toyoshima pattern-window 冻结执行

- 完成冻结的 pattern-window 实现、严格 protocol、实验卡、窄范围合成验证及 metadata-only preflight；Gate1 经 Oracle 技术审查通过并由 parent 明确批准。
- 在不改动原候选 release、protocol、core、runner、卡、测试或预检文件的前提下，单线程依序运行 sample6 (`record6_pattern_window`) 与独立 refit sample4 (`record4_pattern_window`) 各一次。两次 Python CLI 退出码均为 0，完整 stdout/stderr 与实际批准文件绑定保存在各自 `cli_command_receipt.json`；完整结果、输入/依赖身份和 replay 数据均保留在各自 `runs/` 目录。
- 按预先约定公开四个 record × horizon 对比：sample6 H10/H30 的等周期平均 ΔNLL 分别 `+4.272660`、`+8.472647`；sample4 分别 `−0.414827`、`+0.364511`。同时在结果报告中保留中位数、NLL/ES 改进计数、校准支持、CRPS、覆盖率、负原始 SD 支持概率、周期/相位/within-cycle 支持以及全部限制，不挑选“胜出”时域或记录。
- Gate2 独立数值重放已技术通过：冻结参考命令退出码 0，29,798 项比较（其中 20,250 个数值数组比较），0 失败，最大绝对误差 `1.1198153515579179e-11`。此为数值核验，不是统一科学接受门槛；四项 scientific contrasts 不变。
- 结果与精确身份见 `README.zh-CN.md`、`RESULTS.zh-CN.md` 和 `.slim/deepwork/toyoshima_pattern_window_round.md`。

## 结果文档澄清

- 明确六维目标为同一三维 PCA 坐标的 3 个均值后接相同 3 个坐标的 3 个窗口内 SD；澄清 sample4 的零基 half-cycle interval indices 20/21 在两种 clock 重构下相差一帧而 full-cycle edges 一致；NPZ 的 243 个数组是每个文件的数量。
- 明确只有两只动物，周期不是独立动物重复；保留 sample4/H10 局部 NLL 优势及较差 ES，不设统一否决。区分未来点均值与校准联合协方差的待检验替代解释；另行 common-covariance/point-mean 诊断只作为未执行的后续提议。
- RESULTS 说明直接窗口回归不是可迭代状态转移/free-run，6D joint NLL 不是 temporal joint likelihood。README 收录从工具历史逐字取回的两条真实 launch shell 字符串，只作审计、未执行。Gate2 数值技术核验现已通过；不构成科学接受。

## Gate2 数值复核与产物恢复

- Oracle 报告位于 `review/gate2_numerical_review.json`；原 pre-decode exit-1 报告保留于 `review/gate2_predecode_blocker.json`。
- 四个暂缺 NPZ 从 DriveFS `canceled_uploads` 按原路径映射 lines 253–256 恢复；没有 producer 重跑或确定性重构。用户指定 `lost_and_found` 映射 lines 27–30 对应先前已存在的四个产物，未用于覆盖。
- 恢复记录及用户目录映射见 `artifact_recovery_receipt.json` 与 `artifact_recovery_search_addendum.json`。Addendum 更正 record4/outer_2_H30 恢复收据中的 SHA 抄录；以冻结 run receipt artifact index/Gate2 输入身份记录值 `79369e5b124638b4c719ce0f38cd655d2f94edf3809098c53026ef560144f545` 为准。原 recovery receipt 保持原字节/SHA；未改 NPZ、运行收据或科学结果。