# Toyoshima closure pilot — record-6 retrospective results

_内部、回顾性单记录实验记录；不是投稿稿件、机制结论或论文批准。_

---

**状态：** Gate 1 技术审核已接受；实际 A→B→C 顺序执行完成。Oracle 已完成 Gate 2 数值重放及 A/B/C 与 README 的最终窄范围事实/叙述一致性核对。当前 Oracle 审查记录为 [`review/GATE2_REVIEW.md`](review/GATE2_REVIEW.md)；如最终闭环报告另存文件，将在此链接。Producer 不写入 `review/`。全程只有两次技术审查（Gate 1、Gate 2）；Card C 原生 offset 1 修正是 Gate 2 的受限技术跟进，不是第三次审查。

**审查后文档注记：** Oracle Gate 2 审查绑定的 README 版本 SHA-256 为 `e6f5512e60227026d22298ab4690aa7a4cb69c30f9be6cee9db9c21fda0841fb`；此后仅澄清未执行下一轮记录的通道维度，Parent核对；本轮数值/模型/判定未改。

## 📋 冻结协议与数据边界

规范协议 [`protocol.json`](protocol.json) 的 SHA-256 为 `72128877f8bcdec7eb8942cce5869aa2519ddcac3327db42319b6f832e282cda`；Parent 的 Gate 1 释放记录见 [`gate1_release.json`](gate1_release.json)。Gate 1 仅接受实现、泄漏边界和合成证明，不代表任何科学 PASS。原始定义见 [`experiments/toyoshima_closure_direction_review/`](../toyoshima_closure_direction_review/) 和 [`experiments/toyoshima_observable_state/data_contract/contract.json`](../toyoshima_observable_state/data_contract/contract.json)。

- 唯一数据根为仓库同级 `../data_ladder/c_elegans_salt`；sample 6 / animal 6，存储信号 `(83,6000)` float32、83个唯一 literal labels，名义刺激 `(1,6000)` float32。分析使用全部83通道、`Y[frame,channel]`；仅从 channel-first 文件转置一次。
- 每行 `tau=1/5.708529939465131` 秒为名义时钟；实际采集时点/刺激递送浓度未测。状态是完整连续 `L=344` 帧×83通道缓冲区及名义 phase/schedule。16个稀疏 lag 仅用于拟合参数化，预测输出仍为全部83通道。
- 预检记录 [`preflight_record6.json`](preflight_record6.json) 含完整文件 SHA、字节数、83标签顺序和周期边界。输入 SHA：signal `d47c4b4348ba20794d5edbbb8d41af7844a2da2a9c1b728af408e6386cf72f19`，labels `eeb81e01728d7440f1806c8177cdf63047e6dc47d3d38eb0ae1f7b0082f0bafd`，stimulus `7ae700eb63aece6b8d872a3e49b71d582bbc5ada38d226486f1c3d0937a43210`，trials `1bd9937e77e118b9f9e511ab9780ea79dddb195f985496231bd3b24de95baf58`，manifest `5dad5be8ed3c7f9137629a769221b1803d142d7d844220d060b19e864ab2f182`。未读取 raw YFP/CFP/movie，未下载、安装、上传数据或调用外部 API。
- Python `3.11.17`、NumPy `2.4.6`、SciPy `1.17.1`；单进程，5个 BLAS/OpenMP 线程变量固定为1，seed `20261112`。资源路径按8 GiB内存约束执行；没有安装依赖或记录硬件指纹。
- 冻结 horizon `[1,6,29,58,171,343]` 帧对应约 `[0.175176448,1.051058690,5.080117002,10.160234003,29.955172665,60.085521778]` 行时钟秒；mask 29/58帧对应5.080117002/10.160234003秒。30/60秒映射不是实测物理延迟。

## 📈 实际结果摘要

| 卡 | 结果 | 主要观察 |
|---|---|---|
| A | [`RESULTS_A.zh-CN.md`](RESULTS_A.zh-CN.md)；receipt SHA `3bcbba948ec5ddbf63376a4353641670129a9e04f7122012be514cd447c24d45` | History ARX 7/7 留出周期都优于 phase-only，但也在7/7周期都劣于更强的 current+phase 基线。History 的90%联合椭球覆盖为 outer_1 `0%`、outer_2 `3.15%`，远低于名义90%。直接 q₂ 与组成 q₁ 的有限模型差异大，不能单独证伪真实状态闭合。 |
| B | [`RESULTS_B.zh-CN.md`](RESULTS_B.zh-CN.md)；receipt SHA `b72abe4f698852b01f7f6c7d645e2d2841a15e49d220a2d880e20f1a54e623d6` | PSD、跨通道矩、相位条件统计与周期持久性结果混合。第二折 history 的4个相邻周期持久性均值中，3/4 符号与观测不同（13–14 对同为负号）；不支持广义模式闭合。 |
| C | [`RESULTS_C.zh-CN.md`](RESULTS_C.zh-CN.md)；最终 amended receipt SHA `17877822addcc42e0cb27c1d7b54db87a16a2ccd60c8a1deabc30ceac1141986` | 10个 episode、全83通道 mask；返回/恢复预测均在同一帧吸收前评分。current/history 高维返回似然造成64粒子 ESS 退化，这是固定过滤算法诊断，不是生物失败。原始C不可变，amended C 仅新增冻结的 native offset1 指标。 |

全部分析是单只动物、单条名义输入、含整段均值/方差预处理且时间支持未知的 retrospective processed-signal forecast；不声称严格在线物理神经元 `f`、生理遮断、行为 F1、新输入迁移、群体规律、latent-regime、attractor 或拓扑结论。history ARX 的结果只涉及冻结的正则线性高斯家族，不证明 history sufficiency，也不反驳未测的非线性/条件混合模型。

## ⚙️ 实际执行与身份

外层完整周期顺序切分：训练 `[0,10)` / 测试 `[10,12)`（一帧685起点，q₂ 684）；训练 `[0,12)` / 测试 `[12,17)`（一帧1712起点，q₂ 1711）。Card B 与 C 复用 A 保存的冻结模型包，不重新拟合。实际 A/B/C CLI：

```sh
./.venv/bin/python experiments/toyoshima_closure_pilot_round/run_pilot.py run --card A --run-id record6_closure_20261112 --gate1-protocol-sha 72128877f8bcdec7eb8942cce5869aa2519ddcac3327db42319b6f832e282cda
./.venv/bin/python experiments/toyoshima_closure_pilot_round/run_pilot.py run --card B --run-id record6_closure_20261112 --gate1-protocol-sha 72128877f8bcdec7eb8942cce5869aa2519ddcac3327db42319b6f832e282cda
./.venv/bin/python experiments/toyoshima_closure_pilot_round/run_pilot.py run --card C --run-id record6_closure_20261112 --gate1-protocol-sha 72128877f8bcdec7eb8942cce5869aa2519ddcac3327db42319b6f832e282cda
```

| 执行 | Receipt 状态 | Python / wrapper exit | 事实记录 |
|---|---|---|---|
| A | `complete`，target evaluation true | Python exit **unknown/uncaptured**；zsh wrapper exit 1 | CLI 已写完整 `card_A.json` 和冻结模型包；wrapper 随后因向只读 zsh 特殊变量 `status` 赋值而失败。不得把 receipt 当成 Python exit 0；未重跑 A。详见 [`card_A.execution.json`](execution_logs/record6_closure_20261112/card_A.execution.json)。 |
| B | `complete_descriptive` | 0 / 0 | [`card_B.execution.json`](execution_logs/record6_closure_20261112/card_B.execution.json)。 |
| C 原始执行 | `complete_filtering_diagnostic` | 0 / 0 | 原始 `card_C.json` 与日志保持不可变。 |
| C amendment attempt 1 | 无 amended receipt | 1 / 1 | Inline driver 的错误类型断言把协议描述字符串误比为整数列表；`_verified_inputs` 已核对并加载 Y，但在 `run_card_c` 前停止，未评分 target。日志和 traceback 保留。 |
| C amendment attempt 2 | `complete_filtering_diagnostic` | 0 / 0 | 仅 C-only 重用 A 模型、相同 schedule/seed；完整 argv/stdout/stderr/时间/hash 见 [`card_C_amended.execution.json`](execution_logs/record6_closure_20261112/card_C_amended.execution.json)。 |

唯一源代码改动为 `pilot_core.py` 两个 C recovery landmark 集合加入冻结 native offset1；协议 `protocol.json` 未改。Gate 1 core SHA `483cb70094bcfd76d3ac618ea33ba7090bdb21b6d5246bdda1925ac94a414d1b` → amendment core SHA `e119304a44716b8847e46c932b5bc129cb516c67485d54c260ac455e568772fd`；测试 SHA `42fb0ab7e3ae29fd30efe838b29d4d7149136d080957433173f980b7e19d8509`；CLI `run_pilot.py` SHA `dd6fef4e4708b3433adc73c8fa1c004587e9800cfab459948cb8fea960237ec6`。原始 C 与新 C 除30个粒子模型列表和10个 persistence 列表新增的 offset1 项外完全 JSON 相同；比较证据见 [`card_C_amendment_comparison.json`](execution_logs/record6_closure_20261112/card_C_amendment_comparison.json)。

amendment 唯一的窄回归测试（fps=2，故旧的1秒转换为frame2而非frame1）命令：

```sh
./.venv/bin/python -m unittest discover -s experiments/toyoshima_closure_pilot_round -p test_pilot_core.py -k test_first_native_recovery_score_conditions_on_return_observation -v
```

结果：exit0，`Ran 1 test in 0.020s; OK`。Phase 1 的结构预检、三项窄测试和合成 A/B/C smoke 证据见 [`phase1_smoke.json`](phase1_smoke.json) 与 [`phase1_release_candidate.json`](phase1_release_candidate.json)；这些不冒充实际分析结果。

## 🎯 唯一未测试的下一假设

**修订假设：** 在另一个预先指定的独立动物/同类名义 schedule 上，history ARX 不会稳定地超越 current+phase；本轮 history 相对 phase-only 的改善可能主要由当前观测而不是额外历史贡献。**下一比较：** 沿用 Card A 冻结特征定义、周期切分与容量选择规则，在该新动物记录内重新拟合并做留出复验（不迁移本记录参数）；使用该新记录输入契约预先冻结的全部可用通道上的完整 d 维联合 proper scores（d 由该记录输入契约确定，不要求与本记录83通道硬匹配），只比较 phase-only、current+phase、history ARX。**反证标准：** 在完全匹配的留出周期上，history ARX 相对 current+phase 同时改善 full-vector joint NLL 与无偏 energy，并且没有 nonfinite/skip 支持缺口；否则不声称额外历史增益。该比较不属于本轮，不用当前 outer scores 选特征或参数。

## 🔗 独立审查与交接

Oracle 只读 Gate 1/数值材料包括 [`review/PREFLIGHT_CHECKLIST.md`](review/PREFLIGHT_CHECKLIST.md)、[`review/REFERENCE_PROBE_REPORT.md`](review/REFERENCE_PROBE_REPORT.md) 与当前 [`review/GATE2_REVIEW.md`](review/GATE2_REVIEW.md)。Gate 2 数值重放及最终窄范围事实/叙述核对均已完成；Producer 不创建或修改 `review/` 内容。