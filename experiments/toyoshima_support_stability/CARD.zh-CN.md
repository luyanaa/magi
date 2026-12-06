# Toyoshima support-stability 后续研究卡

*基于已暴露 Toyoshima cohort 与固定 B0/B1/BH/BQ 结果的 post-hoc 描述性后续分析；冻结新风险摘要，不是 blind preregistration 或新数据 replication。*

---

## 目的与证据边界

检验固定 held-out domain 内，BH 相对 B1 的新增历史项差异是否随当前-only 风险而变化，并以 BH 相对 BQ 作非嵌套参照。只汇总已存四模型 loss、leverage 与冻结 feature；不新增模型、不重拟合、不改模型、不重新打分，也不把风险关联称作因果或机制。

| 输入 | 固定 SHA-256 |
|---|---|
| BQ `results.json`（2,569,313 bytes） | `354ac5d9562314dfa7f29e1f2a9be3877b3a65b8bf635eeb9b8f71dd026d5762` |
| BQ `run_receipt.json` | `55bec2cfc3a305d2a6f6a9bc4a7f3c9fd1624069b4feae5d5ba7ad284d719556` |
| BQ `audit/numerical_run_receipt.json` | `4d0043654788fe2b4c10576edefa85e08f3b2264b1b90e0d0804a745e91bbe39` |
| BQ `audit/claim_review_receipt.json` | `4bb00ffbe4c4e173bd9be5788a6abca1b7e70528bb87d0e39f52262edde2fade` |

冻结队列含 20 records、17 physical animals、19 animal×AN、65 anchors、860 blocks、260 episodes、80 record-neuron slots、76 animal×AN×literal-neuron units、8 AN×neuron strata。既有 common domain 为 62 scored units（207 episodes、64 records）；另 14 个 unsupported unit 保留其状态，不作为零分或恢复计分。既有 BQ 的 76 个 fold 均 full-rank；本分析不因 leverage 或风险改变该域。
本分析条件于既有 scored/common-domain 与 eligible-source 选择；其既有支持规则和预处理曾要求 P/H/C/F 完整支持。因此，E_out 的定义虽不使用 H/F、预测或 loss，不能将分析对象描述为原始队列中的 outcome-blind 样本选择。

固定模型沿用既有结果：B0=`onehot(s_C)`；B1=`B0+ψ_C`；BH=`B1+ψ_H`；BQ=`B1+ψ_C²`。全部既有 model losses 原样保留。每个 target 是整只 physical animal 的 animal×AN×neuron unit；source 对该动物所有 AN 排除，target 以 exact 权重等 record、等 anchor，stratum 内 unit 等权。

## 估计对象与候选预测

| 对比 | 定义 | 角色与符号 |
|---|---|---|
| `H_noP` | `L_BH−L_B1` | **primary**：固定 B1 上加入 `ψ_H` 的嵌套对比；负值表示 BH loss 较低 |
| `H_vs_Q` | `L_BH−L_BQ` | **secondary**：BH 与 BQ 的非嵌套 replacement；负值只表示 BH loss 较低，不能称为 H 的增量收益 |
| `BH_minus_B0` | `L_BH−L_B0` | baseline 参照；与 B0/B1/BH/BQ 四模型分层 mean losses 一并保留 |

两个候选均只预期有限 stratum 内的负向秩趋势，不是自动验收规则：

1. **H1（直接 add-H lane）**：B1 held-out leverage 越高，`H_noP` 越负；同 sign 的 `ψ_C` 越多落在 source 区间外，`H_noP` 也越负。
2. **H2（非嵌套参照 lane）**：BQ held-out leverage 越高或 `ψ_C` 越多落在 source 区间外，`H_vs_Q` 越负。此结果不证明 H 的增量效应。

合理 rival 包括少数 source/target animals 下的参数估计不稳、观测或 label 误差、未测 source-to-target 差异、未知 input/clock/filter/fill/QC，以及 BH 优势跨风险动物稳定。高 leverage 是设计几何诊断，不是 prediction variance、置信区间或机制证据。

## 风险与关联算法

每个 unit 的 leverage 风险严格匹配对比：`H_noP` 用 B1，`H_vs_Q` 用 BQ。对 target episodes `i`，`h_m(u)=Σ_i w_i h_i^(m)`；`w_i=target_weight_exact=1/(R_u J_r)`。每个存储 binary64 leverage `h` 先用 `Fraction.from_float(h)` 精确表示，再乘 exact `w_i` 并精确求和；保存 fraction 字符串并只在展示时转一次 binary64。所有 expected target episode 的 leverage 必须 finite；否则该 unit 的对应风险为 `null` 并列 reason，不部分求和、不重归一化。此算术只精确保留存储值与声明权重，不增加测量精度。

共享的 current-support 风险 `E_out(u)` 仅由 source/target `C` sign 与 `ψ_C` 决定：用每 fold 的 eligible `source_episode_weights` 经 episode `block_refs.C` 连接至 C `block_rows`，在每个 source sign 类别取 `ψ_C` 的 `[min,max]`；target `ψ_C` 严格小于 min 或大于 max 才算越界，端点 inclusive。按 exact `target_weight_exact` 求越界质量并精确保存 fraction；zero-width 区间直接比较，不加 EPS。缺少所需 source sign 区间或 C 值时风险为 `null`+reason，不以零替代，也不部分求和。

对每个 8 个 AN×neuron stratum，只计算两条 matched lanes 上的四个预定义 Spearman 描述：`H_noP`–B1 leverage、`H_noP`–`E_out`、`H_vs_Q`–BQ leverage、`H_vs_Q`–`E_out`。不计算其它 risk/contrast 组合。风险使用上述精确 fraction，结局使用输入中已存的 binary64 contrast 原值；秩比较不 EPS、不 round。精确 ties 使用平均秩；Spearman 为平均秩的 Pearson correlation，输出 binary64 `rho`。逐项报告 `n_pairs`。本协议将 `n_pairs<3` 预先规定为不报告系数的最低 pair 数（不是数学上不可计算）；risk constant 或 contrast constant 也令 `rho=null`，并分别列出适用 reason。可计算时 `rho<0` 与指定负向秩趋势相符、`rho>0` 方向相反、`rho=0` 表示该有限样本没有 rank covariance。任何方向都不自动接受或拒绝假说。

风险缺失只减少相应关联的 `n_pairs`，绝不改变 62-unit score/mean/leave-one-out domain。报告全部 8 个 strata；无 pooled score、p-value、CI、bootstrap、threshold、自动 pattern flag、global winner 或统一科学验收。

## 固定拟合敏感性与空值

对 `H_noP`、`H_vs_Q` 分别在每个 stratum 用全部 scored units 的 stored contrast 计算 unit-equal full mean、median、negative/zero/positive counts。每个 scored held-out animal 均给出固定拟合 leave-one-contribution-out mean：`μ_(−u)=Σ_(v≠u)d_v/(n−1)`；用固定存储 contrast 与 `math.fsum`，不重拟合、不永久删除动物、不做新 CV。每 stratum 一个 unit 对应一只 held-out animal；输出完整按 unit/animal key 的 profile、LOO mean min/max 与其 negative/zero/positive counts。`n<2` 时 LOO summary 为 `null`+reason。

14 个 unsupported unit 保持 unsupported；其本轮 losses、风险、contrast、LOO contribution 均为 `null` 且保留 upstream reason，不当作 0。空 stratum 的结构 counts 仍为整数，均值/median/ranges/sign counts/关联/LOO 均为 `null`。rho 的 null 与可计算的 rho=0 有别；null 风险不缩小模型 score domain。

## 独立证据路径与解释边界

独立 reference 仅从冻结 BQ JSON 读取：episode target weights、B1/BQ 已存 leverage、source episode IDs、C-block sign/`ψ_C`、unit contrast 与 status。不得 refit、重算 leverage、访问原始 `.npy`、YFP/CFP、pixels 或 calcium labels。为与 production 的平铺 stored-weight 实现独立，reference 按 record 重建 anchor mean，再等 record 平均；另验证存储 exact target weights 与该嵌套权重相符。先用受控手算/合成 fixture 核对 source joins、同-sign 区间、两条 matched lanes 的四个预定义关联、tie ranks、null reasons 与 leave-one profile；producer 完成后才运行真实 risk summary，并将新观察逐项对照候选预测及 rivals。错误或不可计算必须显式报告，不用重试、插补、阈值筛选或静默改域。

手算控制包括：

- 两 records 的 anchors 数 `J=1,3`，target weights `1/2` 与每 anchor `1/6`，lev 为 2 与 8，则嵌套风险 `5`，不是 episode naive mean `6.5`。
- 同 sign source interval `[1,3]`；`J=1` 的 target `C=3` 在端点内，`J=3` 的 target C 为 `[0,2,4]`，越界 mass 为 `1/3`，不是 episode 比例 `2/4`；另核 zero-width `[2,2]` 的 exact endpoint inclusion。
- risk `[1,1,0]`、contrast `[-3,-2,1]` 用 average ranks 得 `rho=−√3/2`；恒量与 `n<3` 必须分别给 null reason。
- contrast `[-3,-2,1]` 的 fixed leave-one means 按删除顺序为 `[-0.5,-1,-2.5]`；`n=1` 无 leave-one mean。

全部结论只描述指定 processed-observation predictor 的 finite held-out error 差与风险关联，不识别 Bayes conditional information、memory、Markov closure、控制律、causal effect 或 online/physical-stimulus forecast。未知 temporal support、filter/fill/QC、edge handling、float32 quantization 与缺少实测 clock/input 的限制不变。