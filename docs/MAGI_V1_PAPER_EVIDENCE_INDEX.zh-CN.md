# MAGI v1 主文证据索引

_线虫离线模型；制品已封存，A+ 版本冻结为 **HOLD**。实现提交 `482a8197d54967aec7d95e74ec709cdaed6a2ded`。以下是 Figure 1–6 和主表 1–5 的数据编排，不是已绘制图件或投稿批准。_

先完成 v1 线虫主文；v2 才检验无标签跨动物可识别性与跨物种迁移；v3 才进入硬件同步、sham 对照与确认性干预。`C23 HOLD` 不变。离线黑窗恢复和受控模拟不是实时干预验证。

**索引口径。** 链接指向字节不变的 JSON 归档，字段为作图或制表的读取入口。归档 [SHA256SUMS](magi_v1_evidence/SHA256SUMS) 的 SHA-256 为 `9ed6b5babfdadc6697090192c3c76c6643aece0bd5015cefd9477727c272aaef`。模型版本及执行锁见末节。无原始区间的结果只描述点值；90% 预测覆盖率不是 95% 效应置信区间。Dev-41 的五条 Toy 记录也在 Toyoshima LOAO 内，不能把两套验证当作独立复现。

## Predictive closure — 低维状态是否支持自主预测

| 图表 | JSON 及字段 | 样本单位与区间 |
|---|---|---|
| **Figure 1** · 因果信息集、闭合与滚动链路 | [D0 受控世界](magi_v1_evidence/d0_results.json)：`spontaneous.cfg`、`spontaneous.autonomous_closure`；示意图区分 oracle、持久和 OU 自主滚动 | 合成世界与其 `n_origins`，不是动物；无抽样 CI |
| **Figure 2** · 短程预测与 180 s 自由运行 | [D5.3](magi_v1_evidence/d5_3_results.json)：`spont.summary.<group>.w46`、`free_run_180s`，`Legacy_D5B` / `Integrated_MAGI_D` | Dev-41 Standard Fold 2，记录等权；原产物为描述统计 |
| **主表 1** · 前缀支持、路由和稳定性消融 | [D8.3](magi_v1_evidence/d8_3_support_aware_results.json) `grid_cells`、`strata_summary`；[A1 合成](magi_v1_evidence/a1_synthetic.json) `nonnormal`、`near_unit`；[A1 Dev](magi_v1_evidence/a1_dev.json) `summary`、`rows` | 合成确定矩阵和固定种子；Dev 每窗同样的 41 条记录。D8.3 的 615 个记录×窗口不是 615 个独立样本；无 CI |

A1 对 `s=x−o` 约束下的 raw/fast 加权 VAR(2) 伴随矩阵，在慢锚固定时检查谱半径与 `G₁₂`。上限 `0.985` / `4.0`；超限只缩放滞后系数 `g A₁, g² A₂`，重新核验实际矩阵。合成例的半径 `0.800` 并未阻止 `G₁₂=144.82`，联合门后为 `3.58`；慢锚路径差为 `0`。这不是对含输入、随机游走或非线性读出的整个孪生给出稳定性定理。Dev 的 `10H+8H` 与 `30H+14H` 均 `41/41` 回退，ES 分别为 `30.563`、`17.334`，低于未门控 Integrated 的 `43.004`、`23.341`；不表述为尾部误差消失。

均值路由还要求因果前缀 `N_eff / max(d_eff, 1) ≥ 0.55`、至少两个 W46 cal 起点、对同起点 StochPersist 的宏 MSE 技能非负。局部未收缩 VAR(2) 按 21 自由度；群体成员按目标侧 ridge 杠杆计算有效自由度，层级模型以 cal 后验权重混合。失败回退到 StochPersist，不强开共享均值。固定临界值承接 D8.3；Toy 的 LOAO 排除了目标动物的全部供体记录，但不是对开发过程全盲的新队列。

## Functional realization — 正交慢锚与慢快骨干贡献能否分开

| 图表 | JSON 及字段 | 样本单位与区间 |
|---|---|---|
| **Figure 3** · 正交残差、慢锚与方差预算 | [D2](magi_v1_evidence/d2_results.json) `summary.*.arms`、`paired`、`variance_budget`；[D5.3](magi_v1_evidence/d5_3_results.json) `spont.summary.ALL_41.budget_w46` 和 `Ablate_no_*` | Dev-41 记录；原配对差/胜次与组件描述，无抽样 CI |
| **主表 2** · 同锚 VAR(2) 匹配对照 | [A2 VAR](magi_v1_evidence/a2_var_anchor.json) `summary.ALL_41`、`paired_whole_record_ci95`、`records`；`StochVAR3`、`StochVAR3_AdaptiveAnchor`、`Legacy_D5B`、`Integrated_D5_3` | 同 41 记录、Standard Fold 2、相同 W46 起点；2,000 次成对整记录 percentile bootstrap，不是独立动物区间 |

VAR 双臂共享 PCA/VAR/bridge、readout 与随机流；锚臂减去因果滞后锚后重拟残差 AR(1)，预测只加一次锚的均值。ES `1.2474 → 0.8885`，配对差 `−0.3588`，95% CI `[−0.4959, −0.2331]`；相对 `Legacy_D5B` 仍较差（ES 差 `+0.0576 [0.0216, 0.1145]`）。宏 MSE 的锚臂配对区间跨零，不能把剩余差距全归因于一个机制。D5.3 历史两臂 ES 与本次匹配的汇总逐值相同。

## Probabilistic digital twin — 中断期间及恢复后的估计与校准

| 图表 | JSON 及字段 | 样本单位与区间 |
|---|---|---|
| **Figure 4** · 黑窗、首次观测、恢复三块、稳态 | [A2 DFM](magi_v1_evidence/a2_dfm_blackout.json) `records[].schedule`、`records[].per_block`、`paired_whole_record_ci95`；[D8.6](magi_v1_evidence/d8_6_consistency_results.json) `part_c_dev41.summary`；群体个性化使用 [D9.3](magi_v1_evidence/d9_3_blackout_recovery_results.json) `summary_21animals`、`bootstrap_21animals_ci95` 单独标示 | Dev-41 Standard Fold 2，41 条均为 12H，59.94–60.96 s，记录级配对 B=2,000。D8.6 为点值；D9.3 另用 Toy 24/21，动物内平均后动物级 B=2,000 |
| **主表 3** · 历史外部单次锁定确认 | [D8 旧外部锁](magi_v1_evidence/d8_locked_external_results.json) `external_standard`、`external_compact`；[Virgin-93 原锁](magi_v1_evidence/d9_virgin93_locked_results.json) `track1_standard_w46_and_track2_blackout`、`track1_compact_w46`、`track3_10h_hierarchical_loro`、`gates` | D8 Standard 76 / Compact 136 为记录；Virgin Standard 65 / Compact 93 为记录，Track 3 为 68 条标签记录、按 `source_group` 容器排除。Track 3 的配对 percentile CI 按容器（字段名 `n_animals` 不是核验动物），其他只引用原制品口径 |

`DFM_KF_AdaptiveAnchor − MAGIDDigitalTwin` 恢复三块 RMSE 差 `+0.0212`，记录配对 95% CI `[−0.0077, +0.0544]`。MAGI 优于原 StandardPCA3KF 的结果在匹配锚后不足以区分 MAGI 与 DFM；跨零不等于等效。DFM 区间条件于相同 D5.3 锚的因果均值，未把锚过程噪声注入 DFM KF。

**外部防火墙。** Virgin-93 的历史 `6/7`、失败的均值迁移门、结果字节和执行锁一律保留。A+ 没有读取其原始信号、重跑、或据其改阈值。`0/177` 是相对原 Batch 3 开发/外部清单；[Phase I C17](../experiments/toyoshima_rollout_h6_round/C17_LINEAR_SLOW_FAST_RESULTS.zh-CN.md) 的 `c17_linear_slow_fast_kaplan2020.json:membership.record_ids` 与该原存档 `census.support_audit` 的 Kaplan `sample_id` 有 `19/19` 精确重叠。不得写成全项目从未暴露，也不得把 C17 Kaplan 与 Virgin Kaplan 当作独立确认。Virgin 和 A+ 是不同模型版本。

## Population geometry — 坐标等变、可识别性与两类可迁移性

| 图表 | JSON 及字段 | 样本单位与区间 |
|---|---|---|
| **Figure 5** · 坐标运输恒等式与身份/标签对照 | [D7.1/7.2](magi_v1_evidence/d7_1_2_toyoshima_transfer_results.json) `od_equivariance_max_diff`、`d72_loao_alignment`；[D7.3](magi_v1_evidence/d7_3_alignment_ablation_results.json) `label_robustness`、`phase_ablation_summary`、`bootstrap_21animals_ci95` | Toyoshima 24 记录 / 21 独立动物，严格 LOAO；等变误差是数值检验，D7.3 配对效应用动物级 B=2,000。去盐相 `10H` 的 CI 跨零须标注 |
| **Figure 6** · 9D 覆盖与椭球半径，不随均值门绑死 | [D9.2](magi_v1_evidence/d9_2_population_cov_results.json) `summary_21animals.*.arms`；[A1/A2 Toy](magi_v1_evidence/a1_a2_toyoshima.json) `summary_21animals.*.cov_arms_on_same_mean`、`mean_off_cov_on_records` | 同 24/21。覆盖/半径为动物等权点值，路由计数为记录×前缀，不能当独立动物计数 |
| **主表 4** · 5H–full 均值迁移与稳定性/路由消融 | [D9.1](magi_v1_evidence/d9_1_few_shot_results.json) `summary_21animals`、`bootstrap_21animals_ci95`；[A1/A2 Toy](magi_v1_evidence/a1_a2_toyoshima.json) 同字段、`rows.*[].mean_gates`、`stability` | 同 24/21；同起点、同种子；动物内平均、21 动物成对 B=2,000，逐档 95% CI |
| **主表 5** · 群体、未对齐、通用收缩和跨时间消融 | [D9.2](magi_v1_evidence/d9_2_population_cov_results.json) `PopCov_Unaligned_Control` 原 `Chi2` 臂及 `bootstrap_21animals_ci95.*.unaligned_minus_aligned_nll_9d`；[A1/A2 Toy](magi_v1_evidence/a1_a2_toyoshima.json) `local_shrinkage_a2.{summary_21animals,bootstrap_21animals_ci95}` | 同 24/21；固定同一均值、随机种子、γ、因果标量校准规则。对角/各向同性是固定 γ 的 Ledoit–Wolf 风格目标，不是估计最优 LW 系数。95% CI 为逐档动物级配对 NLL 差 |

- **Coordinate equivariance ≠ Cross-animal alignment identifiability。** D7 的旋转测试查的是同一对象改坐标是否等价；标签锚定、打乱与恒等控制查的是不同动物的对应信息。D9.2 原 `R=I₃` 对照不重跑；它与对齐原生 `Chi2` 臂成对，不是另一个层级共形臂。未见对齐对 NLL 的净收益，不证明等效，也不能据此认定时间块是唯一机制。
- **Transferability of mean dynamics ≠ Transferability of uncertainty structure。** A1 至少需要两个 W46 cal 起点和可用的源群体先验，在相同预测均值下比较本地与群体的 cal NLL，并对两者应用同一因果标量校准规则。只有群体 NLL 更低才启用 D9.2 收缩与层级共形；即使均值退回 StochPersist 也可独立启用，不改变均值或滤波过程噪声。`5H/10H/20H/30H/full` 实测均值 off、协方差 on 的记录数为 `13/12/14/13/5`。D9.2 `full` 覆盖 `0.8992`，但 `10H` 和 `30H` 未过原覆盖门；cal 起点相关且同一 cal 兼作适配，不主张分布无关覆盖保证。
- **对跨时间项的单独证据。** 把 Pop 先验的非对角时间块归零时保持当地协方差、群体同时间块及完整 Pop 的标量尺度；其 NLL 相对完整 Pop 在四个短前缀的配对 95% CI 下界均为正，`full` 跨零。对角与各向同性对照同样只在四个短档与 Pop 明确分离。这个敏感性结果不依赖于把 `R=I₃` 的阴性差异当作等效性证明。

## A+ 收口裁决与版本账本

| 冻结条件 | 结果与处理 |
|---|---|
| 工程实现及信息集 | 16 项新单测、7 项既有孪生回归通过。所有五个 A+ 评估制品通过严格 JSON 归档；不覆盖旧结果。A2 三个匹配缺口已补。 |
| A1 快态安全与失配回退 | 合成谱/瞬态与慢锚检查通过，Dev-41 短前缀安全回退通过。Toy 两个仅稳定性消融臂在报告精度上与未加门对应臂一致；不能把只做稳定性保护的结果写成完整双门策略也无损。 |
| A1 原 D9.1 少样本零损失 | 预先要求 `5H`、`10H` 宏 MSE 点值不高于原 `Hierarchical`、且 `LocalOnly−Gated` 的 95% 动物 CI 下界均大于 0。后半成立（下界 `0.1601/0.1928`），前半失败：`1.3935→1.4322`、`1.5119→1.5616`。保留原 D9.1 主文结果，A1 完整路由作为消融；不以同一 test 改门。 |
| `v1.0-magi-celegans` | **不创建。** 如果继续“全 A+ 冻结”，需事先锁定新的门控方案与验收定义，在独立评估上通过；不能用 Virgin-93 或本轮 Toy 测试结果回调阈值。 |

执行锁字段 `lock.lock_sha256` 指预运行源码/协议摘要；旧的 `protocol_sha256` 仅指协议。没有执行锁的旧结果用归档 SHA-256 和历史版本绑定，不能把事后摘要伪称原锁。历史报告提交用于定位版本；两次外部运行的源码 digest 已逐条与下列提交核对。

| 制品（上文对应图表） | 模型版本 | 原执行锁或协议锁 |
|---|---|---|
| D0；D2；D5.3 | `f44ef7c`；`f44ef7c`；`8a99af4`（自发 `spont.v2`） | `protocol_sha256`：`6a4d349a2f4e757f8f412ec71eeffa8b651d3a2d8ad27f0e3e67680f190ca68b`；`f7ae26bfe6b934257ab6cf0a47e9909dd25291630695a7eab100c8e4a3670f68`；`63163dae333e60ab20ace32d78fc2b40f7dfcabe5fa5b68c0661f6f6da0413ec` |
| D8.3；D8.6；D7.1/7.2；D7.3 | `911d0c5`；`754279c`；`2fd1ee6`；`754279c` | 原 JSON 无执行锁；见 `SHA256SUMS` |
| D9.1、D9.2、D9.3 | `c84ea23`，各自 JSON schema `.v1` | 原 JSON 无执行锁；见 `SHA256SUMS` |
| D8 外部；Virgin-93 | `449a546`（4 个源码哈希匹配）；`b54b77c`（24 个 decoder 源码哈希匹配） | `c8ac1ec507705941d0561eb9e99ea9ce8e6c3056c0680ac9c2713655802a43b9`；`aa899107288ce9c55b676b0afdcea13fd72b4bed27014af8c13621a3985b97e6` |
| A1 合成；A1 Dev | `482a819`，`a_plus_synthetic.v1` / `a_plus_dev.v1` | `896ad95e0823869077a4ebad156e4db78ef53600b566b5ee5fa330c773b37eb7`；`ceb09d6d535e011e8c84f29a5b70758abef2285ebbe9fee844851338727a4cc5` |
| A1/A2 Toy；A2 VAR；A2 DFM | `482a819`，`a_plus_toy.v1` / `a2_var_anchor.v1` / `a2_dfm_blackout.v1` | `6f15ebd6a95082033e70e45a63074b4b5bc25abcce8f00b721d856bd028590e0`；`eef1808b8c534e92501c5fc1f8dd1a91b7b70ada5cb54c17360a2e5255aff656`；`4b78cff9cd2d464fdba4372c05fec7f852a54b5fbc20aa1eb2e08ac4b713a623` |

**源版本限定。** A1 Toy 和合成执行后，同一脚本只修正了它们不调用的 `run_dev` 六切点解包并补记分割字段。保存的运行脚本摘要为 `f4a7afcd1c890c314eeb36b2109f25eef5e855d64c73442bf207af7cd0f3bd2e`；AST 核对确认其余定义未变，所以保留原执行锁而非重写它。D9.1/D9.2 的 pooled VAR 继续沿用留出记录的帧步长拟合供体；Toy 采样率不齐，不能称已统一供体物理时钟。

复核归档可从仓库根运行 `(cd docs/magi_v1_evidence && shasum -a 256 -c SHA256SUMS)`。新实验入口为 [`run_magi_v1_a_plus.py`](../experiments/decoder_realization_round/run_magi_v1_a_plus.py)，单次 `scope` 为 `synthetic`、`dev`、`toyoshima`、`var-anchor` 或 `dfm-blackout`，必须提供新的 `--output`。该入口不运行任何历史外部确认。
