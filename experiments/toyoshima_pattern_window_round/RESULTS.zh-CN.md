# Toyoshima pattern-window：冻结分析结果

## 状态、主问题与解释边界

sample6 主记录、随后独立 refit 的 sample4 均依 Gate1 批准各执行一次，runner Python 退出码均为 0、`results.json` 均为 `complete`。Oracle Gate2 数值重放技术核验通过（29,798 项比较、20,250 个数值数组比较、0 失败，最大绝对误差 `1.1198153515579179e-11`）；这不是统一科学接受或总体推断。

研究问题仅为：在本次固定有限 Gaussian ridge 家族中，15D PCA-mode 历史是否能在完整瞬时神经向量与强名义时钟之上改善未来 6D 窗口摘要预测。四个对比预先固定为 sample6/sample4 × H10/H30，不选择“胜出”记录或时域。以下差值一律为 history − baseline，较低为好；`NLL改进`、`ES改进` 计差值 < 0 的配对周期数，分母均为 7 个已匹配周期。首要汇总为配对周期 NLL 差的等周期均值；同时报告中位数。没有 p 值、独立周期检验或总体区间。
记录几何为 sample6 `83 channels × 6000 frames`、精确 `5.708529939465131 Hz`；sample4 `58 × 6000`、精确 `5.7136388215399005 Hz`。两记录均保留全部原生通道并独立拟合。H10=`58` 帧、H30=`171` 帧；其实际秒数按各记录精确采样率计算，见表。

| 记录 | H（帧；实际秒） | Δ联合NLL 等周期均值 | Δ联合NLL 中位数 | NLL改进 | ΔES 等周期均值 | ΔES 中位数 | ES改进 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample6 | H10: 58; 10.160234 | +4.272660 | +1.156318 | 1/7 | +0.059244 | +0.044102 | 2/7 |
| sample6 | H30: 171; 29.955173 | +8.472647 | +4.534984 | 1/7 | +0.171590 | +0.234550 | 2/7 |
| sample4 | H10: 58; 10.151149 | −0.414827 | −0.155675 | 6/7 | +0.062375 | +0.062910 | 3/7 |
| sample4 | H30: 171; 29.928388 | +0.364511 | +0.179189 | 3/7 | +0.002132 | +0.045281 | 3/7 |

方向并不一致：sample6 两个时域的 history NLL/ES 周期汇总均较差；sample4 H10 的 NLL 汇总较好、ES 较差，H30 NLL 略差、ES 均值接近零。ES 是互补评分而非否决/合并门槛；有限样本 U 统计量可为负且未截为零。报告的是固定模型族与固定记录上的预测比较，不作生物学或总体胜负结论。

## 假设更新与模型解释

保留 sample4/H10 的局部首要 NLL 优势：history−baseline 等周期平均 ΔNLL `−0.414827`，6/7 个周期 NLL 改进；但同一对比 ΔES `+0.062375` 且只有 3/7 周期 ES 改进。ES 是互补评分，不构成否决或统一胜负门槛。其余三个预设对比的等周期平均 ΔNLL 均为正，故没有首要 NLL 汇总优势；各自周期 NLL 改进数仍分别为 sample6/H10 `1/7`、sample6/H30 `1/7`、sample4/H30 `3/7`。不挑选记录/时域，也不将混合结果归并成一个胜负结论。

一个仍待区分、可证伪的未来替代解释是：局部 NLL 差异主要来自预测均值位置，还是来自 calibration 得到的联合误差协方差。仅可把“对两 arm 使用共同协方差、单独比较冻结均值预测”的分析作为另行预注册的后续诊断；**未执行**，不是本次解释或已证实的因果机制。

模型直接从 origin 的当前向量/历史特征回归未来窗口摘要，不是可迭代状态转移模型，也不是 free-run rollout。每个 origin 的 joint NLL 联合的是同一 6D 摘要的六个分量，并非跨时间帧的 temporal joint likelihood。

## 目标量、校准与支持

未来目标是对每个 origin `t` 的 `[t+1,t+H+1)` 窗口，针对**同一组三个 PCA 坐标**分别计算均值与 population SD（`ddof=0`），按三维均值后接三维 SD 组成 6D 摘要；窗口不含当前帧，零 SD 原样保留。这三个窗口内 SD 是**目标的定义**，不是预测误差协方差。预测分布的 6×6 Gaussian covariance 则来自独立 calibration origins 上预测残差的中心化样本协方差（`ddof=1`），再按冻结规则做 90% 全协方差/10% 对角收缩并加固定 `1e−6 I`；无 calibration 偏差校正或均值重拟合。协方差只在目标已标准化的共同 6D 空间中计算。两类“方差”对象不可混淆。

每个 outer fold × horizon 的支持（fit/calibration/test legal origins）与最终各 arm 选择的 λ：

| 记录 | 外层fold | H | fit/cal/test | λ baseline/history |
|---|---|---:|---:|---:|
| sample6 | 1 | 10 | 2682/627/627 | 1/1 |
| sample6 | 1 | 30 | 2569/514/514 | 0.0001/0.0001 |
| sample6 | 2 | 10 | 3367/627/1654 | 0.01/0.01 |
| sample6 | 2 | 30 | 3254/514/1541 | 0.0001/0.0001 |
| sample4 | 1 | 10 | 2684/628/628 | 0.0001/0.0001 |
| sample4 | 1 | 30 | 2571/515/515 | 0.0001/0.0001 |
| sample4 | 2 | 10 | 3370/628/1656 | 1/0.001 |
| sample4 | 2 | 30 | 3257/515/1543 | 0.0001/0.0001 |

两 arm 对每个 fold/horizon 共用 origin；无行删除。全部已计划周期均有状态 `ok`，无 fold/模型失败；全部 16 个最终校准协方差均满足有限值、冻结对称容差与 Cholesky 检查。完整候选 λ 的选择损失/状态、系数、变换、PCA 基、残差均值/协方差、Cholesky 因子与逐 origin 目标/预测/分数保存在各自 `results.json` 与 NPZ 中。NLL 的内层选择使用每个 validation origin 的 mean NLL；此选择口径不将重叠窗口视为独立样本。

### 同一预测的 within-cycle 敏感性子集

这只是对已冻结预测重新汇总：仅保留目标结束边界 `<=` 起始周期下一个边缘；未重新拟合、未重新选择。每格仍有 7 个 matched cycle means：

| 记录 | H | ΔNLL 均值 / 中位数；改进 | ΔES 均值 / 中位数；改进 |
|---|---:|---|---|
| sample6 | 10 | +2.410728 / +1.156318；1/7 | +0.087790 / +0.054954；2/7 |
| sample6 | 30 | +2.139517 / +2.884713；1/7 | +0.135397 / +0.133161；3/7 |
| sample4 | 10 | −0.465872 / −0.389452；6/7 | +0.046903 / −0.004452；4/7 |
| sample4 | 30 | +0.169099 / −0.395307；4/7 | −0.044814 / +0.030384；2/7 |

H171 的 pure 子集在每个测试 fold 都是 Q3=0、Q4 仅 2–5 origins（见下表）；它不是无偏的“更干净”复制。不同晚期相位的表示、最后周期截断及边界目标差异是混杂，不能据此作因果边界证明。

## 相位与窗口边界支持

Q1–Q4 是按 origin 的名义相位均分的中性相位箱，不是行为、快上升或恢复标签。下表每项依序为 Q1–Q4 origin 数，格式“全部 / within-cycle 子集”；计数是每个 fold/horizon 的共同 origins。

| 记录 | H | outer1：全部 / pure | outer2：全部 / pure |
|---|---:|---|---|
| sample6 | 10 | `[172,171,171,113]` / `[172,171,171,55]` | `[430,427,428,369]` / `[430,427,428,137]` |
| sample6 | 30 | `[172,170,86,86]` / `[172,169,0,2]` | `[430,426,342,343]` / `[430,422,0,5]` |
| sample4 | 10 | `[172,170,172,114]` / `[172,170,172,56]` | `[428,429,428,371]` / `[428,429,428,139]` |
| sample4 | 30 | `[172,170,86,87]` / `[172,170,0,2]` | `[428,429,342,344]` / `[428,426,0,5]` |

所有七个计划周期状态与匹配分母都保留在 `contrast_summaries.*.all_origins.cycle_statuses`。其中逐周期 `origin_count`、`n_forecasts`、`n_boundary_targets`、两 arm 指标、差值及相位 cell 的均值/支持均记录在 JSON 中。窗口可在同一 designated test block 内跨入下一周期；最后周期截断会改变组成。帧重叠、周期串行相关，不能把周期当独立样本。

## 辅助预测分布诊断

下列为各 fold/horizon 的 held-out test origins 上每 origin 平均值（便于补充校准信息，非等周期汇总，也不跨 fold pooling）。`CRPS` 向量次序为 `[PC1_mean,PC2_mean,PC3_mean,PC1_SD,PC2_SD,PC3_SD]`，`P(SD<0)` 为三个原始 SD 目标维度各自解析 Gaussian 负值支持概率，覆盖率依序为 χ²₆ 椭球 50/80/90%。Gaussian 对 SD 维度未截断，允许少量负原始 SD 支持；以下诊断不改动模型或评分。

| 记录/fold/H/arm | 六维 normalized marginal CRPS | P(SD<0)，三个维度 | 覆盖率 50/80/90% |
|---|---|---|---|
| 6/1/10/base | `[.090,.267,.210,.394,.390,.697]` | `[3.82e−5,.0374,1.23e−6]` | `[.093,.289,.427]` |
| 6/1/10/history | `[.083,.300,.206,.447,.397,.712]` | `[2.18e−5,.0345,1.33e−6]` | `[.054,.177,.321]` |
| 6/1/30/base | `[.183,.750,.261,.782,.424,.676]` | `[.00181,.0137,.000178]` | `[.031,.105,.167]` |
| 6/1/30/history | `[.163,1.006,.254,.998,.489,.832]` | `[.000152,.0218,.000130]` | `[0,0,.006]` |
| 6/2/10/base | `[.234,.200,.293,1.082,.966,1.048]` | `[.000757,.0232,.0153]` | `[.126,.257,.369]` |
| 6/2/10/history | `[.337,.198,.279,1.056,.956,1.142]` | `[.00204,.0331,.0217]` | `[.117,.229,.303]` |
| 6/2/30/base | `[.498,.330,.531,1.766,1.753,1.536]` | `[7.11e−5,.000578,.00105]` | `[0,.012,.025]` |
| 6/2/30/history | `[.710,.332,.502,1.649,1.660,1.685]` | `[3.99e−5,.00368,.00335]` | `[0,0,0]` |
| 4/1/10/base | `[.165,.174,.346,.500,.626,.731]` | `[.0398,2.02e−5,.00668]` | `[.188,.422,.573]` |
| 4/1/10/history | `[.181,.175,.320,.524,.574,.624]` | `[.0455,3.41e−5,.00976]` | `[.242,.473,.596]` |
| 4/1/30/base | `[.213,.204,.305,.636,.863,1.288]` | `[.0276,8.0e−7,4.02e−5]` | `[.031,.118,.210]` |
| 4/1/30/history | `[.258,.162,.294,.575,.850,1.026]` | `[.0415,2.69e−7,.000155]` | `[.043,.130,.194]` |
| 4/2/10/base | `[.101,.141,.190,.679,.561,.977]` | `[5.29e−5,3.59e−5,3.17e−8]` | `[.066,.281,.437]` |
| 4/2/10/history | `[.108,.198,.201,.739,.606,.987]` | `[.000428,.000426,3.06e−5]` | `[.120,.420,.592]` |
| 4/2/30/base | `[.154,.344,.346,.791,.672,1.444]` | `[.00811,.00300,8.52e−6]` | `[.027,.131,.229]` |
| 4/2/30/history | `[.173,.359,.307,.932,.666,1.459]` | `[.00451,.00184,2.10e−5]` | `[.038,.131,.196]` |

逐周期评分、逐 origin 全部 6D CRPS / NLL / ES / 覆盖率 / 负 SD 支持，以及各 candidate/final 模型参数均以未舍入精度保存在结果 JSON/NPZ。ES 使用冻结的 128 draw U-statistic；跨两个模型臂和 origins 共用固定 PCG64 标准正态 draws，未重新抽样或截断。

## 来源、运行收据与产物身份

原始身份来自两个预检文件；其输入原始字节哈希也记录在相应 `run_receipt.json`。以下短表列出完整 SHA-256：

| 输入字节 | sample6 | sample4 |
|---|---|---|
| 神经 signal | `d47c4b4348ba20794d5edbbb8d41af7844a2da2a9c1b728af408e6386cf72f19` | `b215b7e170de912b83c4008f65713409613d0d97d2e98d4346ff75bc114a9077` |
| labels | `eeb81e01728d7440f1806c8177cdf63047e6dc47d3d38eb0ae1f7b0082f0bafd` | `24b8776e1eb6020bb04020e2fa13b8a0f2fa3389bd63b06082cef7eaaee820ea` |
| stimulus | `7ae700eb63aece6b8d872a3e49b71d582bbc5ada38d226486f1c3d0937a43210` | `8a5d6a0209de54a68eb893081f8f29d306dae19787ec2491f75739fa9e75565e` |
| trials | `1bd9937e77e118b9f9e511ab9780ea79dddb195f985496231bd3b24de95baf58` | `ebb6d83b7d5668daa1afaea066959a1042169c488e9e63828da79a506b84e352` |
| manifest | `5dad5be8ed3c7f9137629a769221b1803d142d7d844220d060b19e864ab2f182` | 同左 |
| preflight / source bundle | `8da2a53be57037ec62f2a66892be8eed979b48c2457efaf0796a02f2bb287941` / `cb9206470f18600a87d4c0517a79f67b1773ad2436248e82222b11ca97ab89bd` | `b2929ac4d55e4a1fa451ebf0ec3fd58d635c1c6936dcb91faee081f38a9e98c3` / `8961aa8c7a157e5c0b42c24d5d91c96cc1201abe9ae6a2342914089fda87c016` |

冻结 protocol SHA `751d0cede9b54f2560377be77a8a91ae8b1cb335b1c425a73e6ff440063be735`；core SHA `4b234a4d331078340c2e31384f34118deaeaf8beff33f42eb82a7d90efa826bd`；runner SHA `852cac618e991995b795ed237e781a20754099202b2b6f5743dc0d1709df12e5`；独立 Gate1 批准文件 SHA `5d65735eadfe3a7b0bdc184666385bd7fac45b39b45228589f26ae90709d45a7`，原候选 release SHA `47123e310d2d8ab18791dd4aef9ed868275bf0b5dfed7a489b889208c71ab206`。两次真实数据输入身份与预检记录相符；runner、protocol、card、tests、preflight、原候选 release 均未因运行而变更。
实际 source-hash 清单（两次相同）还包含 legacy dependencies：`pilot_core.py` `e119304a44716b8847e46c932b5bc129cb516c67485d54c260ac455e568772fd`；`run_pilot.py` `dd6fef4e4708b3433adc73c8fa1c004587e9800cfab459948cb8fea960237ec6`；`independent_replication.py` `12c879a8a3812904e32f30cd97986a6d7c686daa40a1a27c630e914d725cebaf`；pilot protocol `72128877f8bcdec7eb8942cce5869aa2519ddcac3327db42319b6f832e282cda`；replication protocol `dc68ad31d080115ed2f8dba9ac6e33ca237d00559411cb01213e25b262b2fdf9`。以上与完整输入 SHA 均见每条记录的 `run_receipt.json`。


| 记录 | run ID | CLI receipt / run receipt / 主结果 |
|---|---|---|
| sample6 | `record6_pattern_window` | `runs/record6_pattern_window/cli_command_receipt.json`; `run_receipt.json`; `results.json` |
| sample4 | `record4_pattern_window` | `runs/record4_pattern_window/cli_command_receipt.json`; `run_receipt.json`; `results.json` |

两份 CLI receipt 保存实际 `run_pattern_window.py main(argv)` argv、环境、完整 stdout/stderr、真正 Python 退出码及 Gate1 批准文件绑定；每次 `RELEASE_PATH` 的运行时 I/O 绑定为 `EXPERIMENT_DIR / "gate1_approval.json"`，receipt 原样记录 `release_path_override="gate1_approval.json"`，批准文件 SHA `5d65735…d45a7`。这只是 runner release 文件的 I/O 路径选择，没有改科学全局或参数。每次 Python exit `0`、stdout 53,960 bytes、stderr 0。

每个 NPZ 文件各有 243 个 arrays（四个 fold × horizon 文件中每个均如此；依据相应 `run_receipt.json` 的 `artifact_index.*.array_names` 长度），包含逐 origin 与重放参数；文件 SHA / bytes：

| 记录/文件 | SHA-256 | bytes |
|---|---|---:|
| 6 `outer_1_H10.npz` | `4b35cc0300b0f7c834746abedc5e090c0193834cb392f3a816caa239fba7348b` | 11,035,903 |
| 6 `outer_1_H30.npz` | `b56f46127f7bcf68e4bc2a01d24e5fae55770cfdae629facae972b4d55f92e8d` | 9,726,138 |
| 6 `outer_2_H10.npz` | `ef5ff76be06a62232b68d74ec72f0510cd665e539c428edddfaf7b8067597227` | 14,951,850 |
| 6 `outer_2_H30.npz` | `363459d38c43cb5f43d6a6b4ba47f00aa427a4e81fe216866fa3ea165b19d312` | 13,640,326 |
| 4 `outer_1_H10.npz` | `fcaea2014b2f66bdf62730b2d99ce89f200717ff32509e0ca4ba124f56af1239` | 9,047,548 |
| 4 `outer_1_H30.npz` | `a3f251ddd6b48af43fa71b594e3bc6d08b88c7459a87851becd3a6712e1c94a5` | 7,957,109 |
| 4 `outer_2_H10.npz` | `c4b3c9cf3e94da4202d327fce11d48e080bef5e710f1a9e1486ae5ed86b831af` | 12,228,098 |
| 4 `outer_2_H30.npz` | `79369e5b124638b4c719ce0f38cd655d2f94edf3809098c53026ef560144f545` | 11,136,814 |

## 限制

数据已经公开暴露，本分析是预先冻结定义后的再分析，不是盲法动物。sample4 与 sample6 各自独立拟合，不是 transfer；PCA 符号约定不代表物理模式对齐，谱值接近时基底亦可能不唯一。完整瞬时神经向量仍保留为 baseline 输入，history 只增加未来预测的历史特征。没有第三个 phase-only arm，也没有 B/C/free-generation/filter/transfer 分析。存储输入原样使用；sample4 的 stored half-cycle interval indices 20 与 21（zero-based）在两种 clock reconstructions 下相差一帧，而 full-cycle edges 一致；时钟来自冻结的名义时序约定。上游预处理时间支持未知，窗口重叠，周期有序相关且最后周期截断。

因此仅作固定有限模型族、既定两个记录内的配对预测描述；不声称因果控制、闭合、行为机制、物理 Markov 不足、未见动物泛化或两个动物代表总体。不要跨记录/时域汇总，不要把 within-cycle H171 子集当作 unbiased 复制。

## Gate2 数值技术核验与产物恢复

独立参考命令为 `.venv/bin/python experiments/toyoshima_pattern_window_round/review/gate2_reference.py`，Python 退出码 `0`；容差 `rtol=5e-8, atol=2e-10`。核验覆盖两条记录的输入身份、8 个外层 fold×horizon 产物、逐阶段 PCA/scalers/targets、完整当前向量/时钟/历史特征、144 个内层 λ 候选、最终拟合与 calibration covariance、逐 origin NLL/128-draw ES/CRPS/覆盖率/负 SD 支持，以及周期、相位、within-cycle 和等周期汇总。36 个配对周期状态均为 `ok`，相位缺失格明确保留为支持缺口。完整报告：[review/gate2_numerical_review.json](review/gate2_numerical_review.json)。先前 pre-decode hash gate 的 exit-1 报告独立保留：[review/gate2_predecode_blocker.json](review/gate2_predecode_blocker.json)。

此前缺失的四个 NPZ 由 DriveFS `canceled_uploads` 按原路径映射 lines 253–256 复制回各自缺失运行路径；未重跑 CLI/producer，未作确定性重构。用户指定的 `lost_and_found/lost_and_found_data.txt` lines 27–30 只对应运行目录中先前已存在的四个 NPZ，未用作恢复源；搜索源均保留。恢复 provenance：[artifact_recovery_receipt.json](artifact_recovery_receipt.json)、[artifact_recovery_search_addendum.json](artifact_recovery_search_addendum.json)。addendum 保留历史恢复收据原 SHA `1b3c6a8138ebc48571547331493c118590d35044948ea953a97ca17310861467`，并更正其中 record4/outer_2_H30 SHA 的纯抄录错误；冻结 run receipt 的 artifact index 与 Gate2 输入身份核验值为 `79369e5b124638b4c719ce0f38cd655d2f94edf3809098c53026ef560144f545`。没有更改 NPZ、运行收据或四个科学对比。

该 Gate2 结论限于独立数值重放通过；不是统一科学接受门槛，不产生显著性、独立周期或总体推断，也不扩展固定有限 Gaussian ridge 对比的生物学解释。
