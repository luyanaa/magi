# Toyoshima E5 recency error decomposition — results

**状态：** 已完成获准的保存预测向量误差核算；这是同一 E5 队列上的探索性、事后精确核算，不是新的 E5 实验或独立生物学重复。独立审计仍待父任务整合实际结果收据后完成。本报告不表示统计总体接受、因果结论或 E6 已执行。

## 范围与核算

只使用冻结的 E5 便携证据归档中的既有 late-test 预测，不重拟合模型、不生成预测、不改写源 Y 归一化。唯一主要比较是同一有限观测掩码上的 late \(\ell=1\) 对 \(\ell=5\)：common-four-prediction-mask 上的 input-gain 与 phase-template 两臂；另有不收缩主掩码的 offset-only 程序对照，以及单独保留的 gain-own E5-R 桥接掩码。未分析其他 anchors、early/mid 窗口或次要身份组。

在相同有限掩码 \(S\) 上，令 \(e_5=y-p_{\ell5}\)、\(e_1=y-p_{\ell1}\)，ddof=0：

\[
\Delta L=\operatorname{mean}(e_5^2)-\operatorname{mean}(e_1^2)
=C_{\rm mean}+C_{\rm center},
\]
\[
C_{\rm mean}=\operatorname{mean}(e_5)^2-\operatorname{mean}(e_1)^2,\qquad
C_{\rm center}=\operatorname{mean}((e_5-\operatorname{mean}(e_5))^2)-\operatorname{mean}((e_1-\operatorname{mean}(e_1))^2),
\]
\[
M=C_{\rm mean}-C_{\rm center},\qquad
B=C_{\rm center,gain}-C_{\rm center,phase}.
\]

这些量是目标窗 MSE 的精确代数核算：不是噪声方差或统计估计量的 bias–variance 分解；\(C_{\rm mean}\) 不是“纯截距”，\(C_{\rm center}\) 也不是内在输入动力学或平稳噪声的度量。没有用未来测试窗均值作预测、没有按 \(\Delta L\) 作分母、没有截断负贡献或把组中位数相加。每条记录先对通道损失/贡献求平均，再在同一动物×AN 层内平均重复记录，最后才计算比值；因此 animal 23 的记录 23/24 先合并损失后才形成比值。正/负 \(\Delta L\) 的动物都保留在带符号的 \(M\) 与 \(B\) 汇总中。
公式直接作用于预测向量 \(y,p_{\ell5},p_{\ell1}\)，不对源模型 \(c/g\) 参数作机制归因；后者会随 \(K\) 的原点及校准特征中心化选择而变化，不能当作规范不变的生物学或物理量。

E5 的观测仍是 nominal-row-clock 上处理后的 YFP/CFP ratio；不是 10 s forecast、原始成像、因果在线测量、neural F 或物理 gain。E5 的旧冻结科学结果未更改。

## 执行、掩码与支持度

- 便携源归档：43 个成员、20 条记录；预检的 220 个细胞/预测单元和全部状态/晚期 ID 检查通过。来源仅为该便携归档，不依赖已缺失的旧 loose record 文件。
- 先行 smoke：ID 9、1、23、24，4 条记录、12 个主要 record-arm cases、4 个 gain E5-R 桥接对；全部通过。验证了 9/1 的晚期窗口几何、23/24 的“先合并记录损失再求动物比值”，以及 offset 对照的 centered residual 向量相等但非零。
- 全队列：20 条记录、60 个主要 record-arm cases、20 个 gain E5-R 桥接对，状态 `COMPLETED_FULL_COHORT`。记录 ID：1、2、4、5、6、7、9、10、11、12、13、14、15、17、18、19、20、22、23、24。
- 这是 19 个动物×AN 层（AN0 固定分母 11、AN1 固定分母 8），不是 19 只独立动物；队列共 17 只独立动物，15/17 跨 AN。AN0 有 12 条记录/11 只动物；AN1 有 8/8。记录 23/24 是同一只 AN0 动物 23。
- 三种掩码上下文的每条记录均 `scored`（20/20）；每个动物层内的 common gain、phase、gain bridge、offset 及配对 \(B\) 均有定义（AN0 11/11、AN1 8/8），无 `undefined_support`。common-four-prediction-mask 的“4”指四种预测同在掩码上配对，不表示每条记录都含四个通道：实际通道覆盖为 2 个×2 条、3 个×3 条、4 个×15 条。每条记录中 common、gain-own bridge 和 offset 的掩码 SHA 均相同；仍按冻结计划将 bridge 与主比较分开报告。

## 主要结果

下表中的中位数与范围均是动物×AN 层级的分布；MSE 组件与 \(M\) 单位为 normalized-\(Y^2\) MSE。每列各自汇总，不可将列中位数相加。正/负计数包含该 AN 固定分母中的全部动物层。

| AN / common-mask arm | n | \(\Delta L\) 中位数 [范围]；正/负 | \(C_{mean}\) 中位数 [范围] | \(C_{center}\) 中位数 [范围] | \(M\) 中位数 [范围]；正/负/零 |
|---|---:|---|---|---|---|
| AN0 / input-gain | 11 | 0.425140 [−0.126597, 11.8340]；9/2 | 0.289929 [−1.93276, 1.60284] | 0.192858 [−0.207311, 11.1120] | 0.290808 [−10.3900, 0.853157]；7/4/0 |
| AN0 / phase-template | 11 | 0.384843 [−0.242377, 11.9093]；9/2 | 0.188390 [−1.88269, 1.59830] | 0.199217 [−0.204638, 11.1472] | 0.166899 [−10.3850, 0.990223]；7/4/0 |
| AN1 / input-gain | 8 | 1.20255 [−0.00486825, 16.0674]；7/1 | 1.07874 [−0.358065, 14.8743] | 0.182469 [−0.0809518, 1.19317] | 1.07844 [−0.711262, 13.6811]；7/1/0 |
| AN1 / phase-template | 8 | 1.14826 [0.0792967, 15.6626]；8/0 | 1.07677 [−0.285419, 14.4641] | 0.160412 [−0.0853044, 1.19852] | 1.08366 [−0.650135, 13.2655]；7/1/0 |

**“主要来自哪项”的预设个体级对照：** 仅在 \(\Delta L>0\) 的动物层中，按 \(|C_{mean}|\) 与 \(|C_{center}|\) 比较绝对贡献大小；相等另列为 tie。AN0 input-gain 为 6 mean-dominant / 3 center-dominant / 0 tie（9 个改善、固定分母 11）；AN1 input-gain 为 7/0/0（7/8）。phase-template 分别为 AN0 6/3/0（9/11）、AN1 7/1/0（8/8）。gain E5-R bridge 的计数与 input-gain 相同。该计数回答改善动物中哪项的绝对贡献更大；不把贡献换算成 \(\Delta L\) 的“份额”。两项都为正本身不区分主次。

**E5-R 桥接：** gain-own 掩码上的动物级 \(R=\Delta L/L_5\) 中位数为 AN0 0.318666（9/11 为正）及 AN1 0.382601（7/8 为正），与已完成 E5 报告的描述性结果一致。它是同一队列/预测向量的桥接，不是重复实验；bridge 掩码在这些记录恰与主掩码相同，桥接仍按计划独立留存。

**第二个预设对照 \(B\)：** 在同一 common-four-prediction-mask 上先分别聚合动物内损失/组件，再逐动物计算 \(C_{center,gain}-C_{center,phase}\)。AN0：n=11，中位数 −0.00578523，范围 [−0.0351513, 0.00449249]，2 正/9 负/0 零；AN1：n=8，中位数 0.00173585，范围 [−0.0115187, 0.0449952]，4 正/4 负/0 零。此 \(B\) 是中心化误差改善的带符号差异，不是 gain 与 phase 绝对 MSE 的优劣检验，也不是组中位数之差；AN 间没有统一方向。

## 数值恒等式与 offset 对照

冻结容差为 raw loss/组件层面绝对 \(10^{-9}\)+相对 \(10^{-12}\)，比值/其他无量纲恒等式只按其实际左右项定标。全队列最大残差如下：

- record 级 \(\Delta L-(C_{mean}+C_{center})\)：common 主臂 \(3.553\times10^{-15}\)（最大容差 \(1.020\times10^{-9}\)）；gain bridge \(1.776\times10^{-15}\)（\(1.020\times10^{-9}\)）；offset \(1.610\times10^{-15}\)（\(1.020\times10^{-9}\)）。
- 动物层 raw 恒等式最大绝对残差 \(3.553\times10^{-15}\)；\(R\) 恒等式 \(3.331\times10^{-16}\)；\(M\) 恒等式为 0；\(B\) 恒等式为 0。
- offset-only 的 centered residual **向量差**最大绝对值 \(2.220\times10^{-15}\)，小于最大容差 \(1.009\times10^{-9}\)；20/20 向量均非零且相互一致（不是要求向量为零）。\(|C_{center,offset}|\) 最大值 \(2.498\times10^{-16}\)，小于最大容差 \(1.020\times10^{-9}\)。

因此 offset 结果仅验证预测层面常数平移的程序性质。在主臂中，只有 \(|C_{center}|\) 超过冻结的 raw loss/component 数值容差时，才排除“在该有限掩码上两条预测向量严格只差一个常数”的账本解释；容差内非零可来自舍入误差，不构成排除证据。对 input class，\(\Delta p_{centered}=(g_1-g_5)(K-\operatorname{mean}_S K)\) 可来自模型模板振幅变化，不能解释为物理 gain 或内在动力学改变。

## 观察后的假设边界与 E6 决策

描述性结果属于本次已暴露 E5 队列的有限窗口观察性账本。仅在严格 \(\Delta L>0\) 动物中，gain common mask 与 gain-own bridge 的 mean/center/tie 计数分别为 AN0 6/9、3/9、0 和 AN1 7/7、0/7、0；phase common mask 为 AN0 6/9、3/9、0 和 AN1 7/8、1/8、0（固定分母仍为 AN0=11、AN1=8）。这些是动物级 \(|C_{mean}|\) 与 \(|C_{center}|\) 的绝对幅度排序，不是 pooled loss benefit 的比例；不能据此说总体 loss gain 主要由 mean 解释。signed \(M\) 在各上下文仍有正负：AN0 为 7 正/4 负，AN1 为 7 正/1 负。配对 \(B=C_{center,gain}-C_{center,phase}\) 以 normalized \(Y^2\) MSE 计，AN0 为 2 正/9 负、中位数 \(-0.005785\)、范围 \([-0.035151,0.004492]\)；AN1 为 4 正/4 负、中位数 \(0.001736\)、范围 \([-0.011519,0.044995]\)。这些只是逐动物描述，不是统计 bias/variance、噪声方差或机制证据。

E6 **未执行且没有被本诊断替代**。当前已检查的项目材料未提供可执行的 E6 记录/采集包；外部 data-ladder 根目录未扫描，因此不作全局“没有新记录”的断言。冻结的 E6 N、pilot、timing-QC 字段仍未填写，`collection_ready=false`。本地离线核算不代表动物采集、部署、外部传输、人工科学审阅、适用的机构动物监督或发表审查已获批。要作因果/在线测量判断仍需真实新采集、可审计的命令事件与图像时间戳资料；本结果不能填补这些条件。没有作论文级或因果声明，也没有总体 p 值、置信区间或统一接受判据。
本次 E5 诊断只提供观察性误差账本，不检验下一步前瞻性、有界迁移假设 \(H\)，也不把 E5 的 \(R\) 提升为成功或机制证据。这里的 \(B\) 是两臂 recency 改善的配对 centered-error 差异，不是 gain 与 phase 的绝对预测性能差异或 group-median subtraction。

根据父任务重新读取的既有冻结 E6 方案（本工作未更改旧协议）：三种 suffix 条件在前 120 s 对每个浓度均匹配 60 s，共享 420 s periodic preamble、calibration \([240,360)\) 与 guard \([360,420)\)；仅后续周期时序不同：periodic 为 30/30/30/30 s，A 为 20/20/40/40 s，B 为 40/40/20/20 s。E6 原有 gain-vs-phase primary 不变，offset 仍是含 input 的 secondary；它把时序变为要检验的变化，同时匹配上述 exposure/calibration 条件。

相应的有界 E6 假设 \(H\) 是：固定 causal filterbank 与 locally frozen \(c,g\) 在 A/B 时序下相对 clock baseline 仍保有预测效用；本次没有检验 \(H\)。只有在同步测量及质量门槛合格时，若该预先声明的预测器未保留效用，才削弱此预测器本身，不推翻所有 \(F\) 或 input laws。本次没有 E6 数据或计算。若将来要加 mean/centered 诊断，应作为 prospective addendum，在查看 E6 outcomes 前另行冻结；不能改成新的 primary、winner-selection 或 gate，也不追溯修改既有冻结协议。

## 结果与冻结来源哈希

- 完整输出 `results.json` SHA-256：`6096f4cb831f4bf571a3791c7a57f135886eaa8094abb8844c2350b047297cc5`；4 记录 smoke 输出 `smoke_results.json`：`d1b5d3eb62eab6cb738f4a02431885a8715600d4f0b26cbdd086d446fff5447f`。
- 正式冻结 `freeze_manifest.json`：`3701e59266fe3eb5f0ff19cc338eb4724354b2f6d55848fff8fc71b0afbc4485`；其绑定的通过预检 SHA `dc92220b12a9a1070de4acf2a43e973199744299f4244af8aefd6fb18935e1cc`，预检快照 SHA `5ebb23f3ee4d450ac3cd3ed94c395d5280d879e855abce091486f3fd2ffe6782`。完整输出绑定同一冻结/预检 SHA。
- 源证据归档 SHA `a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f`；收据 SHA `9d247141f97d69ec0d302e1e67ea42005cb1d1af484d23f9cbfc2ab39c460880`；原 E5 freeze SHA `87549f38089e153ff0b0e4671ec90e8ac0d1418052505f545abaa12690302972`；科学设计协议 SHA `de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf`。
- 本 workstream 冻结项：CARD `d76cd6a75a61ca4bfc994bb98677f1d8817a150c209a9d389f783b00ae6b9e62`；protocol `83b67c1f6e8d5ab632e21c2b9376d60b492a2f653274556e7d38a097ff523f4b`；schema `f51907bda27104714f8b08af3491e5a31644ef41567b6575e54a298783594380`；runner `435a990ed70b723f96fa23c43af88278bec2f52f89900546a4be2fd80fbba7f3`；tests `4db6c6dcd8c309f01cb1bdd8fc01382c8fb9842082e6acf66a3ce52e181435c5`；独立审计计划 `a2f57104fe1af67512816cb571988c05b3a19a4a506a8fe34ded1ad3780aabe6`；冻结运行时描述 SHA `8df6667270a1a0e303fdfc076f32f5109ec7223b24e73229ba1ba20173fda284`。

- 独立 archive-derived 数值审计 `independent/independent_audit_full_schema_receipt.json` SHA-256 `b49d0cb5124d8d2b30fac912e492ad5435b9afe846b6c1afbbba2f27f5851c13`，状态 `PASS_NUMERICAL_AUDIT`；checker SHA-256 `7bc8400e999a28eb7d4fafab35793aa17840fc049d1eae7824b5a8b502e7147b`。覆盖 20/20 records、60 record-arm cases、20 gain-own bridge pairs、17 distinct animals / 19 animal-stratum rows；对 producer 比较 20 records、60 cases、20 bridge pairs、19 animal-stratum rows，3,251 项无失败。总计 6,968 checks 无失败；5,058 finite numeric pairs，匹配 NaN/不匹配 nonfinite/失败对均为 0，无无有限对类别或 unsupported record context。四类比较的最大绝对差 / 最大 scaled 差见 receipt。
- 实际 smoke 独立收据 `independent/independent_audit_smoke_schema_receipt.json` SHA-256 `761ad3afd039927888d856eced8bcaad55c758e4171caa52d5c72bd8b36b5016`：ID 9、1、23、24，12 cases + 4 bridge pairs，1,571 checks 无失败。数值 audit 通过仅表示保存向量恒等式及 producer 等价性审计通过；不是统一科学接受（receipt `scientific_acceptance=false`）、独立生物重复或 E6 检验。