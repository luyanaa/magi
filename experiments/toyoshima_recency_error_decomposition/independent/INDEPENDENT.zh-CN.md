# 独立数学审查与数值审计记录

## 阶段状态与证据边界

本独立审查与数值审计计划由父级批准并保持冻结：`audit_plan.json` SHA-256 `a2f57104fe1af67512816cb571988c05b3a19a4a506a8fe34ded1ad3780aabe6`；官方 freeze SHA-256 `3701e59266fe3eb5f0ff19cc338eb4724354b2f6d55848fff8fc71b0afbc4485` 绑定通过的 preflight SHA-256 `dc92220b12a9a1070de4acf2a43e973199744299f4244af8aefd6fb18935e1cc`。父级已明确 GO；最终 checker SHA-256 `7bc8400e999a28eb7d4fafab35793aa17840fc049d1eae7824b5a8b502e7147b`。Full 独立收据 `independent_audit_full_schema_receipt.json` SHA-256 `b49d0cb5124d8d2b30fac912e492ad5435b9afe846b6c1afbbba2f27f5851c13` 为 `PASS_NUMERICAL_AUDIT`；这不等于统一科学接受。

本队列、E5 结果及 processed Y 已暴露；本工作是同 cohort 的探索性数值审计，不是外部 preregistration、盲化验证或独立生物学重复。producer schema/runner 已发布，CLI 只读取其实际 JSON 输出并逐项比对；不导入 producer 数学分解或聚合代码。实际输出路径固定为 `experiments/toyoshima_recency_error_decomposition/smoke_results.json` 与 `results.json`。

E5 报告显示 late input-gain recency 对比的组中位数为正，但动物方向并非一致；phase 也改善，gain-vs-phase 的 contrast 中位数接近零且方向混合。报告明确没有 p 值、区间估计、等效结论或统一科学接受。因此新工作是已暴露队列的探索性、同 cohort 数值分解，不能重述成独立重复或预注册验证。

## 数学审查

对同一 record / neuron / channel 的 late target 有效点，固定完全相同的 truth、预测时间点与 paired finite mask。记较旧 `ell=5` 预测为 $p_o=p_5$、较新 `ell=1` 预测为 $p_n=p_1$，$e_o=y-p_o$、$e_n=y-p_n$。使用逐点等权的窗口均值（population/ddof=0）：

$$
\Delta L = \operatorname{mean}(e_o^2)-\operatorname{mean}(e_n^2)
= C_{mean}+C_{center},
$$

$$
C_{mean}=\operatorname{mean}(e_o)^2-\operatorname{mean}(e_n)^2,
\qquad
C_{center}=\operatorname{mean}\!\left[(e_o-\operatorname{mean}e_o)^2\right]
-\operatorname{mean}\!\left[(e_n-\operatorname{mean}e_n)^2\right].
$$

该恒等式正确，条件是两边严格使用同一个非空 finite target mask、相同 frame 权重和同一 normalized Y；空 mask、mask 不同或非有限预测不能靠删除点后继续声称恒等式成立。

独立审计的替代代数形式为：令 $d=p_n-p_o$、$a=\operatorname{mean}(d)$、$b=d-a$，故 $\operatorname{mean}(b)=0$ 且 $e_n=e_o-d$。则

$$
C_{mean}=2a\operatorname{mean}(e_o)-a^2,
\qquad
C_{center}=2\operatorname{mean}(e_o b)-\operatorname{mean}(b^2).
$$

这与直接计算新旧误差均值、中心化平方误差不同路；所有量都在同一 finite mask 上重算。分解项可正、负、互相抵消或绝对值超过总差；不截断、不转换成贡献百分比，也不在总差为零/抵消时除以总差。
预定报告两个同量纲描述性动物级对比（normalized Y²）：$M=C_{mean}-C_{center}$ 分别用于 gain 与 phase 的共同四预测 mask，以及 gain-own `R` bridge mask；每个定义的动物都保留 signed $M$，不论其 $\Delta L$ 正负。另在同一共同 mask 上定义 $B_{centered,gain-phase}=C_{center,gain}-C_{center,phase}$，逐 record/channel 配对后按 loss-first 层级汇总为动物值；它是 paired centered-error difference，不是物理 input-specific effect，也不是 group-median subtraction。

$M$ 的 signed values/directions 全部报告；positive-total-recency 计数（$\Delta L>0$）单独报告。只有在 $\Delta L>0$ 子集中按 $|C_{mean}|$ 与 $|C_{center}|$ 严格比较定义 mean-dominant、center-dominant 和 exact-magnitude ties；不丢弃 $\Delta L\le0$ 动物的 $M$，不除以 $\Delta L$，不以相消/总差作分母。计数使用 AN0=11、AN1=8 固定分母并同时报告支持数。

### 解释边界和审查发现

- `C_mean` 是这段有限 target window 的平方平均有符号预测误差之差；`C_center` 是该有限窗口误差围绕各自窗口均值的平方离差之差。它们不是统计估计量的 bias/variance 分解，不是测量噪声方差、神经元方差或误差过程协方差的估计，也不构成因果中介分析。
- `input_gain` 的冻结 template 下，若 $K$ 与 donor 基项固定，则 $d=(c_1-c_5)+(g_1-g_5)K$；中心化后是 $(g_1-g_5)(K-\operatorname{mean}_S K)$。这是模型 template 的振幅修正，**不是**物理 input gain 或神经动力学参数变化。原始 $c/g$ 参数对所选 template 原点/参数化敏感；应以实际预测向量及误差恒等式为准，不把参数变化当作独立证据。
- 对冻结 `offset_only=A_d+K_d+c`，同一 late target 上若两窗只改变 $c$，则 $d$ 为常数、$b=0$；因此两个中心化 residual 向量应彼此相等，但**这些向量本身不应被要求为零**。独立控制检查 `max|b|≈0`、中心化 residual 向量差≈0，以及 scalar `C_center≈0`。向量比较用 `atol=1e-9, rtol=1e-12` 和中心化 residual operand 尺度；`C_center` 用 raw loss/component scale。这是实现/代数控制，不是因果负对照。
- E5 改变 ell 时 calibration window 的绝对时期及其样本内容一起改变。固定同一 target 只控制测试 Y/time/support，不随机化 calibration lag，也不消除 calibration 残差相关、校准信息量/精度差、未测状态、滤波初始化瞬态或模型错配。因此该诊断只分解旧 E5 条件下的操作性预测误差差，不识别 recency 的因果效应或机制。
- E5 继续使用固定 source beta、prefix normalization 和名义 row-clock 下同时间 processed YFP/CFP ratio；这不是新 causal Y、逐帧同步时间、10 秒预测、voltage、物理 input gain 或新生物学读出。禁止新拟合、噪声拟合、窗口选择、Y 重归一化或 test-mean 修正预测。

## 候选操作性假设与可证伪观察

这些是有限 cohort 描述性 pattern，不是显著性检验、接受阈值或机制主张；方向混合或相反可削弱单一方向描述，但不使用科学阈值；所有 pattern 可共存或均不出现，需保留逐动物结果和 undefined 状态。

1. **正向 recency 的分量账本。** 在 primary gain/phase 共同 mask 上，`ΔL_gain>0` 表示旧 gain 预测误差较大；`C_mean_gain` 与 `C_center_gain` 分别给出有符号误差均值和中心化误差分量。任一项非正都不否定另一项；这不是统计 bias/variance 分解。
2. **signed mean-vs-center contrast 与正向总 recency。** 对 gain 的共同 mask 与 gain-own bridge，报告每个定义动物的 $M=C_{mean}-C_{center}$ signed value，包括 `ΔL<=0`；positive-total-recency 另按 `ΔL>0` 计数。再只在 `ΔL>0` 动物中按 $|C_{mean}|$ 与 $|C_{center}|$ 严格比较绝对大小，逐层分别计 mean-dominant、center-dominant、exact tie；所有计数用 AN0=11、AN1=8 固定分母，不对任何 component 除以 `ΔL`。混合方向会削弱单一 cohort 方向描述；不使用科学阈值。
3. **gain-vs-phase centered-error contrast。** 在同一 gain/phase 四预测 common mask 上，报告 $B_{centered,gain-phase}=C_{center,gain}-C_{center,phase}$ 的逐动物 signed values、distribution 与方向。正负分别表示 gain 或 phase 的 centered-error change 数值较大，不代表物理 input-specific effect；混合/相反方向削弱统一方向描述，不用科学阈值或 group-median subtraction。
4. **phase recency 对照描述。** 在上述共同 mask 上分别报告 gain 与 phase 的总 `ΔL`。phase 同向只表示改善不局限于 gain readout 的描述性 pattern；相反方向可削弱该 pattern。phase 不是因果负对照，任一结果都不识别共享或独立机制。
5. **offset-only 常数差不变量。** 在自身 paired mask 上，centered residual vectors 应一致（不要求任一向量为零），`b_pred_center≈0` 且 scalar `C_center≈0`；中心化 residual vectors 的比较用 raw `1e-9 + 1e-12×centered-operand-scale` 容差，`C_center` 使用 raw loss/component 容差。超出容差是数值/contract 审核失败或需解释的偏离，不是实验证据。

## 预定支持、比较与汇总

- 范围为 primary20 的 20 records / 17 distinct animals、每个 late target `[N-2,N)` 上 `ell=1` 对 `ell=5`；不分析 early/mid、ell=3、其他窗口或新模型。新诊断仅 primary `prespecified_sensory`（ASEL、ASER、BAGL、BAGR），不扩展 `all_named`、`ASEL_only` 或 `ASER_only`；既有 E5 四组输出保持原样，不在本诊断重算 secondary groups。
- 仅 60 个 record-arm decomposition cases：20 条记录各自的 gain/phase（四预测共同 mask）与 offset-only（自身 paired mask），另有 20 个 gain-own-pair `R` bridge pairs。
- gain 自身 paired mask（truth + gain ell1/ell5）用于同 cohort E5 `R` bridge，并在其相同 gain errors 上计算 $M$；gain/phase decomposition、gain 与 phase 的 $M$ 和 $B$ 均使用 truth + gain/phase × ell1/ell5 四个预测的共同 mask。offset-only decomposition 用自己的 ell1/ell5 paired mask，绝不能缩小或改变 gain/phase mask。
- 使用冻结的状态/最小支持规则；至少区分 `absent_label`、`unsupported_source`、`insufficient_calibration`、`insufficient_assessment`、`rank_failure`、`zero_variance`、`numerical_failure`、缺失/unsupported 及 undefined zero denominator。校准/assessment 的 100 valid-frame 要求是既有最低规则；不满足者保留状态，不填零。若拟合 arm 在声明有效 truth 点上给出非有限 prediction，按数值失败报告，不能静默缩小 mask。
- 先逐 record/channel 算 MSE 与 signed components，再对 record 内 channel loss/component 求均值，再对同动物重复 record 的 loss/component 求均值；此后计算动物级 $M$、paired $B$ 与 `ΔL`。E5 `R` 和 `Cmean/L5`、`Ccenter/L5` 只从相应动物平均损失/分量计算，且仅当 `L5>0` 且有限；不除以 `ΔL`，不平均 ratios，不对 group medians 作减法。保留 AN0 固定分母 11、AN1 固定分母 8、defined n、coverage 与 undefined 原因；unique biological n 为 17，AN0/AN1 中有跨层动物，不能把两个 stratum 的分母相加成独立样本。
- 只做 primary sensory 组的描述性动物汇总（signed individual values、distribution/range、positive-`ΔL` dominance counts、支持数/固定分母），不做 p 值、生物学 CI、等效检验、population acceptance 或统一科学 pass/fail。

## 父级 GO 后的独立数值审计

1. 使用指定的完整 portable E5 archive `experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_full_evidence.tar.gz`（SHA-256 `a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f`）及其 `portable_evidence_receipt.json`（SHA-256 `9d247141f97d69ec0d302e1e67ea42005cb1d1af484d23f9cbfc2ab39c460880`）作为来源；先绑定 hashes/member digests，不使用 loose record 文件，不恢复原始 `040730` run，也不依赖已知缺失的旧 bundle。新 producer 的 smoke/full 输出分别为 `smoke_results.json` 与 `results.json`。
2. 全量 audit 所有 20 条、不是方便样本：核对精确 record/animal/AN/channel/group IDs、late `ell=1/5` cell IDs、相同 target frames/truth/valid masks、状态、支持计数、配对 masks、prediction-finite/scorable-mask NaN topology 与固定分母；只从实际归档数据/预测独立计算 60 decomposition cases、动物级 M/B 与 20 个 gain-own-mask E5 `R`/M bridge pairs。不得调用 producer 新 decomposer/aggregator 产出 independent numbers；可复用 archive-reader I/O 约定。
3. 对每个有效 paired record/channel 由 $e_o,e_n$ 直接计算 raw loss/components，同时以 $d=p_1-p_5,\;a=\operatorname{mean}(d),\;b=d-a$ 替代代数独立重算；检查 $\Delta L_{direct}=C_{mean}+C_{center}$ 及各 component 替代表达式。raw loss/component identity 使用冻结 `atol=1e-9`, `rtol=1e-12`；scale 包括底层 `L5/L1`、raw components、其和与比较差值。dimensionless `R`/component ratios 使用相同 abs/rel 数值，但 scale 仅用被比较的 dimensionless values；R identity 只比较 `R` 与 component-ratio sum。offset centered-vector agreement 用 raw `1e-9 + 1e-12×centered residual operand scale`，不要求 residual vectors 为零；scalar `Ccenter≈0` 使用 raw loss/component scale。
4. 每类数值比较报告有限对数、匹配/不匹配 NaN、最大绝对差和最大 scaled 差；支持状态/undefined/空数组另计，零有限对不能用默认 `max=0` 伪装通过。精确结构/状态/掩码错误独立报出，不允许宽松数值容差掩盖。
5. 在启动前设置 `PYTHONDONTWRITEBYTECODE=1` 和 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`，之后直接用 `.venv/bin/python` CLI 执行；不以 PATH 解析为 `python3`。不解压/复制整个 756 MB archive，不超过 1 GB 工作集、不加依赖/不调用网络/GPU。checker 要求显式 `--go`、冻结 plan/code/freeze/preflight SHA；schema adapter 对照 actual producer JSON。输出报告保留每个动物 signed M/B、strict-positive-\(\Delta L\) dominance counts 与所有 20 条记录对照。

**最终阶段状态：** 完成 smoke 与 full archive-derived audit，并逐项比较冻结 producer JSON；报告仅支持保存向量误差账本的数值恒等式和输出一致性，不识别 recency 因果效应、机制或独立生物学重复。full receipt 的 `scientific_acceptance=false`；E6 未执行。

## 实际执行与数值对照

- 最终 smoke 收据 `independent_audit_smoke_schema_receipt.json` SHA-256 `761ad3afd039927888d856eced8bcaad55c758e4171caa52d5c72bd8b36b5016`：`SMOKE_NUMERICAL_AUDIT`，ID 9、1、23、24，12 record-arm cases + 4 gain-own bridge pairs，1,571 checks、0 failures。
- 最终 full 收据 `independent_audit_full_schema_receipt.json` SHA-256 `b49d0cb5124d8d2b30fac912e492ad5435b9afe846b6c1afbbba2f27f5851c13`：20 records、60 record-arm cases + 20 gain-own bridge pairs；每个 record 的 gain/phase common mask、offset own mask 与 gain bridge 均 supported；17 distinct animals、19 animal-stratum rows，AN0/AN1 固定分母 11/8。无 source-\(\beta\) refit、新模型拟合、新预测或全 220-cell 重建。
- Full producer adapter 为 `PASS_PRODUCER_RESULT_ADAPTER`：20/20 records、60/60 cases、20/20 bridge pairs、19/19 animal-stratum rows、17 animals；额外 3,251 checks、0 failures。完整独立 ledger 共 6,968 checks、0 failures；所有 5,058 有限数值比较对通过，matching NaN=0、mismatching nonfinite=0、failed pairs=0、没有无有限对类别或 unsupported record context。

| 比较类别 | 有限对数 | 最大绝对差 | 最大 scaled 差 |
|---|---:|---:|---:|
| Raw loss/components | 4,126 | \(1.4211\times10^{-14}\) | \(1.3575\times10^{-5}\) |
| Prediction vectors | 292 | \(1.0195\times10^{-15}\) | \(9.8673\times10^{-8}\) |
| Offset centered-vector invariance | 279 | \(2.6645\times10^{-15}\) | \(2.6547\times10^{-6}\) |
| Dimensionless ratios/bridges | 361 | \(3.3307\times10^{-16}\) | \(3.3290\times10^{-7}\) |

独立直接 \(e_o,e_n\) 公式与替代 \(d=p_1-p_5,\;a=\operatorname{mean}(d),\;b=d-a\) 公式均在冻结尺度/容差内；offset 的 20/20 centered residual 向量相互一致且本身非零。Scalar offset \(C_{center}\) 20/20 在冻结 raw loss/component tolerance 内，其中 8/20 恰为浮点零，其余小量是容差内舍入值。向量一致性不要求 residual vectors 为零。

### 逐动物描述性对比

Dominance 只在严格 \(\Delta L>0\) 子集中比较 \(|C_{mean}|\) 与 \(|C_{center}|\)，并报告 fixed denominators；signed \(M=C_{mean}-C_{center}\) 对所有已定义动物保留。

| Context | AN0：\(\Delta L>0\)；mean/center/tie | AN1：\(\Delta L>0\)；mean/center/tie |
|---|---|---|
| Gain，common four-prediction mask | 9/11；6/3/0 | 7/8；7/0/0 |
| Phase，common four-prediction mask | 9/11；6/3/0 | 8/8；7/1/0 |
| Gain-own E5 \(R\) bridge mask | 9/11；6/3/0 | 7/8；7/0/0 |

这些是动物级绝对幅度排序，**不是** pooled loss improvement 的比例，也不支持“总体 loss gain 主要来自 mean”的解释。每个 gain/phase/bridge context 的 signed \(M\) 方向均为 AN0 7 正、4 负、0 exact zero；AN1 7 正、1 负、0 exact zero。正向总 recency 计数分别按各 context 的 \(\Delta L>0\) 子集保留在上表。

配对 \(B=C_{center,gain}-C_{center,phase}\) 是同一 common mask 下每个动物的 normalized \(Y^2\) MSE 差值，不是 group-median 相减：AN0 为 2 正/9 负/0 零，中位数 \(-0.0057852268\)，范围 \([-0.0351512665,\;0.0044924930]\)；AN1 为 4 正/4 负/0 零，中位数 \(0.0017358473\)，范围 \([-0.0115187254,\;0.0449952340]\)。所有 19 个 animal-stratum signed \(M/B\) 值、状态与 mask SHA 均在 full receipt。

### 保留的 checker 技术失败与修订链

以下均为 checker/serializer 错误，不是数据或科学假设失败。失败收据与退出状态均保留；带有 `pass` 字样的文件名不代表通过。

| Checker SHA-256 | 保留的失败证据与 exposure stage | 修订 |
|---|---|---|
| `b2eb503a0fe00fb510904153af3fbebf6451f2e7eb148e0a991635e5ef60b57c` | `independent_audit_smoke_receipt.json`：frozen field 的大小写拼写不一致；在任何 component 计算前中止。 | 改为读取官方 freeze 中观察到的 lowercase `r` 字段。 |
| `f1e536b5dc50551ebf2852d2820d735fd1da26417aed3f883c96b648dab4211d`；trace companion `47a1b0d024d81000adf722dd46d38521a7a1dc8a9a37455a279de87cab915f53` | `independent_audit_smoke_pass_receipt.json` 状态为 `AUDIT_ABORTED`；`independent_audit_smoke_trace_receipt.json` 指向 offset aggregation 中 local `raw_scale` list shadowing helper。该 abort 前已计算 sample 9 的 offset 通道 component；无结果被接受。 | 重命名 local scale list；failure receipt 的文件名不是 PASS。 |
| `82bcf1abaac997393881eb1050e43e2a7036f739b82a9309216ee69b33e79aa7` \(\rightarrow\) `ffcbc7a51e7850bddaf32c91391274a08575311838b137be439061af9e14c7f7` | `independent_audit_smoke_uncaught_failure.json`：sample 9 的 common/offset/bridge calls 后，record-status 读取未定义 `common_status`；offset C 已在此前计算但没有 receipt。 | 使用当前 `run_case` 返回的 common support status。 |
| `ffcbc7a51e7850bddaf32c91391274a08575311838b137be439061af9e14c7f7` \(\rightarrow\) `7bc8400e999a28eb7d4fafab35793aa17840fc049d1eae7824b5a8b502e7147b` | `independent_audit_full_recovery_receipt.json`：20 条 record 级分解已计算后，在 saved \(R\)-bridge 比较时 own summary denominator key 不匹配；未产生 accepted full receipt。 | 先按实际 own `by_AN` summary 与 saved E5 rollup 的字段映射读取整个 caller，再改为直接读取现行字段，无兼容 fallback/alias，数学、掩码、容差与范围不变；最终 smoke/full 均通过。 |

所有最终 CLI 使用 `PYTHONDONTWRITEBYTECODE=1`、native thread 数为 1，并直接调用 `.venv/bin/python`。E5 processed cohort 已暴露，因此本工作是同 cohort 的探索性数值审计，不是盲化验证、外部 preregistration、独立生物重复或 E6 的替代。