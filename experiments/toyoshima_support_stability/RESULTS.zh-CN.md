# Toyoshima support-stability — results

_固定 B0/B1/BH/BQ 结果上的 post-hoc 描述性诊断：8 个 AN×literal-neuron stratum 内，历史增量与 current-only 几何/支持风险的经验秩关联。_

---

## 📋 目的与证据边界

比较两个固定 held-out 对比：`H_noP = L_BH − L_B1`（primary，在固定 B1 上加入 `ψ_H` 的嵌套对比）与 `H_vs_Q = L_BH − L_BQ`（secondary，非嵌套 replacement，不表示 H 的增量收益）。风险为匹配模型的 exact target-weight leverage（`H_noP` 配 B1，`H_vs_Q` 配 BQ）与共享的 same-sign `ψ_C` source 区间越界质量 `E_out`。

分析条件于既有 scored/common domain 与 eligible source；此前 eligibility 与预处理要求 P/H/C/F 完整支持，因此不能称为原始 cohort 的 outcome-blind 样本选择。风险定义本身只读取 stored leverage 与 C sign/`ψ_C`，不使用 H/F、prediction 或 loss；但固定 domain 与 eligibility 已受 P/H/C/F 完整性和预处理影响。没有新拟合、预测、打分、refit 或新 CV。

## 🧮 定义与读法

- 每个 target 是整只 physical animal 的 animal×AN×literal-neuron unit；stratum 内 unit 等权。
- risk 用 exact target weights 聚合存储 binary64 leverage；`E_out` 按 exact target weight 求同 sign source 区间外的质量。
- rho 是平均秩 Pearson 相关（Spearman），只使用已存 contrast 原值；`n_pairs<3` 是预先报告规则，不是数学上不可计算。
- **负 mean 只表示 BH 的 held-out loss 低于所比 baseline**（B1 或 BQ）；`rho<0` 只表示较高风险对应较负的 contrast，不保证 contrast 均值 <0，也不保证多数动物 BH 优于 baseline，更不表示 H 带来收益。
- 14 个 upstream unsupported units 的 losses/risks/contrasts/LOO 均为 null，保留其 status，不作为 0 或恢复计分。

## 📊 结构

| 项 | 计数 |
|---|---:|
| units | 76 |
| scored units | 62 |
| unsupported units | 14 |
| strata | 8 |
| scored episodes / records | 207 / 64 |
| rows（block/episode/fold/record/unit/stratum） | 860 / 260 / 76 / 80 / 76 / 8 |

所有 32 个 rho 均非 null（每条 lane 的 `n_pairs` 分别 6、7 或 11，等于该 stratum 的 scored units），`null_reasons` 全部为空；14 个 upstream unsupported units 的 risk 仍为 null，且不进入这些 pair。controlled tests 中的 missing-risk 边界不是本轮真实缺失。

## 🔗 秩关联

`H_noP` contrast（primary）；其中 **B1 leverage lane 为 primary association**，E_out lane 为 secondary association：

| stratum | n | rho vs B1 leverage | rho vs E_out |
|---|---:|---:|---:|
| AN=0 ASEL | 6 | 0.7714285714285715 | 0.637535577754862 |
| AN=0 ASER | 7 | -0.5714285714285714 | -0.5559369874958259 |
| AN=0 BAGL | 11 | 0.4818181818181818 | 0.4843447124140605 |
| AN=0 BAGR | 11 | 0.7272727272727273 | 0.37905238362839516 |
| AN=1 ASEL | 7 | -0.7142857142857143 | -0.8981774262781437 |
| AN=1 ASER | 6 | 0.6 | 0.6172133998483676 |
| AN=1 BAGL | 7 | -0.5 | -0.5378528742004771 |
| AN=1 BAGR | 7 | -0.6785714285714286 | -0.8046172777075038 |

`H_vs_Q` contrast（secondary，非嵌套）；两条 lane 均为 secondary association：

| stratum | n | rho vs BQ leverage | rho vs E_out |
|---|---:|---:|---:|
| AN=0 ASEL | 6 | 0.6 | 0.27322953332351235 |
| AN=0 ASER | 7 | -0.4642857142857143 | -0.1853123291652753 |
| AN=0 BAGL | 11 | 0.16363636363636364 | 0.7686340001353569 |
| AN=0 BAGR | 11 | 0.3 | -0.021058465757133066 |
| AN=1 ASEL | 7 | -0.14285714285714285 | 0.07484811885651198 |
| AN=1 ASER | 6 | -0.7142857142857143 | -0.3394673699166022 |
| AN=1 BAGL | 7 | -0.2857142857142857 | -0.7768985960673559 |
| AN=1 BAGR | 7 | -0.6785714285714286 | -0.8046172777075038 |

所有 lane 的 `null_reasons` 均为空。

## 📈 Contrast 分布

`H_noP`（primary）：

| stratum | n | mean | median | sign −/0/+ |
|---|---:|---:|---:|---:|
| AN=0 ASEL | 6 | 0.0011615052918078604 | 0.0002747709456944439 | 1/0/5 |
| AN=0 ASER | 7 | -0.004126359108788908 | 0.0004446636315159427 | 3/0/4 |
| AN=0 BAGL | 11 | 0.0008263236774954601 | -0.00009674751894016157 | 7/0/4 |
| AN=0 BAGR | 11 | 0.0023295179218816337 | -0.00031028810719813636 | 8/0/3 |
| AN=1 ASEL | 7 | 0.0033069174053344417 | -0.002977385442228725 | 4/0/3 |
| AN=1 ASER | 6 | 0.00703712030652279 | -0.0014461321043953558 | 4/0/2 |
| AN=1 BAGL | 7 | 0.0005809464608632938 | 0.00023428475045308983 | 2/0/5 |
| AN=1 BAGR | 7 | 0.001090487139615288 | 0.0011627919207340444 | 3/0/4 |

`H_vs_Q`（secondary）：

| stratum | n | mean | median | sign −/0/+ |
|---|---:|---:|---:|---:|
| AN=0 ASEL | 6 | 0.0059212139323434375 | 0.0029081039389211062 | 1/0/5 |
| AN=0 ASER | 7 | -0.0023050162881414404 | 0.0016284397012816586 | 2/0/5 |
| AN=0 BAGL | 11 | 0.000919841309033009 | -0.000025733352337542828 | 6/0/5 |
| AN=0 BAGR | 11 | 0.0038753603620328963 | -0.0000592924334828983 | 6/0/5 |
| AN=1 ASEL | 7 | 0.013562407035686392 | 0.009208544111705984 | 2/0/5 |
| AN=1 ASER | 6 | -0.010151427455960349 | -0.005706256612458504 | 5/0/1 |
| AN=1 BAGL | 7 | -0.00034225454255383666 | 0.00020530548912513517 | 3/0/4 |
| AN=1 BAGR | 7 | -0.0005132865217471504 | 0.00010039493147401615 | 3/0/4 |

## 🔍 固定拟合留一 profile

LOO 只省略该 held-out unit 的评分贡献；其他 target 的固定 fit 仍可把该动物用作 source。不是 source-deletion 参数稳定性，也不是新 CV。

`H_noP`：

| stratum | n | LOO mean range [min, max] | LOO sign −/0/+ |
|---|---:|---|---:|
| AN=0 ASEL | 6 | [0.0004029556455566323, 0.001460128132829777] | 0/0/6 |
| AN=0 ASER | 7 | [-0.005757436997602498, 0.0002430926598994314] | 6/0/1 |
| AN=0 BAGL | 11 | [0.00006144629920961799, 0.001039170913325903] | 0/0/11 |
| AN=0 BAGR | 11 | [0.0009383841300238495, 0.0026129972732685763] | 0/0/11 |
| AN=1 ASEL | 7 | [-0.006257273473956216, 0.006499680396933203] | 1/0/6 |
| AN=1 ASER | 6 | [-0.001995063872325548, 0.009652322234415233] | 1/0/5 |
| AN=1 BAGL | 7 | [0.00013610774469305207, 0.0007865087147680573] | 0/0/7 |
| AN=1 BAGR | 7 | [0.0007058919686273885, 0.0013199291262439986] | 0/0/7 |

`H_vs_Q`：

| stratum | n | LOO mean range [min, max] | LOO sign −/0/+ |
|---|---:|---|---:|
| AN=0 ASEL | 6 | [0.0019816727880454686, 0.00801014522519227] | 0/0/6 |
| AN=0 ASER | 7 | [-0.0039659889234604315, 0.00169021309303819] | 6/0/1 |
| AN=0 BAGL | 11 | [-0.0007674248873085114, 0.0016413442130013595] | 1/0/10 |
| AN=0 BAGR | 11 | [-0.00037791749773591685, 0.0065690495149787155] | 1/0/10 |
| AN=1 ASEL | 7 | [0.007076442023802173, 0.019533631904116167] | 0/0/7 |
| AN=1 ASER | 6 | [-0.012314131746810121, -0.005528885368194435] | 6/0/0 |
| AN=1 BAGL | 7 | [-0.0007245071342387408, 0.00048255318726288325] | 6/0/1 |
| AN=1 BAGR | 7 | [-0.0009293956421756424, 0.0001694423760368385] | 6/0/1 |

每个 contrast 各 76 行 per-animal profile，其中 14 行为 unsupported null；两 contrast 共 152 行，其中 28 行为 unsupported null。完整 profile 在 [`results.json`](results.json) 的 `strata[].contrasts[].loo_by_omitted_unit`。

## 🧾 Baseline 参照

`BH_minus_B0` 的 stratum 均值如下；四模型 `mean_loss` 原样保存在 `results.json` 的 `strata[].mean_loss`，本文件不重复旧 BQ raw MSE。

| stratum | BH−B0 mean |
|---|---:|
| AN=0 ASEL | -0.01723924328748855 |
| AN=0 ASER | 0.0014957943913523188 |
| AN=0 BAGL | -0.0021944671636380596 |
| AN=0 BAGR | 0.005501981107376411 |
| AN=1 ASEL | 0.017401416416081287 |
| AN=1 ASER | 0.00815562639869488 |
| AN=1 BAGL | 0.0007890604285566743 |
| AN=1 BAGR | 0.0024903524296953734 |

## 🐾 关键 animal-level 边界

- AN=0 ASER 是 8 个 stratum 中唯一 `H_noP` mean 为负的；其 median 为正且原始 d 混合（3 负 / 4 正），说明均值方向不代表多数动物方向。该 stratum 的 B1 leverage 与 E_out rho 均为负（数值见上表）。
- 仅省略 animal 17 的**评分贡献**会使该 stratum 的 `H_noP` 与 `H_vs_Q` mean 转为正（LOO 值见上表）。这是固定拟合的 leave-one-scoring-contribution-out，不是删除 source、不是 refit，也不是删动物建议。
AN=0 ASER 中 animal 17 的 unit 四模型 loss 如下（unit 级，不是新的 stratum 信息）：

| model | unit loss |
|---|---:|
| B0 | 0.028380875600112463 |
| B1 | 0.06003631886137329 |
| BH | 0.029693249140454347 |
| BQ | 0.05596964171567357 |

- 该 unit 的 B1 leverage 18.721411754、BQ leverage 93.857175279、`E_out = 1/2`、`dH = −0.03034306972`、`dQ = −0.02627639258`；BH 仍高于 B0。它是高影响/边界风险目标，不是“坏动物”或异常。
- 仅省略 animal 17 的评分贡献，AN=1 ASEL 的 `H_noP` mean 由正转负；仅省略 animal 12 的评分贡献，AN=1 ASER 由正转负（LOO 值见上表）。其余 5 个 primary stratum 的 LOO mean 方向不变；这不构成新的拟合稳定性证据。

## 🧠 假说闭环

H1 预期 B1 leverage 或同 sign `ψ_C` 越界质量越高，`H_noP` 越负；H2 对 `H_vs_Q` 作同样预期，但只作为非嵌套参照。实际 8 个 stratum 的方向分层混合：例如 `H_noP`–B1 rho 有 4 正 4 负，`H_vs_Q`–BQ rho 有 3 正 5 负；部分负 rho 的 stratum 其 BH mean 仍高于 B1。因此不能概括为“历史有益”。

在固定 current 基函数、有限动物与既有支持/估计风险下，结果最多支持一个**局部候选**：历史项的相对 loss 差可能随当前-only 支持与估计风险改变，表现为跨动物的补偿/边界模式。它不是普遍解释或控制律，不识别 memory、Markov closure、conditional information 或 causal effect，也不支持 online/physical-stimulus forecast。

## ⚠️ 限制

- 条件于固定 scored/common domain 与 eligible source；不是原始 cohort 的 outcome-blind 选择。
- `E_out` 是一维同 sign 经验区间；0 不等于 sufficient density 或 no distribution shift。
- 存储 leverage 是几何诊断，不是误差概率、prediction variance 或 CI。
- LOO 只省略 held-out 评分贡献，不是 source-deletion 稳定性或新 CV。
- 无 p-value、CI、bootstrap、equivalence、pooled score、global winner 或统一科学验收；方向不自动接受或拒绝假说。
- 未测 physical clock/input；filter/fill/QC、temporal support、edge handling 与 float32 quantization 未在本轮重新核验。
- 仅是 conditioned processed-observation 的 retrospective 诊断；本轮关联不提供 memory、Markov、control、causal 或 online 识别。
- 无新数据 replication；旧 cohort 与 raw MSE 已暴露。

## 📚 证据定位

- 完整数值：[`results.json`](results.json)
- producer receipt：[`run_receipt.json`](run_receipt.json)
- 独立技术核对：[`audit/real_reconciliation_receipt.json`](audit/real_reconciliation_receipt.json)
- 独立 reference：[`audit/real_independent_reference.json`](audit/real_independent_reference.json)
- 最终 claim review：[`audit/claim_review_receipt.json`](audit/claim_review_receipt.json)
