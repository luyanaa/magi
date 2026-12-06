# 三周期方向的时间一致性比较：full 结果

**状态：** producer 输出 [`results.json`](results.json) 为 `FULL_COMPLETED`（SHA-256 `49a682cf6da42e1fef5b237f0ec64194d6064e6c85bb00037cb067929fc5072d`）。独立重建 [`audit/independent_full_audit.json`](audit/independent_full_audit.json) 为 `INDEPENDENT_FULL_AUDIT_PASSED`（SHA-256 `8689079e0ad47ecc6e1a3c93f5cca4eac1ce19317c7ba0eeebea16d58476431f`）；收据 [`audit/independent_full_receipt.json`](audit/independent_full_receipt.json) SHA-256 `4e1c4e75f65d060924f67787be2cb53a04d584bb7202a7ab519ed60943ee83e5`。Smoke 输出 [`smoke_results.json`](smoke_results.json) SHA-256 `e1289c2257c8fff0511a7d04e883c86e757e1463278ac791872855344add1321`；独立 smoke audit `INDEPENDENT_SMOKE_AUDIT_PASSED`（[`audit/independent_smoke_audit.json`](audit/independent_smoke_audit.json)，SHA-256 `d86f16fdc68ba4ba56dd2b034f000117608084a2e67f66c0511e85c2414b62af`）。这是一项回顾性、同队列描述/预测分析；不是盲法预注册、独立外部复现、因果检验或科学接受判据。

## 冻结对象、队列与来源

状态定义为 `S0=g5 past [N-11,N-8)`、`S1=g1 past [N-7,N-4)`、`S2=共同 future [N-3,N)`；两次相邻起点各推进 4 个名义周期，S0→S2 合计 8 周期。类别顺序固定为 `[-1,0,+1]`。本 full run 覆盖既有 20 条记录、17 只动物、19 个 animal×AN 单位；分别分析 8 个 `AN × literal neuron` strata（ASEL、ASER、BAGL、BAGR），每层固定动物分母 AN0=11、AN1=8，共 76 个 animal×AN×neuron 单位槽和 80 个 record×neuron 三状态行。各层并非统计独立：动物及记录来源重叠。

新估计只使用既有审计方向结果中的 `feature_rows`，不用旧预测拟合/旧分数作为估计，也未重读 raw Y、NPY、影像或 movie。输入方向结果 SHA-256 `2fd81769f372efa6ed601f430103c5f2f00a1b71309d3bf92cdb732bb17ae220`；配对旧 schema `45af35cce25aa4acac01134e2b37fc53ae964e13d5b5628abeb517fd0e748142`；继承 source identity receipt `ee5830611162022366c814e9a1d6fad0f4d2832f6610b5c1314e1104d8af69f0`；继承旧独立审计 receipt `3e9770ebf9c4758b28266775f541e3675ace226260f1e54286ea0058892219da`；历史设计卡 `8a7e99eb2eb74d6193bb040226f3b7510648f45e8f9f74c72241361f7ec669ea`。本次 input receipt [`input_receipt.json`](input_receipt.json) SHA-256 `2dc685df3a8de56935821ebc71cceabf0ad046516313406c8ad169a562002876`，仅对这些缓存输入字节与 reviewed producer 文件作绑定。它不是 fresh Y hash validation；上游 processed-Y 来源仅沿用既有审计结论。

## 实际覆盖与支持状态

Full 输出保留全部固定槽：80/80 triple rows（65 `supported`、15 `unsupported`）；76/76 source folds 均 `computed`，没有 `no_source_donors`；76 个目标单位中 62 个 `supported` complete units、14 个 `unsupported_expected_repeat`。精确有理数、status 与支持类别由独立实现重建一致；同源权重边际恒等式 `q0 K01 K12 = q2 = q0 K02` 在 76/76 folds 全部 `verified_by_construction`，这是代数恒等式，不是 Markov 一致性证据。

### Source row-TV 与 q2 支持

每个 fold 的三个 source row-TV comparison 都保存所有三类行：`-1` 与 `+1` 各有 76 个 numeric row TVs，`0` 行在三个 comparisons 的 76/76 folds 均明确 `undefined_row`（不是零 TV）。因此不称为 full identified three-state kernel。跨全部 strata 的 numeric source row-TV 取值范围：`K01 vs K12` 0–1；`K01K12 vs K02` 0–0.375；`K12² vs K02` 0–0.6667。下表按 stratum 列出每 fold 的合格 donor 数、单类别 q2 folds，以及定义行上的 source row-TV 范围（显示小数四舍五入至 4 位；精确值在 JSON）。

| AN | neuron | source folds | eligible donor animals/fold | q2 singleton folds（状态） | K01/K12 TV | K01K12/K02 TV | K12²/K02 TV |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | ASEL | 11 | 5–6 | 1（+1） | 0–1 | 0–0.3750 | 0–0.2500 |
| 0 | ASER | 11 | 6–7 | 0 | 0–0.5000 | 0–0.2500 | 0–0.3333 |
| 0 | BAGL | 11 | 10 | 0 | 0–0.5714 | 0–0.2143 | 0.0091–0.2143 |
| 0 | BAGR | 11 | 10 | 0 | 0.0286–0.7462 | 0.1187–0.2912 | 0.0124–0.3108 |
| 1 | ASEL | 8 | 6–7 | 8（+1） | 0–1 | 0 | 0 |
| 1 | ASER | 8 | 5–6 | 1（−1） | 0.1667–1 | 0–0.2500 | 0–0.3333 |
| 1 | BAGL | 8 | 6–7 | 1（−1） | 0.4167–1 | 0–0.3750 | 0–0.5000 |
| 1 | BAGR | 8 | 6–7 | 0 | 0–1 | 0–0.2500 | 0.1111–0.6667 |

全局 source q2 在 65/76 folds 支持 `{-1,+1}` 两类；其余 11 folds 为单类别（2 folds 为 `{-1}`、9 folds 为 `{+1}`）。单类别 source q2 是 source-composition degeneracy，不代表 target ceiling；例如稀有 held-out target class 仍可能损失很高。Target query TV 另按每条目标记录真实 `h=S1`、`c/s=S0` 先算，再对完整 repeat unit 均值；下表目标 TV 与 paired Brier 对应同一个 contrast mask。

## 三个 primary paired contrasts

差值定义均为左分数减右分数，负值代表左侧 Brier 较低。每格 Brier 是 `median [min,max]`，`TV` 也是配对 mask 内 unit-mean TV 的 `median [min,max]`；`sign` 顺序为 `negative/zero/positive`。paired n 为完整 animal×AN×neuron units。三类 Brier 是平方误差和（不除以 3）；此处小数显示至 4 位，exact rational 以 producer JSON 为准。

### `time_transport`: `BS(K01(S1)→S2) − BS(K12(S1)→S2)`；查询 `h=S1`

| AN | neuron | n | early_on_late BS | late_direct BS | ΔBS median [min,max] | sign −/0/+ | target TV median [min,max] |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | ASEL | 6 | 0.2500 [0,2] | 0.2222 [0,2] | −0.1111 [−0.2222,0.5000] | 3/1/2 | 0.3333 [0,0.5000] |
| 0 | ASER | 7 | 0.5000 [0.2222,0.8889] | 0.5000 [0.2222,2] | −0.2778 [−1.5000,0.2778] | 4/1/2 | 0.1667 [0,0.5000] |
| 0 | BAGL | 11 | 0.8099 [0.0988,1.2099] | 0.8889 [0.5000,0.8889] | −0.0790 [−0.7901,0.7099] | 7/0/4 | 0.2778 [0.0303,0.4444] |
| 0 | BAGR | 11 | 0.9800 [0.1800,1.1250] | 0.2778 [0.0661,2] | 0.7222 [−1.8200,1.0589] | 4/0/7 | 0.5182 [0.0286,0.7000] |
| 1 | ASEL | 7 | 0.8889 [0,2] | 0 [0,0] | 0.8889 [0,2] | 0/2/5 | 0.6667 [0,1] |
| 1 | ASER | 6 | 0.5000 [0,2] | 0.2222 [0,2] | 0.2778 [−1.5000,2] | 2/0/4 | 0.4167 [0.1667,1] |
| 1 | BAGL | 7 | 0.8889 [0.1250,2] | 0.1250 [0,2] | 0.7639 [−1.8750,2] | 1/0/6 | 0.5000 [0.4167,1] |
| 1 | BAGR | 7 | 0.8889 [0,2] | 0.8889 [0,0.8889] | 0 [−0.8889,2] | 2/2/3 | 0.6667 [0,1] |

### `stage_composition`: `BS((K01K12)(S0)→S2) − BS(K02(S0)→S2)`；查询 `c=S0`

| AN | neuron | n | stage_composed BS | long_direct BS | ΔBS median [min,max] | sign −/0/+ | target TV median [min,max] |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | ASEL | 6 | 0.2222 [0.0313,2] | 0.2500 [0,2] | 0.1111 [−0.4688,0.2222] | 2/1/3 | 0.3333 [0,0.3750] |
| 0 | ASER | 7 | 0.2222 [0.2222,1.2099] | 0.5000 [0.2222,2] | −0.2778 [−0.8750,0] | 4/3/0 | 0.1667 [0,0.2500] |
| 0 | BAGL | 11 | 0.5308 [0.5000,0.7664] | 0.6531 [0.4132,1.0579] | 0.0365 [−0.5204,0.1175] | 4/1/6 | 0.0606 [0,0.2143] |
| 0 | BAGR | 11 | 0.4271 [0.1728,1.3889] | 0.5000 [0.1250,2] | 0.2518 [−0.9952,0.4089] | 4/0/7 | 0.2061 [0.1187,0.2912] |
| 1 | ASEL | 7 | 0 [0,0] | 0 [0,0] | 0 [0,0] | 0/7/0 | 0 [0,0] |
| 1 | ASER | 6 | 0.1119 [0,2] | 0.2222 [0,2] | −0.0486 [−0.1235,0.1250] | 3/2/1 | 0.0972 [0,0.2500] |
| 1 | BAGL | 7 | 0.0556 [0.0313,2] | 0 [0,2] | 0.0556 [−0.4688,0.0800] | 2/1/4 | 0.1667 [0,0.3750] |
| 1 | BAGR | 7 | 0.3951 [0,1.2099] | 0.8889 [0,0.8889] | 0.1250 [−0.4938,0.3210] | 2/1/4 | 0.1667 [0,0.2500] |

### `late_square`: `BS((K12²)(S0)→S2) − BS(K02(S0)→S2)`；查询 `s=S0`

| AN | neuron | n | late_squared BS | long_direct BS | ΔBS median [min,max] | sign −/0/+ | target TV median [min,max] |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | ASEL | 6 | 0.1119 [0.0988,2] | 0.2500 [0,2] | 0.0494 [−0.3750,0.0988] | 2/1/3 | 0.2222 [0,0.2500] |
| 0 | ASER | 7 | 0.2813 [0.2222,1.5802] | 0.5000 [0.2222,2] | −0.2778 [−0.6797,0.0590] | 4/1/2 | 0.1111 [0,0.1875] |
| 0 | BAGL | 11 | 0.5160 [0.5000,0.8062] | 0.6531 [0.4132,1.0579] | −0.0358 [−0.5204,0.1303] | 6/0/5 | 0.0544 [0.0159,0.2143] |
| 0 | BAGR | 11 | 0.4755 [0.1972,0.9499] | 0.5000 [0.1250,2] | −0.0245 [−1.0501,0.1171] | 7/0/4 | 0.0640 [0.0124,0.3108] |
| 1 | ASEL | 7 | 0 [0,0] | 0 [0,0] | 0 [0,0] | 0/7/0 | 0 [0,0] |
| 1 | ASER | 6 | 0.0039 [0,2] | 0.2222 [0,2] | −0.1111 [−0.2222,0.0247] | 3/1/2 | 0.2222 [0,0.3333] |
| 1 | BAGL | 7 | 0.0078 [0,2] | 0 [0,2] | 0.0032 [−0.5000,0.0078] | 2/1/4 | 0.0625 [0,0.5000] |
| 1 | BAGR | 7 | 0.1250 [0,2] | 0.8889 [0,0.8889] | 0.1250 [−0.8889,1.1111] | 2/0/5 | 0.3333 [0.2500,0.6667] |

## Secondary calibration anchors

这些是同目标基线差，仅供校准参照，不跨目标比较 Brier。每格为 `paired n; ΔBS median [min,max]; signs −/0/+`；没有配套 TV 指标。

| AN | neuron | early_anchor: early_direct−middle_prior | late_anchor: late_direct−future_prior | long_anchor: long_direct−future_prior |
|---:|---|---|---|---|
| 0 | ASEL | 6; −0.3200 [−0.7800,1.6800]; 5/0/1 | 6; 0.0711 [−0.0800,0.1422]; 2/1/3 | 6; −0.0400 [−0.0800,0.4200]; 3/1/2 |
| 0 | ASER | 7; 0 [0,1.1111]; 0/4/3 | 7; 0.2778 [0,0.6111]; 0/3/4 | 7; 0.2778 [0,0.6111]; 0/3/4 |
| 0 | BAGL | 11; −0.1567 [−0.1701,1.0200]; 7/0/4 | 11; 0.1689 [0,0.3889]; 0/4/7 | 11; −0.0669 [−0.0868,0.5204]; 7/0/4 |
| 0 | BAGR | 11; −0.2250 [−0.3450,0.7750]; 7/0/4 | 11; −0.1789 [−0.4719,0.8750]; 8/0/3 | 11; −0.1200 [−0.1450,0.8750]; 7/0/4 |
| 1 | ASEL | 7; −0.2222 [−0.8889,1.7778]; 6/0/1 | 7; 0 [0,0]; 0/7/0 | 7; 0 [0,0]; 0/7/0 |
| 1 | ASER | 6; 0.3111 [−0.0978,1.6800]; 3/0/3 | 6; 0.0711 [−0.0800,0.1422]; 2/1/3 | 6; 0.0711 [−0.0800,0.1422]; 2/1/3 |
| 1 | BAGL | 7; 0.2778 [0,0.6111]; 0/3/4 | 7; 0.0694 [−0.0556,0.0694]; 2/1/4 | 7; −0.0556 [−0.0556,0.4444]; 4/1/2 |
| 1 | BAGR | 7; −0.2778 [−0.3889,1.5000]; 5/0/2 | 7; −0.2222 [−0.5000,0.6667]; 5/0/2 | 7; −0.2222 [−0.5000,0.6667]; 5/0/2 |

## 目标端点与 ceiling 诊断

表中 S2 类别顺序为 `[-1,0,+1]`。`domain` 指完整受支持 target-unit 的所有 expected repeats，不要求覆盖固定 11/8；域外固定槽仍是 unknown。`prior zero` 是域内所有已定义 future-prior unit losses 全为 0，必须同时满足 n>0、完整受支持域非空、S2 恒定和全部 prior losses defined 才可报告 `observed_late_ceiling`。

| AN | neuron | requested S2 supported/records | requested S2 classes | complete domain units | domain S2 classes | prior defined/domain; all zero? | result |
|---:|---|---|---|---:|---|---|---|
| 0 | ASEL | 6/12 | [1,0,5] | 6/11 | [1,0,5] | 6/6; no | `not_constant_endpoint` |
| 0 | ASER | 8/12 | [2,0,6] | 7/11 | [2,0,5] | 7/7; no | `not_constant_endpoint` |
| 0 | BAGL | 12/12 | [6,0,6] | 11/11 | [6,0,6] | 11/11; no | `not_constant_endpoint` |
| 0 | BAGR | 12/12 | [4,0,8] | 11/11 | [4,0,8] | 11/11; no | `not_constant_endpoint` |
| 1 | ASEL | 7/8 | [0,0,7] | 7/8 | [0,0,7] | 7/7; yes | `observed_late_ceiling` |
| 1 | ASER | 6/8 | [5,0,1] | 6/8 | [5,0,1] | 6/6; no | `not_constant_endpoint` |
| 1 | BAGL | 7/8 | [6,0,1] | 7/8 | [6,0,1] | 7/7; no | `not_constant_endpoint` |
| 1 | BAGR | 7/8 | [5,0,2] | 7/8 | [5,0,2] | 7/7; no | `not_constant_endpoint` |

唯一 `observed_late_ceiling` 是 AN1×ASEL 的 7 个 complete supported units：每个 S2 均为 `+1`，7/7 future-prior losses defined 且为零。固定 8 个槽中的 `12:AN1:ASEL` 不支持，仍 unknown；不得把它静默补入 ceiling 域。该层 8 个 source folds 的 q2 又全为单类别 `{+1}`。这是“source 单类别”和“受支持 target 域 zero-loss ceiling”同时出现的明确退化情形；K01K12 vs K02 与 K12² vs K02 的零 TV/零分数差不能用作时间齐次或 Markov 结构的科学确认。其它 3 个单类别 source folds（AN0×ASEL、AN1×ASER、AN1×BAGL）也单独保留在 source diagnostics，并不自动成为 target ceiling。各 strata 的完整 unit IDs、缺失 IDs、per-unit prior losses 与类别计数均在 [`results.json`](results.json)。

## 有界的假设更新与解释边界

Full 结果中三个 primary ΔBS 的 stratum 中位数方向不统一：time-transport −0.2778 至 +0.8889，stage-composition −0.2778 至 +0.2518，late-square −0.2778 至 +0.1250。重点对照显示“各自对自身先验可预测”不等于“同一核可跨时段搬运”：AN0×BAGR 的 early anchor median ΔBS 为 −0.2250（11 个配对单位中 7 个 negative、4 个 positive），late anchor 为 −0.1789（8 个 negative、3 个 positive；两项均无零值），所以这里只能说配对中位数为负且多数单位较低，不能推出每个单位如此或平均风险更低；但把早期核 K01 搬到 late S1 的 `time_transport` ΔBS 中位数为 +0.7222，查询 h 的 TV 中位数为 0.5182。该层 late-square 的 TV 中位数 0.0640、ΔBS 中位数 −0.0245 看起来更接近 late baseline，却不能抵消或替代早晚核间 h 差异。AN1×BAGR 的 h-查询 ΔBS 中位数恰为 0，但 h-TV 中位数 0.6667，说明 median-score tie 不代表 row identity；同层 late-square ΔBS 中位数 +0.1250、TV 中位数 0.3333。AN1×ASEL 则是 endpoint 对齐造成的反例：7/8 complete-unit ceiling 上 CK 与 square TV、ΔBS 均为 0，但 time-transport 的 h-TV 中位数 0.6667、ΔBS 中位数 +0.8889；常数 future endpoint 可让 composition/square 表面完美，不能当作 homogeneity 证据。这些 finite-cohort estimated tables/forecasters 是分层描述，不构成形式的生理时间齐次拒绝；估计误差、未知输入/测量、动物混合等仍是竞争解释。受控系统本身也不要求忽略输入后仍有同一个 homogeneous kernel。Row-TV 描述核行身份，target Brier 描述特定预测目标分数，二者不可互换；小 TV 不是接受证据，有限样本的非零/较大差异也不是自动拒绝。

时间齐次 `K01=K12` 与 CK/observable-Markov closure 是不同主张；`K02=K01K12` 在适当可观测 Markov 假设下是必要条件而非充分条件。时间齐次 kernel 也不要求 source marginals `q0,q1,q2` 相同（stationarity）；本实验没有 stationarity 检验。同源权重下 `q0K01K12=q2=q0K02` 是构造恒等式，不是 consistency finding。旧 pairwise K12/gap1 与 K02/gap5 的对照仅作为计算审计：full 152/152、smoke 48/48 记录均 donor/target 支持集合完全相同，kernel、直接概率、record Brier、unit loss 的 exact 值和 float cross-check 一致；这是实现 parity，不是独立科学复现。
**下一本地候选问题（未运行，需单独冻结 exploratory card）：** 仅用现有 processed `feature_rows`/S0,S1,S2 triples，在相同 AN×neuron strata 与 whole-animal-heldout 下，比较 `P(S2|S1,S0)` 和 `P(S2|S1)` 对 S2 的 held-out Brier，限制在共同 complete support，询问固定最新 S1 后加入较早 S0 是否仍改善预测、以及多少查询因未见的 S0,S1 组合而不支持。未见过去状态组合必须保持 undefined，不 smoothing、不 fallback；增加条件状态估计会提高有限样本估计风险。即使观察到预测增益，也不证明 intrinsic memory 或 causal F；动物/背景混合与测量差异仍是竞争解释。此处仅提出问题，没有新拟合或 triple 统计；不需要新 Y、features 或 acquisition。独立受控输入/扰动数据仅可作为将来的可选 external validation（尤其若讨论 causal/control claims），不是此本地候选的下一步或前置条件。

没有 p-value、bootstrap、CI、permutation、跨 strata pooled score、global winner/pass、因果结论、control-F identification、全神经动力学/符号状态充分性结论或外部验证。`K02=K01K12` 与 `K12²=K02` 仅按冻结分析作描述/预测比较；未知上游过滤/QC 与压缩状态等竞争解释仍存在。