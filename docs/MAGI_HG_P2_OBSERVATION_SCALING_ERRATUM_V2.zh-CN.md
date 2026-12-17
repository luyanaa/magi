# MAGI-HG P2-Observation Scaling 二次勘误：交叉熵恒等式与负 entropy gap 解释

状态：二次勘误文档；不修改原始归档、原协议、原稿或前一份勘误。`scored=false`，`promotion="none"`。

## 0. 来源与撤回范围

| 项目 | 路径 / 值 |
|---|---|
| 原稿 | `docs/MAGI_HG_P2_OBSERVATION_SCALING_RESULTS.zh-CN.md` |
| 设计稿 | `docs/MAGI_HG_P2_OBSERVATION_SCALING_DESIGN.zh-CN.md` |
| 协议 | `results/magi_hg/p2_obs_scaling_protocol.json`（SHA-256 `73061925bf411462d01158db837181e9c41a44274c9b97aa71425ebb28c7681f`） |
| 汇总归档 | `results/magi_hg/p2_obs_scaling_score.json`（SHA-256 `350de2a7d5cad4e57458149829997aefc60f6fe7be557aeaad1930bdd2a42d04`） |
| 前一份勘误 | `docs/MAGI_HG_P2_OBSERVATION_SCALING_ERRATUM.zh-CN.md`（SHA-256 `be1620f7d513fd9e51ff2295e4b739632bd4902adbe335a7af0871e8ffcb83d3`） |
| 实现 | `experiments/magi_hg_round/p2_obs_scaling.py:436-461` |

本二次勘误撤回前一份勘误的以下表述：

1. 撤回 `docs/MAGI_HG_P2_OBSERVATION_SCALING_ERRATUM.zh-CN.md:28` 的错误等式
   `E[E_REAL] = H(p*, q) = H(q) + KL(p* || q)` 及其推论
   `E[E_REAL] − E[E_BAYES_H] = KL(p* || q)`。
2. 撤回同文件 `:30` 将 `E_MISMATCH_H` 称为“有限的相对熵差样本量”的措辞；该量本身仍准确定义为“经验交叉熵减模型预测熵（entropy gap）”，但它不是 KL divergence 的有限样本估计。
3. 撤回同文件 `:32` 中由负 entropy gap 单独推出“模型预测分布相对观测过于扩散/保守”的解释，以及“原稿 §1.6 对负值的‘过保守模型’方向没有问题”的背书。负值只能说明该聚合熵差为负；过度扩散必须由预测区间覆盖率、随机化 PIT、条件方差和尾部校准等独立诊断判断。

原稿 `docs/MAGI_HG_P2_OBSERVATION_SCALING_RESULTS.zh-CN.md:11` 的“交叉熵 − 熵 = KL 型失配”与 `:84`、`:96` 的“KL/模型失配分解”“过保守模型”解释同属被本二次勘误覆盖的文本；原稿与归档按冻结约定不改写。

## 1. 正确恒等式

对任意真实分布 $p^*$ 与模型预测分布 $q$，交叉熵的定义与恒等式为

$$
H(p^*, q) = -\mathbb{E}_{p^*}[\log q(Y)] = H(p^*) + D_{\mathrm{KL}}(p^* \,\|\, q).
$$

因此，只有在 $p^* = q$ 时才有 $H(p^*, q) = H(q)$；一般情形下不存在 $H(p^*, q) = H(q) + D_{\mathrm{KL}}(p^* \,\|\, q)$ 这一恒等式，因为 $H(q)$ 与 $D_{\mathrm{KL}}(p^* \,\|\, q)$ 的基准分布不同。正确的 entropy gap 期望为

$$
\mathbb{E}[E_{\mathrm{REAL}}] - \mathbb{E}[E_{\mathrm{BAYES\_H}}]
= H(p^*, q) - H(q)
= D_{\mathrm{KL}}(p^* \,\|\, q) + H(p^*) - H(q).
$$

在无限样本与精确预测 pmf 的假想极限下，该差值仍包含真实熵与模型熵之差 $H(p^*)-H(q)$；它不是非负的 KL，也不构成 Bayes 风险分解。

特别地，$H(p^*, q) - H(q) < 0$ 等价于

$$
H(q) - H(p^*) > D_{\mathrm{KL}}(p^* \,\|\, q),
$$

即模型预测熵超出真实熵的部分大于分布差异；这既可能来自模型确实更宽/更分散，也可能来自形状或位置失配（例如分布错位但更宽）、有限样本波动、预测 pmf 的 MC/离散化误差、预测子集再拟合差异等。仅凭负值无法区分这些机制。

## 2. 负 entropy gap 的正确诊断边界

负的 `E_MISMATCH_H`（归档中 CSH_ZAD_025 与 KS043）不能单独证明模型“过度扩散/保守”。判定过度扩散或尾部失配至少须结合：

- 预测区间覆盖率（名义覆盖率与实际覆盖率的偏差，按 horizon 与探针报告）；
- 随机化 PIT（概率积分变换）直方图/均匀性检验，区分位置偏移、过宽、过窄与尾部异常；
- 条件预测方差与均值（含 Fano 因子/离散度）是否与留出经验矩匹配；
- 尾部校准（低概率/极端计数区间的预测概率与经验频率对照）；
- 有限样本、MC 样本量、MC 种子与子集再拟合误差的单独量化。

未做这些诊断前，只能按本二次勘误将负值读作“聚合经验交叉熵低于模型预测熵”，不得作单变量机制断言。

## 3. 仍有效的定义、披露与结果

- **`E_MISMATCH_H` 的定义仍有效**：`E_MISMATCH_H = E_REAL − E_BAYES_H`，其中 `E_REAL` 是留出计数在模型 MC 预测 pmf 下的经验交叉熵（负对数预测密度的样本均值，nats），`E_BAYES_H` 是模型自身 MC 预测 pmf 的香农熵（nats）。它只是 entropy gap，不是逐样本 KL，也不是 Bayes 风险失配。
- **`E_BAYES_RICCATI_literal` 的量纲边界仍有效**：其为 `trace(w_task_sub @ P_ss)`，量纲为 rate²，仅作诊断，不能与 nats 量纲的 `E_REAL` 相减或比较量级。
- **原始缩放结果仍有效**：P2-Observation Scaling 的归档数值、协议、原稿、D1–D5 披露（包括探针解码器为评估时适配器、Riccati 排序使用 pool-only 拟合、探针行 ranker artifact、跨 k 子集再拟合混淆）均不变；早饱和 k≈4–8、小预算 Riccati 接近满池、无显著 U 型反噬等读数依赖 `E_REAL`，不依赖错误等式。
- **原稿 `mixed_or_inconclusive` 规则外机制判读仍保留**：不能改写成“失配驱动已证实”；本二次勘误不调整任何既有阈值、评分或归档 JSON。
- 归档 `results/magi_hg/p2_obs_scaling_score.json` 与 `results/magi_hg/p2_obs_scaling_cells/*.json` 中的 `E_MISMATCH_H` 键沿用原值，引用时必须同时注明其定义是“经验交叉熵 − 模型预测熵（entropy gap）”。

## 4. 受影响文本索引

| 文件 | 行 | 状态 |
|---|---:|---|
| `docs/MAGI_HG_P2_OBSERVATION_SCALING_ERRATUM.zh-CN.md` | 28, 30, 32 | 原勘误只读保留；本二次勘误撤回上述公式与单变量推断 |
| `docs/MAGI_HG_P2_OBSERVATION_SCALING_RESULTS.zh-CN.md` | 11, 84, 96 | 冻结原稿只读保留；由本二次勘误覆盖解释，数字与归档不变 |
| `experiments/magi_hg_round/p2_obs_scaling.py` | 436-461 | 原始实现只读；`E_MISMATCH_H` 数值定义不变 |

`scored=false`，`promotion="none"`。本文件仅纠正理论解释与推断边界，不产生新评分、不改变既有协议或归档。
