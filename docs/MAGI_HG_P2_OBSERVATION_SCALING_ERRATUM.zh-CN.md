# MAGI-HG P2-Observation Scaling 勘误：D2 分解与量纲边界

状态：勘误文档；不修改原始归档、协议或原稿。`scored=false`，`promotion="none"`。

## 0. 来源与撤回范围

| 项目 | 路径 / 值 |
|---|---|
| 原稿 | `docs/MAGI_HG_P2_OBSERVATION_SCALING_RESULTS.zh-CN.md` |
| 设计稿 | `docs/MAGI_HG_P2_OBSERVATION_SCALING_DESIGN.zh-CN.md` |
| 协议 | `results/magi_hg/p2_obs_scaling_protocol.json`（SHA-256 `73061925bf411462d01158db837181e9c41a44274c9b97aa71425ebb28c7681f`） |
| 汇总归档 | `results/magi_hg/p2_obs_scaling_score.json`（SHA-256 `350de2a7d5cad4e57458149829997aefc60f6fe7be557aeaad1930bdd2a42d04`） |
| 实现 | `experiments/magi_hg_round/p2_obs_scaling.py:436-461` |

撤回原稿 §0 D2 中过强的表述：“`E_REAL = E_BAYES_H + E_MISMATCH_H`（交叉熵 − 熵 = KL 型失配，即斑马鱼分解的 Poisson 对应）”，以及 §1.6 将该差值直接称作“KL/模型失配分解”的解释。D2 的量纲披露本身仍有效。

## 1. 精确实现与严格解释

实现（`p2_obs_scaling.py:436-461`）中，对每个子集拟合与每个 probe 单元：

- `E_REAL = mean(risk1_per_probe)`：留出观测计数在模型 MC 预测 pmf 下的 `−log p_model(y_obs)` 均值（1 s 端点，前 4 个 horizon 箱，跨原点、horizon 与 probe 平均），即**经验交叉熵 / 负对数预测密度的样本均值**；
- `E_BAYES_H = mean(ent1_per_probe)`：模型自身 MC 预测 pmf 的香农熵均值（nats），不是 Bayes 风险；
- `E_MISMATCH_H = E_REAL − E_BAYES_H`：**经验交叉熵减模型预测熵**（entropy gap），而不是逐样本 KL divergence；
- `E_BAYES_RICCATI_literal = trace(w_task_sub @ P_ss)`：量纲为 rate²，不是 nats，仅作诊断，不能与 `E_REAL` 相减或比较量级。

只有在额外假设“留出计数来自固定真实分布 `p*`，且 MC 预测 pmf 精确等于模型分布 `q`”时，其期望才可写成

`E[E_REAL] = H(p*, q) = H(q) + KL(p* || q)`，从而 `E[E_REAL] − E[E_BAYES_H] = KL(p* || q)`。

在有限样本、MC 预测 pmf 近似和模型自身随子集再拟合的条件下，`E_MISMATCH_H` 只是一个**有限的相对熵差样本量**：没有逐样本 KL 的非负性保证，不能称为“Bayes 风险失配”，也不能据此单独断言“模型失配”机制。

特别地，负值（CSH、KS043）只表示模型预测 pmf 的平均熵高于留出观测的经验交叉熵，即模型预测分布相对观测**过于扩散/保守**（另含有限样本与 MC 误差），而不是“负 KL”或“无失配”。原稿 §1.6 对负值的“过保守模型”方向没有问题，但应删去“KL 型失配”的标签。

## 2. 满池数值（归档原值，不改写）

下表中 `E_REAL`、`E_BAYES_H`、`E_MISMATCH_H` 单位为 nats；`E_BAYES_RICCATI_literal` 单位为 rate²，仅作诊断列示。

| 动物（满池 k） | E_REAL | E_BAYES_H | E_MISMATCH_H = E_REAL − E_BAYES_H | E_BAYES_RICCATI_literal（rate²，仅诊断） |
|---|---:|---:|---:|---:|
| CSH_ZAD_025 (44) | 1.7945 | 1.8253 | −0.0307 | 0.0482 |
| DY_009 (58) | 1.2994 | 1.0688 | +0.2306 | 0.0361 |
| DY_016 (101) | 1.9698 | 1.7859 | +0.1838 | 0.0079 |
| KS043 (31) | 1.0332 | 1.1059 | −0.0727 | 0.1171 |
| PL033 (19) | 1.6897 | 1.5951 | +0.0946 | 0.0295 |
| PL050 (22) | 1.9028 | 1.7270 | +0.1758 | 0.0899 |
| UCLA048 (31) | 1.0825 | 1.0363 | +0.0462 | 0.1064 |

量级范围：`E_MISMATCH_H` 为 −0.0727 至 +0.2306 nats，绝对值约占 `E_REAL` 的 1.7%（CSH）至 17.7%（DY_009）。它仍可作为“预测熵与经验交叉熵差”的连续诊断量使用，但不能解释为严格 KL 或 Bayes 风险分解。

## 3. 仍有效的披露与结论

- **D2 量纲披露有效**：Riccati 字面代理为 rate²，`E_REAL` 为 nats，Poisson 情形的分解恒等式在量纲上不成立；后续必须使用 `E_BAYES_H`（预测熵，nats）而非 `E_BAYES_RICCATI_literal` 做同量纲比较。
- **D3 排序器使用 pool-only 拟合**有效（坐标一致性；候选发射行只在 pool-only 坐标系存在）。
- **D4 探针行同时用于解码拟合与 Riccati 排序**的 ranker artifact 披露有效。
- **D5 跨 k 比较受子集专属再拟合混淆**有效：每个 k 的 `E_REAL` 来自独立 EM 再拟合，只能读作“预算 k 下 NLB 式拟合的探针可预测性”，不是固定模型的边际通道价值。
- 主要缩放读数（早饱和 k≈4–8、Riccati 小预算接近满池、无显著 U 型反噬）只依赖 `E_REAL`，不受本次符号/量纲勘误影响；原稿 `mixed_or_inconclusive` 的规则外机制判读仍应保留，不能改写成“失配驱动已证实”。
- 原始归档 JSON、协议、原稿不改动；后续文本引用 `E_MISMATCH_H` 键时须同时注明其实际定义是“经验交叉熵 − 模型预测熵（entropy gap）”。
