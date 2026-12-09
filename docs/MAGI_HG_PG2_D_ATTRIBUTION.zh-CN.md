# MAGI-HG PG2-D｜二鱼低频归因诊断

_开发试验。先锁协议，再做最终得分；不作外部确认，不改变 PG2 晋升结论。_

## 结论摘要

**PG2 的两个候选仍不晋升。** PG2-D 只在冻结的二鱼开发数据上替换一个组件做归因诊断；最终结果通过了无替换基线数值 parity，原始 PG2 两鱼门禁逐项不变。四项诊断没有给出一致、可分离的单一根因，因此报告为**混合证据**，不把任何一项写成唯一根因，也不把非因果参考当作可上线修复。

- **D1（OBS-oracle）**：用未来同刻 context 投影作为**代理轨迹**，经过冻结的训练读出，衡量重构/读出地板。它不是未知真实 latent 或真实 H 的 oracle；不使用评估探针作为输入，也不重新拟合 decoder。
- **D2（仅换初态）**：因果 2 s 多帧同化只改初态；非因果 4 帧回推是参考，明确不可上线，并按起点 +2.0 s 的匹配窗口评分。
- **D3（逐帧 prior context reset）**：每一目标帧用 context 推到上一帧的 prior 重置一步预测，固定 A/H/Q。它是**逐帧重置**，不是真实 A 替换；realized innovation 含 context 重构误差，不能称为 process innovation，不能据此断定 A 失配。
- **D4（proxy innovation 形状）**：只用训练前缀的 proxy latent innovations；初态、A/H/Q 一二阶矩和 slot 数固定；联合行重采样/顺序块与 Gaussian 对比，不读评估探针更新隐状态。
- **固定快态**：64 槽为 4 慢 + 60 快；有色/白残差为 4 慢 + 44 快 + 16 残差；32 槽为 4 + 28 或 4 + 20 + 8。**没有增加 80 槽快态**，`added_stochastic_slots = 0`。

## 冻结与执行账本

| 项目 | 值 |
| --- | --- |
| 原始 PG2-D 协议提交 | `e2995c9c90c986935b0c169a89d7c0ff6e09dd7a` |
| 原始协议在任何 trace 读取之前冻结 | 是 |
| 协议 SHA-256 | `4908e32da0a8ff0a3b045f3fec6efef9458e3039f69aa88ff2c5abee66f9b6b1` |
| 最终 runner 提交 | `b9b2bc0dc1ff2ed0f8c975d4b6a4011dec250119` |
| 最终执行锁提交 | `30e4149b6a`（文件 SHA-256 `29b7a4cb1f687aae782dfa37c2cd320f16073b843f7c90cdf1ffbfec67ad10d8`） |
| 最终 runner SHA-256 | `08585ffae852a9e510d1865dd8aa0d3379e7baaa0292c68f2837cce5680b0c9d` |
| 测试 SHA-256 | `35d92e60bb5176ebbbe073ab8d698479f776f1ebb0a453b739de07d68d07b4b2` |
| 最终结果 SHA-256 | `b09a8224933b79a913937440d39d409613fe1a823bc961455123c9b7a07d06b4` |
| 最终结果记录的锁 SHA-256 | `29b7a4cb1f687aae782dfa37c2cd320f16073b843f7c90cdf1ffbfec67ad10d8` |

**执行历史必须分开读：** 原始协议在任何 trace 读取前冻结；最终更正 runner 在最终得分前重新锁定。此前有 4 次预最终尝试：

1. 首次锁后停在 batched readout orientation，未写结果；
2. 第二次锁后停在 archived-result nesting，未写结果；
3. 第三次锁后停在 non-finite JSON metrics，未写结果；
4. 第四次锁后写出了 **parity-failed** 账本 `results/magi_hg/pg2_d_v1_results_parity_failed.json`（SHA-256 `7579aed51dc72a1b664b3248458893a11e588e02a7292a526401808c3a2c264b`）。该账本保留作审计，**不参与任何最终数字或结论**。

首次 trace 读取发生在第 1 次预最终尝试；因此最终更正 runner 的锁是“先于最终得分”，**不是**“先于首次 trace”。最终锁后只执行了一次得分运行。不要把最终修订说成“先于首次 trace”，也不要把整个执行说成“完全一次启动”。

## 输入、信息集与评分

沿用 PG2/PG1 输入锁：两条 Palieri 温控开发鱼，`0:3780` 训练，`3780:5040` 中间段不评分，`5040:7560` 评估；512 路 context、512 路独立 probe；16 个不重叠起点/鱼，55 帧 = 27.5 s；16 draws；种子流沿用 PG2 `SeedSequence([20261620, fish, slots, regime, origin])`。

- probe 只在训练前缀拟合读出和测量噪声，以及最终评分时使用；不作为生成器初态、未来输入或逐帧 state update 的输入。
- D1 只读未来 context，不读未来 probe；D2 非因果回推只读 `o..o+4` 的 context；D3 逐帧 reset 只读 context；D4 innovation pool 只由训练前缀构造。
- 测试覆盖 future/probe poison、非方阵 readout 方向、已知 AR(1) 的 Q 匹配、零噪声/零扰动极限和归档结果独立复算；最终 `pytest` 为 **9 passed**，无 skip。

## 二鱼原始门禁（未改动）

64 槽原始 PG2 门限仍为幅值 ≤ 0.15、空间协方差 ≤ 0.10、时滞协方差 ≤ 0.10，并对匹配对角 OU 要求 ≥1% 路径能量改善。结果如下（`True` 表示该项绝对门达到）：

| 鱼 | 臂 | 幅值 | 空间 | 时滞 | 原始晋升 |
| --- | --- | ---: | ---: | ---: | --- |
| `5112020_f0_ok` | diagonal OU | false | false | false | 基线 |
| `5112020_f0_ok` | slow_fast | false | false | false | 否 |
| `5112020_f0_ok` | slow_fast + white | false | false | false | 否 |
| `5112020_f0_ok` | slow_fast + colored | false | false | false | 否 |
| `5112020_f1_ok` | diagonal OU | false | true | false | 基线 |
| `5112020_f1_ok` | slow_fast | false | true | false | 否 |
| `5112020_f1_ok` | slow_fast + white | false | true | false | 否 |
| `5112020_f1_ok` | slow_fast + colored | false | true | false | 否 |

两个候选都未同时过两鱼三项绝对门和路径能量门；white 是机制对照，不是候选。32 槽敏感性和 180 s 平稳诊断不改变晋升结论。**非因果参考（D1、D2 回推、D3 逐帧 reset）永远不晋升；D2 因果同化和 D4 也只是诊断。**

## D1：未来 context 代理轨迹的重构地板

D1 的 latent 轨迹不是真实 latent，也不是对未知 H 的替换：它把每个未来帧的 context 图表投影直接当作代理轨迹，经过该臂**冻结的训练读出**和冻结 probe 噪声。它使用未来 context，因此非因果、不可上线；它回答的是“即使知道未来 context，读出和 context 重构还能解释多少误差”。

**64 槽路径能量分数（越低越好；括号内为相对冻结基线的改善）：**

| 鱼 | 臂 | 基线 | OBS-oracle | 改善 |
| --- | --- | ---: | ---: | ---: |
| `5112020_f0_ok` | diagonal OU | 0.5424 | 0.4817 | +11.19% |
| `5112020_f0_ok` | slow_fast | 0.5827 | 0.5679 | +2.55% |
| `5112020_f0_ok` | slow_fast + white | 0.5833 | 0.5679 | +2.66% |
| `5112020_f0_ok` | slow_fast + colored | 0.5828 | 0.5679 | +2.57% |
| `5112020_f1_ok` | diagonal OU | 0.4306 | 0.3993 | +7.26% |
| `5112020_f1_ok` | slow_fast | 0.5294 | 0.5004 | +5.48% |
| `5112020_f1_ok` | slow_fast + white | 0.5293 | 0.5004 | +5.46% |
| `5112020_f1_ok` | slow_fast + colored | 0.5297 | 0.5004 | +5.53% |

32 槽方向相同（slow_fast 约 3.4–3.5%，diagonal 约 6.1–11.5%），不作为晋升。white 与 colored 的 oracle 最大差异为 `0.0`，符合它们共享读出/特征的预期。

**读法：** 即使把未来 context 直接投影进来，slow_fast 的路径能量也只改善约 2.6–5.5%；空间协方差误差从约 0.11 降到 0.074（f0）/0.057（f1），幅值和时滞改善更小。这说明重构/读出地板**存在但不是全部**；D1 是代理轨迹诊断，不能把它当成真实 H 的误差分解。

## D2：只换初态

**因果 2 s 同化**只把起点状态换成过去 context 的 2 s EWMA；A/H/Q 和 rollout 种子不变。**非因果回推**用 `o..o+4` 的 context 和固定 A 做 ridge 回推，丢弃前 4 帧，只在与基线相同的 +2.0 s 后窗口评分；明确不可上线。

64 槽路径能量改善（因果 / 非因果回推）：

| 鱼 | 臂 | 因果 2 s 同化 | 非因果回推（+2 s 后） |
| --- | --- | ---: | ---: |
| `5112020_f0_ok` | diagonal OU | +1.40% | -0.19% |
| `5112020_f0_ok` | slow_fast | +0.38% | +0.67% |
| `5112020_f0_ok` | slow_fast + white | +0.36% | +0.64% |
| `5112020_f0_ok` | slow_fast + colored | +0.38% | +0.66% |
| `5112020_f1_ok` | diagonal OU | +0.09% | +1.19% |
| `5112020_f1_ok` | slow_fast | +0.56% | +0.48% |
| `5112020_f1_ok` | slow_fast + white | +0.53% | +0.47% |
| `5112020_f1_ok` | slow_fast + colored | +0.57% | +0.48% |

32 槽同样很小：slow_fast 因果约 0.5%，回推约 0.2–0.4%；diagonal 因果约 0.2–1.6%，回推约 -0.2% 到 +1.2%。**初态单独不能解释 PG2 的失败**；回推方向在 diagonal 的两鱼/两预算间不一致，属混合证据。

## D3：逐帧 prior context reset（不是 A 替换）

D3 固定 A/H/Q，每一目标帧把 prior 均值设为 context 推导的上一帧状态，再走一步模型 Q 和测量噪声；这是**逐帧 context reset**，使用未来 context，非因果、不可上线。它不是真实 A 的替换，也不把 context 图表变化当成 process innovation。

64 槽路径能量改善：

| 鱼 | 臂 | 逐帧 reset |
| --- | --- | ---: |
| `5112020_f0_ok` | diagonal OU | +11.69% |
| `5112020_f0_ok` | slow_fast | +3.64% |
| `5112020_f0_ok` | slow_fast + white | +2.57% |
| `5112020_f0_ok` | slow_fast + colored | +3.48% |
| `5112020_f1_ok` | diagonal OU | +8.24% |
| `5112020_f1_ok` | slow_fast | +6.55% |
| `5112020_f1_ok` | slow_fast + white | +6.70% |
| `5112020_f1_ok` | slow_fast + colored | +6.55% |

32 槽 slow_fast 约 3.8–4.1%，diagonal 约 6.2–11.5%。逐帧 reset 的收益明显大于仅换初态，说明开环累积/传播有贡献；但它每帧都注入未来 context，**不能据此断定 A 失配**。

**probe 空间确定性均值的精确分解**（slow_fast，64 槽；MSE = propagation + reconstruction + cross）：

| 鱼 | MSE | propagation | reconstruction | cross |
| --- | ---: | ---: | ---: | ---: |
| `5112020_f0_ok` | 0.6928 | 0.2078 | 0.5971 | -0.1121 |
| `5112020_f1_ok` | 0.5543 | 0.1162 | 0.4580 | -0.0199 |

交叉项单独报告，**不能把三项当可加误差份额或独立原因**；最大恒等式缺陷 ≤ `8.3e-17`。realized innovation 的 `cov_max_abs_vs_Q` 在 64 槽 slow_fast 为 `0.221`（f0）和 `0.261`（f1），Q 的最大绝对项约 `0.486`；它包含 context 重构误差，**不是** fitted process innovation，不能拿来单独指责 Q。

## D4：训练前缀 proxy innovation 的联合重采样

D4 只从训练前缀的内部拟合状态构造 `e_t = z_{t+1} - A z_t`，保持初态、A/H/Q、测量噪声和 slot 数不变。pool 先做精确 Q 匹配：64 槽最大协方差缺陷约 `4.7e-13` 到 `4.9e-13`，均值缺陷约 `1e-16`。有限 ensemble 的协方差偏差在 `0.06–0.18` 之间，仅报告，不设门。

**64 槽相对 Gaussian 的改善（括号为 path_es / temporal_cov；正数表示更好）：**

| 鱼 | 臂 | 联合行打散 | 联合行顺序块（9 帧） |
| --- | --- | ---: | ---: |
| `5112020_f0_ok` | diagonal OU | -0.03% / +0.16% | -1.59% / -2.31% |
| `5112020_f0_ok` | slow_fast | +0.45% / -0.21% | -1.17% / -10.14% |
| `5112020_f0_ok` | slow_fast + colored | +0.43% / -0.18% | -1.18% / -10.08% |
| `5112020_f1_ok` | diagonal OU | -0.09% / -1.40% | +0.22% / -11.53% |
| `5112020_f1_ok` | slow_fast | +0.36% / -0.22% | +0.07% / -28.06% |
| `5112020_f1_ok` | slow_fast + colored | +0.36% / -0.21% | +0.10% / -27.94% |

在 64 槽，没有任何被测创新采样方案在两鱼同一臂上均达到 1% 的路径能量改善。32 槽打散在 slow_fast 有约 1.4–2.5% path_es 改善，但 64 槽不成立，且 temporal_cov 方向不稳，因此只记敏感性，不晋升。180 s 平稳诊断（仅 diagonal/slow_fast，64 槽）也混合：f0 的打散/顺序均变差；f1 的 diagonal 打散/顺序 path_es 略好，slow_fast 打散 path_es 略好但顺序 path_es 变差；两鱼的顺序块 temporal_cov 都大幅变差。没有稳健长期优势。

**读法：** 在 $Q$ 的一、二阶矩匹配后，本次两种代理创新重采样都未在 64 槽两鱼上稳定改善生成误差。不支持把创新分布形状定为本次失败的主因，也不证明真实系统的创新是高斯的。

## 归因边界

- D1 的改善小且非因果；它只说明 context/读出地板存在，不能把剩余误差都归给动力学。
- D2 的因果初态改善很小；回推在 diagonal 上方向不一致，初态不是可分离的唯一原因。
- D3 的逐帧 reset 有中等收益，但每帧使用未来 context，且 realized innovation 不是 process innovation；不能据此声称 A 失配。
- D4 没有稳定信号；不据此晋升非高斯创新，也不排除其他创新机制。
- 因此最终结论是**混合证据、无唯一根因**；不强行下“A 错”“H 错”或“初态错”的单因结论。

## 复现与独立复算

最终结果的 `parity.pass = true`，全部 baseline 逐窗指标和均值与冻结 `pg2_v1_results.json` 的最大绝对差为 **0**。归档测试独立从结果的 per-window 数值重算均值、核对原始 PG2 门禁、检查 D4 Q 匹配和 D3 分解恒等式，并断言无晋升、无新增 slot；最终 **9 passed**。
集成复核同时运行 `test_magi_hg_pg2_d.py` 和 `test_magi_hg_pg2.py`，共 **16 项通过**。独立逐项比较原账本与新账本的 3,200 个逐窗/均值标量，最大绝对差为 0；另核对两条开发鱼的探针、起点和 MSE 分解。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q --import-mode=importlib tests/test_magi_hg_pg2_d.py
uv run --offline --no-project --python 3.12.16 \
  --with numpy==2.4.6 --with scipy==1.17.1 --with h5py==3.16.0 \
  --with hdf5plugin==7.1.0 \
  python -m experiments.zebrafish_v2_round.pg2_d_diagnostics \
  --cache "$HOME/Library/Caches/magi-zebrafish-crossfish/palieri-10281421"
```

复跑会被 runner 拒绝：`results/magi_hg/pg2_d_v1_results.json` 已由最终锁定运行写入，不能覆盖。原始 PG2 结果只读用于逐窗数值复核，未修改；Blind-6、`salt`、`taxis` 和原 v2 封存制品未读取、重跑或修改。
