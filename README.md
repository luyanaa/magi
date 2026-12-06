# brain_moe_pinn (MAGI-D)

**MAGI-D: Decoder-Centric Coarse-Grained Stochastic Neural Realization**

`brain_moe_pinn` 已由第一阶段的 Encoder-centric 预测框架正式演进至第二阶段 **`MAGI-D`（以 Decoder 与自主生成实现为中心的多尺度神经动力学模型）**。

> **核心设计总纲与阶段 II 路线图**：请参阅 [**`docs/MAGI_D_ARCHITECTURE_AND_ROADMAP.zh-CN.md`**](docs/MAGI_D_ARCHITECTURE_AND_ROADMAP.zh-CN.md)。

---

## 研究阶段与权威技术报告索引

| 阶段 | 核心问题 | 状态 | 权威文档 |
|---|---|---|---|
| **Phase I（I–III）** | `H6 → C0–C16`：跨 131 条 *C. elegans* 记录的慢快分解、因果双门控、在线 TTT 与子空间对照 | 已定稿 | [STAGE_I_TO_III_FINAL_TECHNICAL_REPORT.zh-CN.md](experiments/toyoshima_rollout_h6_round/STAGE_I_TO_III_FINAL_TECHNICAL_REPORT.zh-CN.md) |
| **Phase I（IV）** | `C17–C21b`：纯线性闭式骨干、成熟残差 `Bias6H`、低秩非线性阴性定论、因果 9D 校准与零样本目标光遗传驱动 | 已定稿 | [STAGE_IV_FINAL_TECHNICAL_REPORT.zh-CN.md](experiments/toyoshima_rollout_h6_round/STAGE_IV_FINAL_TECHNICAL_REPORT.zh-CN.md) |
| **Phase I（审计/迁移）** | `C22` 目标验证与概率门审计；`C23` $O(3)$ 等变跨记录探索与 SVD 秩审计 | 已完成（`C24/C0.3/C0.4` 保持 `HOLD`） | [C22](experiments/toyoshima_rollout_h6_round/C22_TARGET_VALIDATION_AUDIT_RESULTS.zh-CN.md) / [C23](experiments/toyoshima_rollout_h6_round/C23_RECORD_TRANSFER_RESULTS.zh-CN.md) / [C23 SVD](experiments/toyoshima_rollout_h6_round/C23_SVD_AUDIT.zh-CN.md) |
| **Phase II（`D1`）** | `41/41` 记录 Real-State Whole-Brain Decoder Oracle Bake-off（确立 `StatefulCalcium` 增益与正交慢漂移主瓶颈） | **已完成** | [D1_DESIGN](experiments/decoder_realization_round/D1_DESIGN.zh-CN.md) / [D1_RESULTS](experiments/decoder_realization_round/D1_RESULTS.zh-CN.md) |
| **Phase II（`D0-pre / D0`）** | `glowing-journey` SVI `c4_ep8` 谱审计 + `H/off` / `H/on` 自发/诱发探针；双轨合成基准 | **已完成（v2：8/14 门禁）** | [D0_PRE_STABILITY_AUDIT](experiments/decoder_realization_round/D0_PRE_STABILITY_AUDIT.zh-CN.md) / [D0_DESIGN](experiments/decoder_realization_round/D0_DESIGN.zh-CN.md) / [D0_RESULTS](experiments/decoder_realization_round/D0_RESULTS.zh-CN.md) |
| **Phase II（`D2`）** | `o⊥` 正交慢锚 + AR(1) 耦合残差；区分 1 步滤波与 `W_46` 6H 开环（`Venkat R2=-2.41→+0.59`）；严格 pre-test C22 校验（阴性） | **已完成（v2 纠偏）；`D2-A` 选定** | [D2_DESIGN](experiments/decoder_realization_round/D2_DESIGN.zh-CN.md) / [D2_RESULTS](experiments/decoder_realization_round/D2_RESULTS.zh-CN.md) |
| **Phase II（`D3`）** | 功能图算子解码器：直接靶核 + 解剖约束有向/共享传播核；合成 1-hop MSE `-31.0%`，`RawRandi_top26` `24/26` 提升 | **已完成（7/8 门禁）；`D3-A/C1(sim)/B(real)`** | [D3_DESIGN](experiments/decoder_realization_round/D3_DESIGN.zh-CN.md) / [D3_RESULTS](experiments/decoder_realization_round/D3_RESULTS.zh-CN.md) |
| **Phase II（`D4`）** | 贝叶斯功能蒸馏：$M=8$ 轨迹冻结集成（**26.69x** 加速）；零样本 1-hop 胜全部负对照，真实 `RawRandi_top26` `80.8%` 胜平，跨协议零负迁移 | **已完成（10/12 门禁）；`D4-B/R3/X2` 选定** | [D4_DESIGN](experiments/decoder_realization_round/D4_DESIGN.zh-CN.md) / [D4_RESULTS](experiments/decoder_realization_round/D4_RESULTS.zh-CN.md) |
| **Phase II（`D5`）** | 零观测 `Simulate` 自主随机慢快生成元 + 自适应 `o⊥` 慢锚；合成 60s/180s 全通过，41/41 自由运行稳定无塌缩 | **已完成（17/21 门禁）；`D5-B` 选定** | [D5_DESIGN](experiments/decoder_realization_round/D5_DESIGN.zh-CN.md) / [D5_RESULTS](experiments/decoder_realization_round/D5_RESULTS.zh-CN.md) |
| **Phase II（Batch 1）** | Consolidation 巩固轮 `D5.1/D5.2/D4.1/D4.2`：强随机基线与路径校准、`20.9×` 蒸馏方差恢复（`0.78×–1.57×`）与同底座 `SVI` 消融 | **已完成（`v2` 起点对齐刷新）** | [CONSOLIDATION_BATCH1_RESULTS](experiments/decoder_realization_round/CONSOLIDATION_BATCH1_RESULTS.zh-CN.md) |
| **Phase II（Batch 2）** | `D5.3` 六方程统一生成器 `IntegratedMAGIDGenerator`：自发/诱发双模态兼容、正交方差无漏算与 `26/26` 脉冲 180s 稳定性 | **已完成（`8/10` 门禁）** | [CONSOLIDATION_BATCH2_D5_3_RESULTS](experiments/decoder_realization_round/CONSOLIDATION_BATCH2_D5_3_RESULTS.zh-CN.md) |
| **Phase II（Batch 3）** | `D5.4`：三折 × 三种子的独立复现；`D6-pre`：完整状态条件下的历史增量裁决 | `D5.4` 6/8，保留 `D5-B`；`D6-pre` `NO_GO`，终止本轮 D6 | [冻结协议](experiments/decoder_realization_round/CONSOLIDATION_BATCH3_PROTOCOL.zh-CN.md) / [D5.4 结果](experiments/decoder_realization_round/D5_4_RESULTS.zh-CN.md) / [D6-pre 裁决](experiments/decoder_realization_round/D6_PRE_RESULTS.zh-CN.md) |

---

## 代码结构（`MAGI-D` 精简核心）

旧版人类 EEG/fMRI 模态中心解码器（`decoder/modality_decoder.py`、`decoder/kda_decoder.py`）已移除；新 `decoder/` 包实现显式状态传递与严格因果接口：

* [`decoder/state.py`](decoder/state.py)：显式生成 Markov 状态 `RealizationState(s, s_prev, o, h, r, o_perp, kda_mem)` 与精确 Woodbury + AR(1) 观测分布 `ObservationDistribution`。
* [`decoder/chart.py`](decoder/chart.py)：仅拟合训练前缀的 $O(d)$ 等变白化坐标图表 `CausalPCAChart` 与严格零前视 `CausalHuberDecomposer`。
* [`decoder/macro_dynamics.py`](decoder/macro_dynamics.py)：第一阶段收敛的确定性双路慢快 `VAR(2)` 骨干 `SlowFastLinearMacro` 与区分 target/origin 滞后子空间的 `EquivariantTargetOptoKernel`。
* [`decoder/dynamical_decoder.py`](decoder/dynamical_decoder.py)：`D1-A..E` 全脑观测解码器（`PCAInverseDecoder`、`RidgeLinearDecoder`、`IndependentGaussianDecoder`、`LowRankColoredDecoder`、及显式维护钙报告状态 $r_t$ 的 `StatefulCalciumDecoder`）。
* [`decoder/orthogonal_anchor.py`](decoder/orthogonal_anchor.py)：`D2` 因果正交补慢锚 `CausalOrthogonalAnchor`；支持滞后一步预测、严格因果更新与 OU/持久化自主预测。
* [`decoder/colored_residual.py`](decoder/colored_residual.py)：AR(1) + 低秩空间耦合有色残差 `CoupledFactorResidual` 与 Woodbury/Kalman 精确似然 `FactorStateSpaceDistribution`。
* [`decoder/d2_decoders.py`](decoder/d2_decoders.py)：`OrthogonalStatefulDecoder`（D2-A，选定）、`OrthogonalCoupledDecoder`（D2-B）、`CoupledNoAnchorDecoder`（消融）。
* [`decoder/c22_event_calibration.py`](decoder/c22_event_calibration.py)：`D2` 事件异方差尺度 `EventHeteroscedasticScale` 与 C22 成熟残差/覆盖工具。
* [`decoder/functional_graph.py`](decoder/functional_graph.py)：`D3` 解剖连接组载入、多跳传播核基与 `FunctionalGraphDecoder`（支持 `Intact / Disjoint / DegreeMatched / DataDriven` 对照）。
* [`decoder/bayesian_distillation.py`](decoder/bayesian_distillation.py)：`D4` 纯功能蒸馏集成 `DistilledFunctionalEnsemble`、轨迹冻结贝叶斯 MAP 解码器 `BayesianFunctionalGraphDecoder` 与跨协议耦合门控 `CrossProtocolCouplingAdapter`。
* [`decoder/autonomous_realization.py`](decoder/autonomous_realization.py)：`D5` 零观测 `Simulate` 模式自主慢快随机生成元 `StochasticSlowFastMacro`、自适应慢锚 `AdaptiveOrthogonalAnchor` 与 `AutonomousRealizationGenerator`。
* [`decoder/stochastic_baselines.py`](decoder/stochastic_baselines.py)：`D5.1/D5.2` 强随机对照组（`StochPersist`、`StochPCAVAR2`、`DynamicFactorModel`）与多步联合路径/变差/9D 马氏校准评估。
* [`decoder/integrated_magi_d.py`](decoder/integrated_magi_d.py)：`D5.3` 六方程联合自发+诱发统一生成器 `IntegratedMAGIDGenerator`。
* [`decoder/assimilation.py`](decoder/assimilation.py)：与核心生成步分离的可选因果在线同化层 `CausalAssimilationAdapter`（`PlainEWMA` / `Bias6H` / `OnlineScale` + `C22` 事件风险尺度，自主仿真模式下旁路）。
* [`experiments/decoder_realization_round/`](experiments/decoder_realization_round/D1_RESULTS.zh-CN.md)：Phase II `D0–D8` 预注册实验卡片与执行脚本。

---

## 快速验证与复现命令

### 1. 运行核心单元测试（`MAGI-D` Decoder + *C. elegans* 管线）
```sh
.venv/bin/python -m pytest -q --import-mode=importlib \
  tests/test_batch3_data_contract.py \
  tests/test_batch3_history.py \
  tests/test_consolidation_batch3.py \
  tests/test_d5_path_scoring.py \
  tests/test_consolidation_batch1.py \
  tests/test_consolidation_batch2_d5_3.py \
  tests/test_magi_d_decoder.py \
  tests/test_magi_d_d2.py \
  tests/test_magi_d_d3.py \
  tests/test_magi_d_d4.py \
  tests/test_magi_d_d5.py \
  tests/test_magi_d_d0_world.py \
  tests/test_celegans_pipeline.py \
  tests/test_signal_reconstruction.py \
  tests/test_stochastic_kda_integration.py
```

### 2. 复现 `D1` 全脑 Decoder Oracle Bake-off（41 条记录）
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u experiments/decoder_realization_round/d1_real_state_decoder_oracle.py
```

### 3. 复现 `D2` 正交慢锚 + 空间耦合残差（41 条记录）
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u experiments/decoder_realization_round/d2_orthogonal_coupled_residual.py
.venv/bin/python experiments/decoder_realization_round/d2_c22_event_check.py --capture
.venv/bin/python experiments/decoder_realization_round/d2_c22_event_check.py
```

### 4. 复现 `D0` 双轨合成基准
```sh
.venv/bin/python experiments/decoder_realization_round/d0_spontaneous_world.py
../glowing-journey/.venv/bin/python experiments/decoder_realization_round/d0_evoked_world.py --draws 8 --T 600
.venv/bin/python experiments/decoder_realization_round/d0_benchmark.py
```

### 5. 复现 `D0-pre` SVI 谱与长程自发/诱发稳定性探针
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ../glowing-journey/.venv/bin/python -u experiments/decoder_realization_round/d0_pre_svi_stability_probe.py
```

### 6. 复现 `D3` 功能图算子与 `D5` 自主慢快生成闭环
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u experiments/decoder_realization_round/d5_autonomous_realization.py

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u experiments/decoder_realization_round/d3_functional_graph_decoder.py --track all
```

### 7. 复现 `D4` 贝叶斯功能蒸馏（Teacher / Sim / Real-Same / Real-Cross / Merge）
```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ../glowing-journey/.venv/bin/python -u experiments/decoder_realization_round/d4_bayesian_distillation.py --track teacher
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u experiments/decoder_realization_round/d4_bayesian_distillation.py --track sim
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u experiments/decoder_realization_round/d4_bayesian_distillation.py --track real_same
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u experiments/decoder_realization_round/d4_bayesian_distillation.py --track real_cross
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u experiments/decoder_realization_round/d4_bayesian_distillation.py --track merge
```
