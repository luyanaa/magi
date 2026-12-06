# D9-pre：Hierarchical Multi-animal Digital Twin 概率契约报告

> **范围与定位**：`D9-pre` 在 [`decoder/hierarchical_twin.py`](../../decoder/hierarchical_twin.py) 中形式化并验证层级多动物数字孪生架构 `HierarchicalMultiAnimalTwin`，将 `D7` 的群体等变先验 `PopulationPriorBundle`（`MultiAnimalChartAtlas` + `SharedMacroDynamicsPrior`）与 `D8` 的高斯信念状态接口 `MAGIDDigitalTwin` / `BeliefState` 统一为显式混合信念状态 $b_{i,t}(X, \theta_i)$。运行脚本 [`d9_pre_hierarchical_contract.py`](./d9_pre_hierarchical_contract.py)（纯合成多动物世界，严格隔离全部 `Dev-41`、`136` 条外部记录与 `93` 条未触碰 `b3=0` 群体），耗时 `1.52s`，结果文件 [`d9_pre_hierarchical_contract_results.json`](./d9_pre_hierarchical_contract_results.json)。

---

## 1. 层级状态空间模型与在线信念契约

在离散收缩网格 $\lambda \in \Lambda = \{0, 4, 25, 100, \infty\}$ 上，每个个体拥有可序列化信念状态 [`HierarchicalBeliefState`](../../decoder/hierarchical_twin.py#L61-L130)：
- 群体先验打包 [`PopulationPriorBundle`](../../decoder/hierarchical_twin.py#L49-L57)：包含规范 $O(d)$ 图册 `atlas`、对齐共享宏动力学先验 `dynamics_prior`，以及后续 `D9.2` 可选接入的 `cov_prior_9d` 与共形分位先验 `conformal_q90_prior`；
- 联合后验因子化：$b_{i,t}(X, \theta_i) = \sum_{k=1}^K w_{i,t}^{(k)}\, \delta_{\lambda_k} \otimes b_{i,t}^{(k)}(X)$，其中 `lambda_weights` 满足单纯形约束，[`predict_block`](../../decoder/hierarchical_twin.py#L238-L280) 按**全方差公式（Law of Total Variance）**精确分解输出方差：
  $$\operatorname{Var}(Y_t) = \underbrace{\sum_k w_k \sigma_{t,k}^2}_{\text{aleatoric}} + \underbrace{\sum_k w_k (\mu_{t,k} - \bar\mu_t)^2}_{\text{epistemic}_\lambda};$$
- [`assimilate_block`](../../decoder/hierarchical_twin.py#L282-L348) 在有观测块到达时，通过精确 Kalman 对数边际似然在线更新 `lambda_weights`，并在 `y_obs_block=None` 时保持参数后验与 `n_assimilated_blocks` 严格不变；
- [`simulate`](../../decoder/hierarchical_twin.py#L350-L445) 按样本绑定并冻结 `lambda_indices` 与 `epistemic_ens_indices`，保证多段滚动串联与单次长滚动**比特级精确半群一致性**。

---

## 2. 六项数学与概率契约验证结果（`6/6` 全通过）

| 门禁 | 实测指标 | 阈值 / 判据 | 状态 |
| --- | --- | --- | :---: |
| `serialization_and_schema_roundtrip` | `max_roundtrip_err = 0.0` | `< 1e-12` | **PASS** |
| `zero_observation_invariance` | `max_zero_obs_lambda_diff = 0.0` | `== 0.0` | **PASS** |
| `semigroup_segmented_bit_exact` | `max_semigroup_diff = 0.0` | `== 0.0` | **PASS** |
| `law_of_total_variance_matches_mc` | `mean_ltv_mc_rel_err = 0.0257`（`0.025721` vs $M=1024$ MC，`substep_bridge=False`） | `< 0.15` | **PASS** |
| `od_gauge_equivariance` | `max_od_equiv_diff = 4.44e-16`（对目标 PCA 图表施加随机正交旋转 $Q \in O(3)$） | `< 1e-10` | **PASS** |
| `posterior_lambda_separates_matched_vs_shifted` | `matched_prior_mass_ge25_mean = 0.9746` vs `shifted_prior_mass_ge25_mean = 0.8747`（`matched_high_lambda_mass = 0.9113`, `shifted_low_lambda_mass = 0.1253`） | `matched > shifted` 且 `matched > 0.40` | **PASS** |

---

## 3. 实现说明与对 `Batch D2` 的含义

1. **单位尺度一致性校验**：首轮对比中发现当训练群体直接使用未标准化的潜变量尺度而测试个体经过 `CausalPCAChart.project_std` 标准化时，两者过程方差量级相差约 10 倍，导致即使匹配群体也被先验拒绝；将训练群体统一经过 `CausalPCAChart` 标准化投影（与 `Toyoshima` / 真实数据流水线一致）后，`matched` 个体在 15 块同化后的强收缩后验质量 `matched_high_lambda_mass` 升至 **`0.9113`**（`prior_mass(>=25) = 0.9746`）。
2. **`substep_bridge` 解析匹配契约**：与 `D8.0` 契约一致，`predict_block` 使用无桥随机噪声的弦线性子步传播，故总方差公式与 `simulate(..., substep_bridge=False)` 严格对齐至 **`2.57%`** 相对误差。
3. **单元测试保障**：[`tests/test_d9_pre_d8_6_d7_3_d1.py`](../../tests/test_d9_pre_d8_6_d7_3_d1.py) 覆盖序列化往返、零观测不变性、总方差恒等分解、半群比特精确性、在线贝叶斯权重迁移与 $O(3)$ 规范等变性。
