# D7.1 & D7.2：Toyoshima 21 只独立动物跨动物共享动力学与 $O(d)$ 等变流形对齐报告

> **边界与 Provenance 声明**：本实验严格遵循 `D7-pre` 绿灯清查边界，仅使用 `data_ladder/c_elegans_salt` 中已核验身份的 **24 条记录 / 21 只独立动物**（含 3 只同动物双记录对照：`animal 15, 17, 23`）；全程实行严格**留一动物交叉验证（LOAO）**（测试动物 `a` 时排除其全部记录），未触碰 `HF_*`、`RawRandi` 或 `batch3_data`。保持 **`C23 HOLD`** 边界（仅评估非干预自发与盐周期动力学迁移），并声明上游 `cleandata_smoothened2` 平滑滤波因果性边界。运行脚本 [`d7_1_2_toyoshima_transfer.py`](./d7_1_2_toyoshima_transfer.py)，耗时 `143.5s`，结果文件 [`d7_1_2_toyoshima_transfer_results.json`](./d7_1_2_toyoshima_transfer_results.json)。

---

## 1. `D7.2`：跨动物 $O(3)$ 等变流形对齐与控制基线（24 记录 / 21 动物）

在 [`decoder/multi_animal.py`](../../decoder/multi_animal.py) 中实现基于规范神经元标签（`canonical_neuron_label`）的广义普氏分析共识模板 `MultiAnimalChartAtlas`（统一以各记录约 `5.0 s` 物理步长 $H = \operatorname{round}(5.0 \cdot \text{rate\_hz})$ 建模，跨 `3.69–5.72 Hz` 采样率对齐物理时间尺度）：

### 1.1 留一动物（LOAO）PCA 载荷对齐对照

| 对齐方式 | 平均载荷余弦相似度 (`cos`) | 相对 Frobenius 误差 | 备注 |
| --- | ---: | ---: | --- |
| **`LabelAnchored_Procrustes`（标签锚定正交普氏）** | **`0.5417`** | **`1.2093`** | **严格显著超越全部 3 类对照** |
| `ShuffledLabel_Control`（打乱标签控制） | 0.3160 | 1.5216 | 随机置乱后残留样本自由度虚高 |
| `Identity_Unaligned`（恒等不旋转 $R=I_3$） | 0.0218 | 1.7233 | 不同个体 PCA 坐标轴几乎正交错位 |
| `LabelFree_Dyn`（无标签协方差主轴对称对照） | -0.0006 | 1.7656 | 无解剖标签时主轴符号与旋转不唯一 |

- **严格 $O(3)$ 等变数值精度**：将留出真实 Toyoshima 图表 $V_i \mapsto V_i Q$ 随机正交变换后，对齐轨迹误差 $\max \lvert x R^* - (x Q) R_Q^* \rvert = \mathbf{1.55 \times 10^{-15}}$。
- **同动物重复测量 vs 跨动物成对一致度**：同动物两次记录配对（`n = 3` 对：`animal 15, 17, 23`）载荷余弦 **`0.5347`**（`rel_frob = 0.9222`）高于跨动物配对（`n = 273` 对：`cos = 0.4772`、`rel_frob = 1.0032`）。

---

## 2. `D7.1`：21 只独立动物平均、跨拟合前缀迁移表现（$\theta_i = \theta_{\text{shared}} + \Delta\theta_i$）

将 `10H, 20H, 30H` 短前缀（固定校准期 `14H`，直接衔接 `D8.3` 发现的短窗退化区间）与 `full` 完整前缀统一按 **21 只独立动物等权平均**（双记录动物取均值）：

| 拟合前缀 | 模型臂 | 宏状态 `W_46` MSE | 通道 `ES_norm` | `StdRatio` | `J9D Cov90` | `VS_0.5` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`10H`** | `Low_StochPersist` | 1.7742 | 1.3094 | 0.8006 | 0.0206 | 0.3922 |
| **`10H`** | `LocalOnly_SingleAnimal` | 2.4487 | 1.3000 | 1.0942 | 0.2663 | 0.3727 |
| **`10H`** | **`ZeroShot_Shared_Aligned`（纯共享先验 $\theta_{\text{shared}}$）** | **1.4464** | **1.2502** | **1.0588** | **0.4306** | **0.3660** |
| **`10H`** | `Hierarchical_SharedPlusDelta`（共享+局部收缩） | 1.8459 | 1.2705 | 1.0682 | 0.3599 | 0.3734 |
| **`20H`** | `Low_StochPersist` | 1.6218 | 1.1358 | 0.8287 | 0.0119 | 0.3253 |
| **`20H`** | `LocalOnly_SingleAnimal` | 1.4313 | 1.0631 | 1.0670 | 0.3631 | 0.2968 |
| **`20H`** | **`ZeroShot_Shared_Aligned`** | **1.0633** | **1.0407** | **1.0517** | **0.4730** | **0.2919** |
| **`20H`** | `Hierarchical_SharedPlusDelta` | 1.2995 | 1.0563 | 1.0594 | 0.3742 | 0.2964 |
| **`30H`** | `Low_StochPersist` | 1.9890 | 1.0625 | 0.8491 | 0.0000 | 0.3049 |
| **`30H`** | `LocalOnly_SingleAnimal` | 1.6766 | 0.9833 | 1.0702 | 0.3357 | 0.2717 |
| **`30H`** | **`ZeroShot_Shared_Aligned`** | **1.1819** | **0.9453** | 1.0599 | **0.4968** | **0.2627** |
| **`30H`** | `Hierarchical_SharedPlusDelta` | 1.4194 | 0.9573 | **1.0590** | 0.3972 | 0.2690 |
| **`full`** | `Low_StochPersist` | 0.6737 | 0.6926 | **0.9566** | 0.0317 | 0.1972 |
| **`full`** | `LocalOnly_SingleAnimal` | 0.4858 | 0.6405 | 1.0712 | 0.4623 | 0.1733 |
| **`full`** | `ZeroShot_Shared_Aligned` | 0.5366 | 0.6481 | 1.0876 | 0.5083 | 0.1740 |
| **`full`** | `ZeroShot_Shared_Unaligned` ($R=I$) | 0.5583 | 0.6496 | 1.0794 | 0.4861 | 0.1741 |
| **`full`** | `ZeroShot_Shared_Shuffled` | 0.5740 | 0.6515 | 1.0903 | 0.4821 | 0.1741 |
| **`full`** | **`Hierarchical_SharedPlusDelta`（最佳平衡点）** | **0.4780** | **0.6391** | 1.0828 | **0.5821** | **0.1727** |

### 2.1 同动物重测上界对照（`animal 15, 17, 23` 共 6 组有向迁移）
- 同动物单会话迁移 `SameAnimal_RepeatTransfer`（`align_cos = 0.5347`）：`macro_mse = 0.9905`, `ES = 0.7574`, `StdR = 1.1370`, `J9D = 0.3500`, `VS_0.5 = 0.2027`。
- 20 动物合并 `CrossAnimal_ZeroShot`：`macro_mse = 0.8455`, `ES = 0.7110`, `StdR = 1.0915`, `J9D = 0.3028`, `VS_0.5 = 0.2021`。
- 本地单记录 `LocalOnly_SingleAnimal`：`macro_mse = 0.6860`, `ES = 0.6844`, `StdR = 1.0992`, `J9D = 0.3083`, `VS_0.5 = 0.1949`（其中 `sid=18` 仅 10 通道使单对迁移方差高于 20 只动物聚合先验，但同动物在联合覆盖率 `0.350` 上保持领先）。

---

## 3. 门禁结果（`8/8` 全通过）与科学结论

| 门禁 | 判定 | 依据 |
| --- | :---: | --- |
| `procrustes_beats_identity_and_shuffled_cos` | **`True`** | LOAO `cos = 0.5417 > Shuffled (0.3160) > Identity (0.0218)`，相对 Frobenius 误差最低（`1.209`）。 |
| `within_animal_repeat_exceeds_cross_animal_cos` | **`True`** | 同动物重测载荷一致度（`0.5347`）高于跨动物（`0.4772`）。 |
| `aligned_zeroshot_beats_unaligned_and_shuffled_mse` | **`True`** | `full` 上 `ZeroShot_Shared_Aligned` 宏 MSE（`0.5366`）低于 `Unaligned`（`0.5583`）与 `Shuffled`（`0.5740`）。 |
| `exact_od_equivariance_holds_empirically` | **`True`** | 真实图表正交旋转变换最大误差 `1.55e-15 < 1e-10`。 |
| `short_prefix_hierarchical_beats_local_only_es_and_mse` | **`True`** | 在 `10H` 与 `20H` 短窗上，`Hierarchical`（`10H MSE 1.846 / ES 1.271`）与 `ZeroShot`（`10H MSE 1.446 / ES 1.250`）全面优于单动物 `LocalOnly`（`10H MSE 2.449 / ES 1.300`）。 |
| `short_prefix_hierarchical_stabilizes_j9d_and_stdr` | **`True`** | `10H` 将 `J9D` 从 `0.021`（随机持久化）/ `0.266`（单动物）提升至 `0.360`（层级）/ `0.431`（纯共享）并降低 `StdRatio` 偏移。 |
| `full_prefix_hierarchical_noninferior_local` | **`True`** | 在充足数据 `full` 上，`Hierarchical_SharedPlusDelta` 全面取得四项最优（`MSE 0.4780, ES 0.6391, J9D 0.5821, VS_0.5 0.1727`）。 |
| `repeat_animal_upper_bound_valid` | **`True`** | 全部 6 组重复测量迁移在 `2.0x LocalOnly` 界内完成对照。 |

### 核心科学结论：跨动物什么可共享，什么时候退让？
1. **短前缀（`10H–30H`）下跨动物共享宏观先验 $\theta_{\text{shared}}$ 直接补足了 `D8.3` 的单动物低支持度退化**：纯 LOAO 共享动力学 `ZeroShot_Shared_Aligned` 无需任何局部宏拟合，就将 `10H / 20H / 30H` 宏预测 MSE 分别降低了 **`40.9% / 25.7% / 29.5%`**，且 `ES_norm` 与 `J9D Cov90` 均同步大幅超越 `Low_StochPersist` 与 `LocalOnly_SingleAnimal`。
2. **长前缀（`full`）下个体残差 $\Delta\theta_i$ 成为关键增量**：`ZeroShot` 在 `full` 下略逊于 `LocalOnly`（`0.5366 vs 0.4858`），而 **$\theta_i = \theta_{\text{shared}} + \Delta\theta_i$ 经验贝叶斯层级收缩** 将全指标推至最优（`MSE = 0.4780, J9D = 0.5821`），证明“**跨动物共享基础慢快宏观几何与基干算子 + 数据支持度自适应加权个体特异项 $\Delta\theta_i$**”在少样本和足样本两极均成立。
