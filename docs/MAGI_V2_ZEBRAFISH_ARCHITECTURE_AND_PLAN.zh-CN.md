# MAGI v2 架构设计与斑马鱼扩展计划（`B0 + Z0–Z3`）

> **边界与继承原则**：
> 1. **MAGI v1 冻结保护**：[`docs/magi_v1_evidence/`](magi_v1_evidence/SHA256SUMS) 全部 17 份验证归档与 v1 核心模块绝对只读；`MAGI v2` 所有新增模块与实验产物均独立隔离在 `decoder/continuous_time_prior.py`、`experiments/zebrafish_v2_round/` 等新命名空间内。
> 2. **三阶段研究定位**：`v1`（线虫离线闭合）→ **`v2`（跨采样率连续时间、解剖图谱配准、传感器分离、全脑 `10^4–10^5` 细胞扩展）** → `v3`（硬件同步、sham 对照真实干预，当前仍维持 `C23 HOLD`）。

---

## 1. 先导科学底座：`B0` 物理时钟与 `Z0` 工程可行性审计

### 1.1 `B0` 四臂物理时钟实验关键结论（[B0 详细报告](../experiments/zebrafish_v2_round/B0_PHYSICAL_CLOCK_STUDY_RESULTS.zh-CN.md)）
1. **线虫主结论在不同时间尺度口径下高度稳健**：在 `Toyoshima` 24 条 / 21 动物严格 LOAO 上，统一供体 5s 物理步（`B0-B`）、因果 `4 Hz` 重采样（`B0-C`）及连续时间生成元（`B0-D1 / B0-D2`）在 `5H–30H` 短前缀上**全部保持对 `LocalOnly` 的显著少样本优势**（`5H` 最佳为 `B0-D2`：`1.3509` vs `1.8487`，`95% CI [+0.2245, +0.7939]`；`10H` 全臂 MSE 稳定在 `1.51–1.53` vs `2.4164`）。
2. **连续时间半群可精准桥梁化跨物种采样率差异**：在 `2.0–5.5 Hz -> 1.0938 Hz`（ZAPBench 帧率）跨频测试中，Van Loan 连续时间臂（`B0-D1/D2`）在混合步长 $(\Delta t_1=0.914\,\text{s},\;\Delta t_2=4.571\,\text{s})$ 下转移与协方差半群误差均 $< 5.4\times 10^{-12}$，且一阶生成元 `B0-D1` 将供体间参数离散度降低 **`74.7%`**（`0.1529 -> 0.0386`）。
3. **跨时间块 9D 协方差先验与时间轴口径正交成立**：全部四短前缀 × 五臂下，移除群体非对角时间块均使 9D NLL 显著恶化（95% CI 下界 `+0.75` 至 `+1.52 nats`），说明群体误差时间相关性结构可以直接泛化至斑马鱼不同采样率数据。

### 1.2 `Z0` 斑马鱼工程盘点与复杂度审计（[`z0_zebrafish_audit_results.json`](../experiments/zebrafish_v2_round/z0_zebrafish_audit_results.json)）
- **适配器现状**：[`data/zapbench.py`](../data/zapbench.py)（ZAPBench 71,721 细胞、7,879 体积、$\Delta t=0.914\,\text{s}$ / `1.0941 Hz`、26 维视觉刺激、9 条件划分与官方 `taxis` holdout）和 [`data/ingest_zebrafish.py`](../data/ingest_zebrafish.py) 已就位；配置 [`configs/species/zebrafish.json`](../configs/species/zebrafish.json) 已定义目标谱率 `1.0938 Hz` 与 `zebrafish_brain_regions` 图谱约束。
- **本地数据盘点**：核验 `../data_ladder/` 目前仅包含线虫队列（`c_elegans_salt/hf/randi/unified`），**`zebrafish_zapbench` 与 `zebrafish_crossrepo` 尚未下载落地**（`local_data_acquired = false`）。
- **核心体制约束（防混用红线）**：**ZAPBench 只有 `1` 条幼鱼（`n_animals = 1`）**，严禁将其跨刺激条件划分充当跨动物验证；多鱼验证必须单独依赖多幼鱼配准队列（Portugues-lab、`DANDI 000235–000238` 等）。
- **Woodbury vs 稠密 KF 量纲瓶颈**：

| 尺度场景 | 通道数 $C$ | 潜维 $d$ | 稠密 $C\times C$ 显存 | Woodbury 低秩显存 | 单步求逆加速比 | 稠密 `VAR(2)` 自由度 | 脑区稀疏+低秩自由度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MAGI v1 线虫基线 | `100` | `3` | `0.076 MB` | `0.002 MB` | `1,078.7x` | `21` | `21` |
| Z-Brain 脑区池化 | `294` | `16` | `0.660 MB` | `0.038 MB` | `320.2x` | `528` | `272` |
| 中尺度体素/抽样 | `1,024` | `32` | `8.000 MB` | `0.258 MB` | `993.0x` | `2,080` | `544` |
| 万细胞全脑抽样 | `10,000` | `32` | `762.94 MB` | `2.449 MB` | `97,344.7x` | `2,080` | `544` |
| **ZAPBench 全细胞分辨率** | **`71,721`** | **`32`** | **`39,244.86 MB`** | **`17.518 MB`** | **`5.02×10⁶x`** | `2,080` | **`544`** |

结论：`C = 71,721` 下稠密卡尔曼增益矩阵单份即接近 `39.2 GB` 且完全不可行；**Woodbury 信息形式低秩更新与脑区稀疏+低秩结构转移是 `Z1` 上线的前置硬条件**。

---

## 2. MAGI v2 斑马鱼四层核心架构设计

保留 v1 经过严格验证的数学核心（因果分解、生成/滤波一致性、$O(d)$ 等变传输、均值–协方差双门解耦），升级四个结构层：

1. **脑区–全局分层图表（Region-Global Hierarchical Chart）**
   - 第一级（物理可解释粗粒化）：按 Z-Brain / mapZebrain 294 脑区图谱将同脑区细胞因果归并至局域模态 $z^{(r)}_t \in \mathbb R^{d_r}$（或全局低维公共主轴 $z_{\text{glob},t}$），形成拼接宏观态 $z_t \in \mathbb R^d$（$d \sim 16\text{–}64$）。
   - 第二级（个体私有细胞算子）：第 $i$ 条鱼的每个细胞仅归属所属脑区负载块 $V_i^{(r)} \in \mathbb R^{C_{i,r} \times d_r}$，天然实现跨个体不同细胞数量 $C_i$ 的屏蔽对齐。
2. **结构稀疏 + 低秩连续时间宏观动力学（Structured CT-SDE + 推广 A1 稳定门）**
   - 继承 `B0-D1/D2` 物理时钟先验：$dz(t) = (F z(t) + B u(t) + c)\,dt + L\,dW_t$，但将生成元约束为**块稀疏解剖邻接 + 全局低秩耦合**（$F = D + F_{\text{atlas}} + U V^\top$），把有效自由度控制在 $\sim 272\text{–}544$（匹配单条件 `589–1,771` 帧长度上的 `D8.3` $\rho = N_{\text{eff}}/d_{\text{eff}}$ 门控），并执行 $(\rho(e^{F\Delta t}), G_L)$ 双稳定性门。
3. **显式核定位钙成像观测模型 + $O(C d^2)$ Woodbury 滤波同化**
   - ZAPBench 采用慢衰减核定位 `H2B-GCaMP7f`（时间常数与行为慢态混叠），必须将神经慢态 $o_t$ 与光学钙滤器 $c_t$ 显式分开：
     $$c_t = \gamma_{\text{sensor}} c_{t-1} + (1 - \gamma_{\text{sensor}})(V_i z_t + \tilde o_{i,t}), \qquad y_{i,t} = c_t + \epsilon^{\text{obs}}_{i,t},$$
   - 其中传感器衰减参数 $\gamma_{\text{sensor}}$ 与观测噪声对角阵 $R_i = \operatorname{diag}(r_{i,1},\dots,r_{i,C_i})$ 联合工作，同化更新全部通过**Woodbury 恒等式**仅对 $d \times d$（或 $2d \times 2d$）潜矩阵求逆完成，显存压缩 **`> 2,200x`**（`39.2 GB -> 17.5 MB`）。
4. **脑区锚定块级跨鱼先验 + v1 A1 独立双门解耦**
   - 用**脑区功能载荷块 Procrustes** 替代线虫单细胞命名（避免无标签本征轴对齐遭遇的 $A_2 = Q A_1 Q^\top$ 谱简并与符号不可识别问题）；
   - 严格沿用 v1 A1 确立的**均值门 $\perp$ 协方差门解耦**：当跨动物动力学均值无法正迁移时安全退化回局部/持久态基线，同时独立启用**跨动物多时域脑区协方差收缩与层级共形区域**。

---

## 3. 分步执行计划（`Z0 → Z1 → Z2 → Z3`）

| 阶段 | 范围与数据源 | 核心任务与必配匹配对照 | 放行门禁 |
| --- | --- | --- | --- |
| **`Z0`**（已完成基础设施审计） | [zapbench.py](../data/zapbench.py)、[ingest_zebrafish.py](../data/ingest_zebrafish.py)、[b0_physical_clock_study.py](../experiments/zebrafish_v2_round/b0_physical_clock_study.py) | ✅ 已完成 `B0` 物理时钟与 CT 半群对照、`Z0` 71k 内存/DOF 审计与数据盘点；下一步数据就绪前保持离线设计冻结 | **`Z0` 已完工** |
| **`Z1`**（单鱼全脑缩放与动力学闭合） | `ZAPBench`（8 训练条件，官方 `taxis` 保留；先以 Z-Brain 分箱/高方差子集起步，再打通全 `71,721` 细胞） | 实现 Woodbury 低秩 Kalman 同化、`H2B-GCaMP7f` 传感器–神经解耦层、以及 `Regional VAR + AdaptiveAnchor` / `DFM-KF + AdaptiveAnchor` 同锚匹配对照；执行半脑/脑区遮挡（如全视顶盖黑窗）与 `D8.6` NIS 一致性检查 | ① Woodbury 与稠密在 `C=294` 数值差 $< 10^{-9}$ 且 `71k` 单步内存 $< 100\,\text{MB}$；② `taxis` 保留条件显式分离钙核后预测/同化不劣化且闭环 NIS 稳定；③ 与同锚 DFM/VAR 给出实事求是的配对 CI（不隐瞒跨零项） |
| **`Z2`**（多鱼跨动物配准、少样本与双门验证） | `Portugues-lab` 全脑库 + `DANDI 000235–000238`（预留至少 `1` 组外部确认鱼群，杜绝任何历史重叠） | 接入真实配准多鱼 ID 与时间对齐；执行严格 LOAO 检验“脑区对齐均值转移” vs “多时域协方差收缩”；验证 `B0-D1/D2` 跨异构帧率（`1 Hz` vs `2–5 Hz`）迁移；对比同 `cal` 尺度的通用对角/各向同性收缩 | ① 独立鱼 ID 与帧率清单冻结（无容器假 ID）；② 协方差先验在少样本跨鱼上严格击败通用对角/去跨时间消融；③ A1 双门在负迁移个体上无损截断 |
| **`Z3`**（单次预锁定跨研究外部鱼群确认） | 全新保留鱼群（例如未参与 `Z2` 开发的 Dryad / DANDI 队列） | 计算预运行 `lock_sha256`，单次运行不调参，核查 **全项目级零重叠**（吸取 v1 `Kaplan C17` 教训，排查所有既往批次回顾与开发集） | 零代码改动、零超参重调，完整报告通过与失效边界 |

---

## 4. 下一步启动前唯一外部前置依赖

当前代码库内 `B0`、`Z0` 及所有 `ZAPBench`/NWB 适配器接口已验证就绪，唯一未落地的外部资产是**真实斑马鱼数据采集入库**：
1. **单鱼全脑缩放入口**：拉取 `ZAPBench` 公共桶子集或完整 zarr 至 `../data_ladder/zebrafish_zapbench`（`python -m brain_moe_pinn.data.zapbench ingest ...`）；
2. **多鱼跨个体入口**：从 DANDI（首选介质规模、有明确被试与刺激的 [`000237`](https://dandiarchive.org/dandiset/000237/0.230316.1655) 或 Figshare 视顶盖先导集）与 Portugues-lab 开放仓库采集至 `../data_ladder/zebrafish_crossrepo` 并提前划出开发/外部隔离清单。

---

## 5. 第二期方法深化补充：`D8.7b`、`D8.8b` 与 `S0–S6` 单动物尺度标度

### 5.1 `D8.7b`：加权 Riccati 迹与成本约束观测选择（[D8.7b 完整报告](../experiments/zebrafish_v2_round/D8_7B_RICCATI_SENSOR_SELECTION_RESULTS.zh-CN.md)）
- **目标改造**：将无噪声权重的 $\log\det \mathcal{W}_o$ 替换为 $\min_{|S|\le k}\operatorname{tr}(W P_T(S)) + \lambda\,\mathrm{Cost}(S)$（[`riccati_sensor_selection.py`](../decoder/riccati_sensor_selection.py)），并在慢模态近单位根（$\rho\to 1$）导致稳态 DARE 不收敛时自动切换至有限时域信息形式后验协方差 $P_T(S)$（实测 `Dev-41` 全 `41` 条均触发 `dare_converged_frac = 0.0` 保护；压力测试 $\rho=1.0$ 下 DARE 迹膨胀至 `4.1441`，而 12 步有限时域稳在 `1.0726`）。
- **`Dev-41` 效果与 71k 算力**：`riccati_finite_horizon_PT` 在全部三档预算显著降低加权迹，并在 `10%` 与 `25%` 关键稀疏率下将宏 RMSE 从原 `gramian_greedy` 的 `0.4603 / 0.3736` 与 `pca_loading` 的 `0.5000 / 0.3488` 一举优化至 **`0.4120 / 0.3400`**（`riccati_steady_Pinf` 为 `0.4048 / 0.3399`）；基于快速 Woodbury Sherman–Morrison 的矢量选道在 **`71,721` 细胞（$m=32, k=100$）仅耗时 `0.8569 s`**（内存 `17.51 MB`）。

### 5.2 `D8.8b`：五级反馈可辨识性上界阶梯（[D8.8b 完整报告](../experiments/zebrafish_v2_round/D8_8B_FEEDBACK_IDENTIFIABILITY_RESULTS.zh-CN.md)）
- 在 `C23 HOLD` 约束下扫描过程噪声 × 脉冲支持度网格发现：当处于原 `D8.8` 强过程噪声区间（`eps_x_std = 0.16`）时，即便给予 **Stage 1 Oracle 真实潜变量**且增至 40 次脉冲，持久漂移 $R^2$ 仍为 `-2.7710`，增加 `Rank-1` / `Full (3x3)` 矩阵容量全部被合理收缩归零；仅当满足低噪强刺激（`eps_x_std = 0.02, 40 pulses`），Oracle 潜变量与 **Stage 2 去卷积钙信号**才恢复至 **`R2 = +0.7372`** 与 **`+0.6881`**（Raw Calcium 仍被光学延迟困在 `-1.1846`）。在可辨识区（`eps=0.04, 40 pulses`）内，**`Scalar`（`R2 = +0.6125`）优于 `Full`（`+0.5795`）与 `Rank-1`（`+0.3557`）**，正式确立**暂缓低秩矩阵反馈、优先解耦观测钙核与保障刺激/SNR 预算**的技术路线。

### 5.3 `S0–S6` 第一批单动物跨物种标度实验与实数接入方式
- **原则**：不直接迁移线虫动力学参数，而是先用单动物试验检验 MAGI 形式普适性，并首次系统测量三种复杂度标度的分离：
  $$d_{\text{predict}}(N,H,\varepsilon,\mathcal O),\qquad d_{\text{generate}}(N,H,\varepsilon,\mathcal O),\qquad d_{\text{intervene}}(N,H,\varepsilon,\mathcal O).$$
- **原型验证**（[`s1_dimensionality_scaling_prototype.py`](../experiments/zebrafish_v2_round/s1_dimensionality_scaling_prototype.py)，结果 [`s1_dim_scaling_synthetic_results.json`](../experiments/zebrafish_v2_round/s1_dim_scaling_synthetic_results.json)）：在 `C=512`、4 脑区耦合、$\Delta t=0.914\,\text{s}$、`H2B-GCaMP7f` 缓释钙核与 26 维刺激驱动下（共耗时 `8.5s`），`rank_d` 扫描直观展现出三维度指标分化（`w46_full_pop_es_norm` 在 `d=16` 达到极小值 `0.6368`、`pop_variance_r2` 随 `d` 上升至 `d=24–32` 平台，而线性刺激干预方差捕获率在低维已过 90% 阈值，协议输出 `d_predict=32, d_generate=32, d_intervene=3` 差异分离成立）。
- **接入真实 `ZAPBench` 的最小执行链**（待安装可选依赖 `zarr`、`gcsfs` 并拉取数据后）：
  ```bash
  pip install zarr gcsfs
  python -m brain_moe_pinn.data.zapbench ingest \
      --source gs://zapbench-release/volumes/20240930/traces \
      --out ../data_ladder/zebrafish_zapbench \
      --rate-hz 1.0938 --conditions train --region-bins 8 6 3
  python experiments/zebrafish_v2_round/s1_dimensionality_scaling_prototype.py \
      --root ../data_ladder/zebrafish_zapbench
  ```
