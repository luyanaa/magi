# MAGI v2 架构设计与斑马鱼扩展计划（`B0 + Z0–Z3`）

> **边界与继承原则**：
> 1. **MAGI v1 冻结保护**：[`docs/magi_v1_evidence/`](magi_v1_evidence/SHA256SUMS) 全部 17 份验证归档与 v1 核心模块绝对只读；`MAGI v2` 所有新增模块与实验产物均独立隔离在 `decoder/continuous_time_prior.py`、`experiments/zebrafish_v2_round/` 等新命名空间内。
> 2. **三阶段研究定位**：`v1`（线虫离线闭合）→ **`v2`（跨采样率连续时间、解剖图谱配准、传感器分离、全脑 `10^4–10^5` 细胞扩展）** → `v3`（硬件同步、sham 对照真实干预，当前仍维持 `C23 HOLD`）。

---

## 1. 先导科学底座：`B0` 物理时钟与 `Z0` 工程可行性审计

### 1.1 `B0` 五臂物理时钟实验（[详细报告与同口径补测](../experiments/zebrafish_v2_round/B0_PHYSICAL_CLOCK_STUDY_RESULTS.zh-CN.md)）
1. **线虫主结论在不同时间尺度口径下高度稳健**：在 `Toyoshima` 24 条 / 21 动物严格 LOAO 上，统一供体 5s 物理步（`B0-B`）、因果 `4 Hz` 重采样（`B0-C`）及连续时间生成元（`B0-D1 / B0-D2`）在 `5H–30H` 短前缀上**全部保持对 `LocalOnly` 的显著少样本优势**（`5H` 最佳为 `B0-D2`：`1.3509` vs `1.8487`，`95% CI [+0.2245, +0.7939]`；`10H` 全臂 MSE 稳定在 `1.51–1.53` vs `2.4164`）。
2. **连续时间离散化通过跨步半群检验**：在合成混合步长下，`B0-D1/D2` 转移与协方差的组合误差 $<5.4\times 10^{-12}$。`0.1529 → 0.0386` 比较的是不同量纲和阶数的历史参数诊断；同口径补测比较的是共同位置空间固定速度下 $D(h)$，不解释为动物间生物差异减少。
3. **裁决**：`B0-B` 是近期基线，`B0-D1/D2` 是 v2 候选，v1 保持冻结。线虫内跨时间块的协方差收益在多种时钟处理下仍在；不能据此认定已泛化到斑马鱼。

### 1.2 `Z0` 斑马鱼工程盘点与复杂度审计（[`z0_zebrafish_audit_results.json`](../experiments/zebrafish_v2_round/z0_zebrafish_audit_results.json)）
- **适配器与时钟**：[`data/zapbench.py`](../data/zapbench.py) 是通用 ladder 适配器。Z1 单独使用 `20240930` 原始数组元数据给出的名义体积间隔 `0.9141 s`，不用旧配置的近似帧率。发布 traces 为 `7,879 × 71,721`，另有 `26` 维视觉协变量和 `9` 个条件。原始 TTL 未逐帧复核，不把名义间隔当作已校准的刺激时钟。[^zap-data]
- **Z1.0 已采集**：[`zapbench_z1_data.py`](../experiments/zebrafish_v2_round/zapbench_z1_data.py) 的 manifest 固定 `4,096` 个细胞、`7,206` 个开发帧。采集字节范围跳过 `taxis [3078,3735)`；解码了每条件三条共 `24` 条视觉特征记录作索引/数值审计，没有将其作为输入。
- **核心体制约束（防混用红线）**：**ZAPBench 只有 `1` 条幼鱼（`n_animals = 1`）**，严禁将其跨刺激条件划分充当跨动物验证；多鱼验证必须单独依赖多幼鱼配准队列（Portugues-lab、`DANDI 000235–000238` 等）。
- **Woodbury vs 稠密 KF 量纲瓶颈**：

下表仅为 FP64 主数组估算。$m$ 是**完整滤波状态**的维数；`294` 指观测分区数量，不是已配准的脑区数或局部状态数。

| 情形 | 通道数 $C$ | 状态维数 $m$ | 显式稠密创新协方差 | $H$ 与一个 $m\times m$ 因子 |
| --- | ---: | ---: | ---: | ---: |
| 小规模参考 | 294 | 16 | 0.66 MiB | 0.038 MiB |
| 发布全细胞尺度（理论） | 71,721 | 32 | 38.33 GiB | 17.52 MiB |

稠密的是 $S=R+HPH^\top$，不是 $m\times C$ Kalman 增益。对角 $R$ 下按观测块累计 $H_b^\top R_b^{-1}H_b$，在状态空间更新；每步算量约 $O(Cm^2+m^3)$、持久载荷 $O(Cm)$。估计不含应用状态、工作区、历史、缓冲或 Monte Carlo；不能当成端到端内存降幅。单细胞独立钙状态、跨通道有色残差或锚状态若纳入，须重新核算维数和块结构。

---

## 2. MAGI v2 斑马鱼四层核心架构设计

保留 v1 经过严格验证的数学核心（因果分解、生成/滤波一致性、$O(d)$ 等变传输、均值–协方差双门解耦），升级四个结构层：

1. **脑区–全局分层图表（Region-Global Hierarchical Chart）**
   - 把 294 个脑区视为观测分组；多数分组可只加载全局模态，只有预先选定的区域/超区有私有低秩状态。位置自由度 $d_z=d_{\mathrm{global}}+\sum_r d_r$；若实际每区至少一维，则 $d_z\ge d_{\mathrm{global}}+294$，不能再按整体 16–64 维估算。
   - 每区发射载荷由全局列和该区获配的局部列组成；未获配局部状态的脑区依然可观测。摄制坐标分箱不能冒充解剖图谱配准。
2. **结构稀疏 + 低秩连续时间宏观动力学（Structured CT-SDE + 推广 A1 稳定门）**
   - 使用结构稀疏连续生成元 $F=D+F_{\text{atlas}}+UV^\top$ 作为候选。二阶模型保留 $[z,v]$ 的 $2d_z$ 状态和联合过程协方差，按实时间隔精确离散化；固定网格白噪声 `VAR(2)` 不是一般位置边缘的精确替代。每种块布局的有效参数和 $(\rho(e^{F\Delta t}),G_L)$ 分别审计。
3. **显式核定位钙成像观测模型 + $O(Cm^2)$ 分块信息同化**
   - 显式核候选用低维状态 $dc/dt=(Lz-c)/\tau$。只当同一组细胞共享一组衰减且载荷与滤波可交换时，才能在模态空间维护 $c$、在细胞层发射；不能把独立细胞钙状态当作同一个低秩块。
   - 用稳定的分块信息更新避免构造 $S$；对比小规模稠密参考的均值、协方差与归一化创新统计（NIS）。用实际 $m=d_z+d_v+d_c+d_{\mathrm{anchor}}+\cdots$ 记录所有增广维数。
4. **脑区锚定块级跨鱼先验 + v1 A1 独立双门解耦**
   - 用**脑区功能载荷块 Procrustes** 替代线虫单细胞命名（避免无标签本征轴对齐遭遇的 $A_2 = Q A_1 Q^\top$ 谱简并与符号不可识别问题）；
   - 严格沿用 v1 A1 确立的**均值门 $\perp$ 协方差门解耦**：当跨动物动力学均值无法正迁移时安全退化回局部/持久态基线，同时独立启用**跨动物多时域脑区协方差收缩与层级共形区域**。

---

## 3. 分步执行计划（`Z0 → Z1 → Z2 → Z3`）

| 阶段 | 范围与数据源 | 核心任务与必配匹配对照 | 放行门禁 |
| --- | --- | --- | --- |
| **`Z0`** | 适配器、物理时钟及复杂度盘点 | 原型证据与主数组估算 | 已完成；真实采集接入 Z1.0 |
| **`Z1`** | 单鱼开发条件；官方 `taxis` 不读不调参 | 维数扫描、分块同化数值对照，之后逐步验证显式核与真实遮挡 | 分阶段登记（见下）；只支持单动物/跨条件评估，不支持跨动物结论 |
| **`Z2`**（多鱼跨动物配准、少样本与双门验证） | `Portugues-lab` 全脑库 + `DANDI 000235–000238`（预留至少 `1` 组外部确认鱼群，杜绝任何历史重叠） | 接入真实配准多鱼 ID 与时间对齐；执行严格 LOAO 检验“脑区对齐均值转移” vs “多时域协方差收缩”；验证 `B0-D1/D2` 跨异构帧率（`1 Hz` vs `2–5 Hz`）迁移；对比同 `cal` 尺度的通用对角/各向同性收缩 | ① 独立鱼 ID 与帧率清单冻结（无容器假 ID）；② 协方差先验在少样本跨鱼上严格击败通用对角/去跨时间消融；③ A1 双门在负迁移个体上无损截断 |
| **`Z3`**（单次预锁定跨研究外部鱼群确认） | 全新保留鱼群（例如未参与 `Z2` 开发的 Dryad / DANDI 队列） | 计算预运行 `lock_sha256`，单次运行不调参，核查 **全项目级零重叠**（吸取 v1 `Kaplan C17` 教训，排查所有既往批次回顾与开发集） | 零代码改动、零超参重调，完整报告通过与失效边界 |

---

## 4. Z1 固定开发协议

- **数据与预处理**：使用公开已配准、按上游 400 帧半径的百分位基线归一化并裁剪的 $\Delta F/F$。上游窗口可跨越模型切分，故不声称原始成像到预测全程因果。本项目的标准化和参数拟合仅用开发训练段、维数仅由验证段决定。官方 notebook 说明末 7 帧无 TTL 对应；原始 TTL 的公开对象未能完成抽样复核。视觉条件标签是发布协议索引，不是独立确认的干预。[^zap-split] [^zap-processing] [^zap-ttl]
- **缩放与信息集**：从 8 个固定列块种子化交错抽样，`64 ⊂ 256 ⊂ 1024 ⊂ 4096`，不按活动排序；潜维扫 `3, 8, 16, 24, 32, 64`。每个开发条件按上游 padding、时间顺序 `train/validation/dev_test`（余量/10%/20%）；不跨条件或切分取训练动态配对、初始化或目标。预测使用相同起始荧光、不使用未来刺激，评估 `5/15/30` 帧，即 `4.5705/13.7115/27.4230 s`。
- **维数判定**：在相同观测坐标上取 $d^\ast_{\mathrm{task}}=\min\{d:\mathcal R_{\rm val}(d)\le\mathcal R_{\rm ref}+\varepsilon\}$，其中参考为预定维数扫描内最小验证风险，$\varepsilon=0.03\mathcal R_{\rm ref}$。生成同时约束边缘幅值、空间协方差、时间协方差和路径能量分数；任一不达标则不报维数。视觉协变量不作为识别干预维数的替代。
- **Z1.4/5 放行口径**：核/无核使用相同细胞、起始信息、训练时钟、遮挡与观测噪声标定，验证集拟合核，不用测试反演调参。仅比较持有的荧光预测、被隐藏荧光重构、NIS 和恢复时间。区域几何/标签需独立验证；单次人工遮挡不证明真实成像掉帧的鲁棒性。

本轮真实 Z1.4–5 在看分数前锁定：固定既有子集 `C=4,096` 与此前选定的 `d=64`，三臂共享训练标准化、PCA 载荷及对角残差噪声。对照直接 OU、同增广维度的直接双极点模型，以及保留 $[z,c]$ 的连续时间共享核；核只在 `0.5/1/2/4/8 s` 上由开发验证段的 `5/15/30` 帧开环 MSE 选择。时间常数不作独立生理辨识。

每个切分独立取不重叠的 `16` 帧预热、`12` 帧遮挡、`20` 帧恢复窗口。按官方 soma 坐标的一条固定空间轴中位数划两个半区；与各半区同数量的分散遮挡、整帧丢失及不额外遮挡配对。同一批 `1/8` 探针在整个验证/开发测试中不参与同化。恢复定义为探针后验预测离同模型无额外遮挡对照的 RMS 连续 3 帧不超过 `0.10` 个训练 SD；未达到记为右删失，不把删失当作已恢复。

入库协议 SHA-256：`1dfb065d3ec61ce18b6fe41141b1cf3cc5794b57b25a4761f84ebeac01168fb0`。训练/验证/开发测试共 `5052/717/1437` 帧。读取者复验每个条件数据摘要，拒绝同目录混入额外的 `taxis` 文件。原始数据不入 Git；许可证为 CC BY 4.0。[^zap-data]

### Z1.1–2：真实单鱼开发结果

[`z1_dimension_scan.py`](../experiments/zebrafish_v2_round/z1_dimension_scan.py) · [结果 JSON](../experiments/zebrafish_v2_round/z1_dimension_scan_results.json)。同一训练标准化观测空间，固定潜空间线性 AR(1)，与只看同一起点的持久预测比较。每个条件最多 8 个匹配起点；验证选维、开发测试报 MSE。

| 细胞数 | 验证所选预测维数 | 开发测试 MSE | 持久预测 MSE | 生成维数 |
| ---: | ---: | ---: | ---: | :--- |
| 64 | 24 | 0.804 | 1.114 | 未达标 |
| 256 | 24 | 0.778 | 1.122 | 未达标 |
| 1,024 | 64 | 0.734 | 1.110 | 未达标 |
| 4,096 | 64 | 0.732 | 1.117 | 未达标 |

较大两档触及扫描上限，不能判断预测维数是否饱和。生成只用潜态解码、起点以后不校正；即使 `d=64` 在各档验证路径能量分数最低，也没有一档满足幅值、空间和时间协方差的误差上限 `0.15 / 0.10 / 0.10`（训练 SD / SD² / SD²）。这不是“生成需要超过 64 维”的证据：当前生成模型也可能失配。真实干预维数未估计。

当前真实输入保存在非同步缓存 `~/Library/Caches/magi-zapbench/z1-20240930-dev`。异机复现时用空目录入库：

```bash
Z1_ROOT="$HOME/Library/Caches/magi-zapbench/z1-20240930-dev"
ROUND=experiments/zebrafish_v2_round
uv run --no-project --python 3.11 --with numpy==2.4.6 --with numcodecs==0.16.5 \
  python "$ROUND/zapbench_z1_data.py" --out "$Z1_ROOT"
.venv/bin/python "$ROUND/z1_dimension_scan.py" --root "$Z1_ROOT" \
  --output "$ROUND/z1_dimension_scan_results.json"
```

### Z1.3–5：合成工程门

[`z1_block_filter_audit.py`](../experiments/zebrafish_v2_round/z1_block_filter_audit.py) 在 `C=294`、混合步长、间歇观测、区域遮挡和全空窗中，对比独立稠密 Joseph 参考。预测/后验均值、协方差和相对 NIS 的最大差 `9.15e−14`，隐藏观测置为 `NaN` 不改变结果；空窗只传播先验。

`71,721` 通道的合成单步用 `48 = 8` 全局位置 `+ 8` 区域位置 `+ 16` 速度 `+ 16` 共享钙状态（无锚）。分块更新 `4.7 ms`，位置载荷 `8.75 MiB`，最大单块观测矩阵 `0.375 MiB`，整个审计进程峰值 RSS `112.6 MiB`，都不是全脑真实录制的端到端内存。没有构造 $C\times C$ 稠密矩阵。

在生成时已知钙核的合成世界，核/无核的步前荧光 RMSE 为 `0.1332 / 0.1422`。全空窗的隐藏荧光 RMSE 为 `0.1916 / 0.1863`，并非所有阶段都改善；这些是合成对照。

### Z1.4–5：真实开发荧光与人工遮挡

[`z1_calcium_occlusion.py`](../experiments/zebrafish_v2_round/z1_calcium_occlusion.py) 按官方 `label=f+1` 将冻结 trace 列 `f` 与 `centroid_x` 一一连接。分割表无脑区图谱标签，因此测的是两个**空间半区**，不是解剖脑区。半区只规定观测掩码，不引入私有动力学状态。[^zap-soma]

直接 OU 使用 64 状态；直接双极点与显式核均用 128 状态。后两臂在极点和稳态幅度相同时可由 $v=(z-c)/\tau$ 从 $[z,c]$ 变为 $[c,v]$，产生同一荧光过程。因此同维数对照检验的是**跨模态共享一个极点**的约束，不是对真实光学时间常数的识别。测量矩阵按掩码做白化 QR：只传递有状态信息的分量，计算 NIS 时加回正交残差能量，归一化仍用真实观测数。

实跑：12 个验证窗、26 个开发测试窗，8 个条件等权。`centroid_x=1001.621` 分出两半，各 2,048 个细胞、256 个固定评分探针。探针可参与训练载荷估计，但不参与验证或开发测试的任何滤波更新。常态观测 3,584 个细胞；半区遮挡及其匹配分散遮挡均只剩 1,792；整帧空窗无观测。`taxis [3078,3735)` 未读取。协议 SHA-256 `6c59db12d9b88fc4599d983ce4e3c42f01effad92097af0f3537b585bbad40a3`。

| 模型 | 开环 RMSE · 4.57 s | · 13.71 s | · 27.42 s |
| --- | ---: | ---: | ---: |
| 直接 OU | 0.7396 | 0.8756 | 0.9554 |
| 直接双极点 | 0.7736 | 0.8855 | 0.9633 |
| 显式钙核 | 0.7488 | 0.8769 | 0.9562 |

验证仅在显式核候选中选出网格下界 `0.5 s`（小于一帧），不将其当成测得的 GCaMP 衰减。显式核改善了同维双极点的开环误差，但未超过更简单的直接 OU。

| 模型 | 无额外遮挡后验 RMSE | 同数分散遮挡 | 连续半区遮挡 | 整帧空窗 |
| --- | ---: | ---: | ---: | ---: |
| 直接 OU | 0.6027 | 0.6094 | 0.7058 | 0.7765 |
| 直接双极点 | 0.6034 | 0.6105 | 0.7059 | 0.7994 |
| 显式钙核 | 0.6039 | 0.6111 | 0.7062 | 0.7838 |

误差单位为训练 SD；表中后验指标只评估始终未同化的探针。遮挡长 12 帧（约 `10.97 s`）。三臂均在全部 8 个条件上出现半区遮挡劣于固定分散遮挡；该差距不能用观测数量解释。

恢复到同模型无额外遮挡对照：半区和分散遮挡在各臂的 `52/52` 半区–窗口对上都从首个恢复观测帧达到持续三帧标准；整帧空窗也均在窗口内达标，只有显式核有 `2/52` 对晚一帧。这个指标在恢复 3,584 路观测时近乎饱和，且不代表先验已恢复：OU 的首个恢复帧**更新前** RMSE 从无额外遮挡的 `0.719` 升至半区遮挡后的 `0.807`。恢复期每观测通道 NIS 约 `1.42–1.45`，不视为协方差已校准。

数值门：80 路真实观测上的白化 QR 与稠密 Joseph 参考最大均值/协方差差为 `3.11e−14 / 3.41e−13`，相对 NIS 误差 `1.86e−15`，隐藏值置 `NaN` 无影响。快极点用解析平稳协方差的 $Q=P_\infty-A P_\infty A^\top$ 离散化，避免逆流块的病态抵消；检验了连续 Lyapunov 平衡和同极点的两种状态形式。

**裁决**：本单鱼设置保留直接 OU；不以当前恢复数据晋升显式核。下一轮在开发集固定更稀的恢复观测预算、多个空窗长度与真实图谱遮挡，区分观测恢复后的即时校正与开环动力学恢复。不同半区–窗口对不是独立动物，不据此作跨鱼推断。[本地结果 JSON](../experiments/zebrafish_v2_round/z1_calcium_occlusion_results.json)

复用 §4 的 `Z1_ROOT` 与 `ROUND`：

```bash
SOMA="$HOME/Library/Caches/magi-zapbench/segmentation-20240930.json"
curl -fL 'https://storage.googleapis.com/zapbench-release/volumes/20240930/segmentation/dataframe.json?generation=1729245762687735' -o "$SOMA"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python "$ROUND/z1_calcium_occlusion.py" --root "$Z1_ROOT" \
  --segmentation "$SOMA" --output "$ROUND/z1_calcium_occlusion_results.json"
```

---

## 5. 第二期方法深化补充：`D8.7b`、`D8.8b` 与 `S0–S6` 单动物尺度标度

### 5.1 `D8.7b`：加权 Riccati 迹与成本约束观测选择（[D8.7b 完整报告](../experiments/zebrafish_v2_round/D8_7B_RICCATI_SENSOR_SELECTION_RESULTS.zh-CN.md)）
- 有限时域任务后验风险 $\sum_\tau w_\tau\operatorname{tr}(W P_{\tau|\tau}(S))+\lambda\,\mathrm{Cost}(S)$ 为 v2 默认。迭代未到容差不等于不存在稳定 DARE 解；跨时域的终点迹不能直接比较。高维 Woodbury 选道为待按同一目标检验的近似候选。

### 5.2 `D8.8b`：受控反馈可辨识性压力测试（[详细报告](../experiments/zebrafish_v2_round/D8_8B_FEEDBACK_IDENTIFIABILITY_RESULTS.zh-CN.md)）
- 强过程噪声下的 Oracle 负结果只限定该世界与估计器；已知钙核/真实驱动下的反演也不是未知钙核的实测恢复。Raw 与 Oracle 的评分目标不同，不能直接比较 RMSE。暂缓增加反馈容量；优先设计能独立激发薄弱方向的刺激，并记录有效信噪和信息矩阵谱。`C23 HOLD` 不变。

### 5.3 `S0–S6` 第一批单动物跨物种标度实验与实数接入方式
- **历史合成 S1**：`C=512` 的原型按当时阈值得到 `d_predict=32, d_generate=32, d_intervene=3`；只区分了干预代理与其余两项，并非三者分离。`d=16` 的能量分数最低，历史预测维数来自另一套阈值，不能据此推广真实有效维数。

## 6. B2：优先测无标签共享不变量

`D7.4e` 在 Toyoshima 开发队列严格留一动物，在统一物理时滞和相同点预测下对比 Local、Population isotropic、Population temporal、Population spectral、Label-anchored、Label-free alignment。时间模板 $K\otimes I_d$ 对任意共同空间正交旋转不变；完整对齐是比较臂，不是先决条件。单鱼 ZAPBench 不用于跨动物验证。

[`D7.4e` 运行脚本](../experiments/zebrafish_v2_round/d7_4e_population_clock_prior.py) · [结果 JSON](../experiments/zebrafish_v2_round/d7_4e_population_clock_prior_results.json)。`10H`、`24` 条记录 / `21` 只动物，`4 Hz` 因果重采样、共用持久预测和 `20/25/30 s` 残差。每折排除目标动物的所有记录；群体臂固定混合权重 `0.5`，所有臂使用同一目标校准规则。三种不变量先验的独立供体旋转误差至多 `1.11e−15`。

| 共享臂 | 9D NLL（nats） | 联合覆盖率（目标 0.90） |
| --- | ---: | ---: |
| Local covariance | 22.733 | 0.871 |
| Population isotropic | 13.371 | 0.862 |
| Population temporal | 11.602 | 0.851 |
| Population spectral | 11.532 | 0.858 |
| Label-anchored | 11.726 | 0.850 |
| Label-free alignment | 11.668 | 0.840 |

时间/谱先验相对群体各向同性的动物级配对 NLL 为 `−1.77 [−2.58, −0.94]` / `−1.84 [−2.61, −1.05]`。本开发设置不需要恢复旋转就能获得时间结构收益；无标签轴或符号在 `17/24` 条记录有歧义。覆盖仍低于目标，区间是队列内描述性动物 bootstrap，不能宣称外部校准或跨物种推广；优先保留较简单的时间先验。

[^zap-data]: ZAPBench 20240930 [数据发布与 CC BY 4.0](https://zapbench-release.storage.googleapis.com/volumes/README.html)；[原始数组时轴元数据](https://storage.googleapis.com/zapbench-release/volumes/20240930/raw/zarr.json)。
[^zap-split]: 上游 [条件常量](https://github.com/google-research/zapbench/blob/7347b3b21a3f332e281b774c945f1505dd966abf/zapbench/constants.py) 与 [切分实现](https://github.com/google-research/zapbench/blob/7347b3b21a3f332e281b774c945f1505dd966abf/zapbench/data_utils.py)。
[^zap-processing]: 上游 [配准与 $\Delta F/F$ 处理配置](https://github.com/google-research/zapbench/blob/7347b3b21a3f332e281b774c945f1505dd966abf/processing/alignment_and_normalization.gin)。
[^zap-ttl]: 上游 [刺激特征、条件索引与 TTL 笔记本](https://github.com/google-research/zapbench/blob/7347b3b21a3f332e281b774c945f1505dd966abf/processing/stimuli.ipynb)。
[^zap-soma]: ZAPBench [官方分割表](https://storage.googleapis.com/zapbench-release/volumes/20240930/segmentation/dataframe.json?generation=1729245762687735)；上游 [分割表排序和 trace 索引约定](https://github.com/google-research/zapbench/blob/7347b3b21a3f332e281b774c945f1505dd966abf/zapbench/data_utils.py#L104-L118)。
