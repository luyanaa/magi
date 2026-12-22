# H0-L-R 机制解剖附录：大位移不是边缘伪影，而是观测算子不可辨识的实证

日期：2026-12-12  
输入：仅 `results/magi_hg/h0_l_registration_stability_v1_results.json`（归档内计算，零网络）  
性质：解释性分析，不修改已归档分类，不影响 H0-L-R 判定。

## 1. 回答的问题

H0-L-R 中多个 `stable_pass` run 的删除位移高达 9–214 mm。机制上两种可能：

- (A) 不同空间解——位移遍及整个脑，配准收敛到解剖学上不同的姿态；
- (B) 评估伪影——少数边缘/噪声体素把 max-displacement 拉爆。

**结论：全部为 (A)。** 位移中位数 3.3–102 mm、p99 与 max 接近、核心脑区（质心 60 mm 内）位移与全场同量级；不存在"只有边缘体素动"的模式。

## 2. 三类机制

### 类型 F：180° 翻转弯（罕见但灾难性）

| run | 删除 | 证据 |
|---|---|---|
| MSC01 ses-func02 | omit_4 | 变体 best 收敛到 z 轴 −177.7° 翻转；metric −0.0591 优于正确解 principal_d3 的 −0.0570（gap 仅 0.0022） |
| MSC01 ses-func10 | omit_14 | 变体 best 收敛到 179.2° 翻转；gap 0.0030 |

性质：Mattes 互信息目标在正确解与 180° 翻转到错解之间**近乎简并**（gap 0.002–0.003，与种子竞争阈值 0.001 同量级）。单帧删除即可翻转收敛结果。全队列普查：400 个删除变体中仅 2 个收敛到翻转 best（0.5%），但 17/400 的正确-vs-翻转 metric gap < 0.01；MSC01 ses-func07 有 11/20 变体处于近简并。

**auditing 漏洞**：ses-func02 omit_4 的翻转弯仍满足 atlas integrity（100/27），被分类为 stable_pass——完整性闸对 180° 翻转**失明**。R1 因此低估了不稳定。这不改变 cohort 判定的方向（若计入只会更差），但说明 frozen gate 本身不可信。

### 类型 T：边缘 parcel 阈值翻转（R1 unstable 的多数机制）

3/4 个 R1 unstable run（ses-func06 omit_8、ses-func10 omit_14、MSC02 ses-func10 omit_16）由小几何摆动（1.5–6°、7–15 mm）把边缘 parcel 推过 ≥10 voxel 阈值所致，而非灾难性配准失败。ses-func10  omit_14 同时叠加类型 F。

### 类型 C：种子竞争平局（consensus 失败）

MSC01 ses-func09 full：centroid_zero 与 principal_d3 的 metric gap 0.000362 ≤ 0.001，但几何位移 6.85 mm——**度量并列时空间解不唯一**，此为 frozen 定义下的 competing minimum。

### 背景：常规删除摆动普遍存在

即使在最稳定的 run（MSC02 ses-func02），删除变体与基线间也有 1–2°/1–4 mm 的系统差异；典型 run 为 2–7°、3–16 mm。位移幅度主要由旋转半径放大（p50 3–6 mm，边缘 8–16 mm）。即：**观测算子的逐变体重复性在 2–16 mm，永远达不到 2 mm 材料性阈值的精度**。完整性闸只是因为 atlas parcel 粗大才对这种摆动不敏感。

## 3. 对 H0-L-R2 设计的约束

1. **within-run observer agreement 在 2–3 mm 精度下无法由该估计器建立**。任何继承逐 run 独立 Mattes 刚体估计的架构（含 R2-A 的 cross-day motion 估计）都会把这种噪声注入 $H_{i,d}$，并在下游被误识为 $\gamma_{i,d}$（日期特异动力学）。这正是统一框架警告的观测/动力学混淆的实证实例。
2. **R2-B 必须用解剖学约束**：boldref→T1w 的边界型 cost（BBR 类）或至少 T1w 锚定 observer，因为 180° 翻转模式在纯 EPI 强度互信息下结构性不可消除——种子集成只能"避免"不能"排除"，且 frozen 闸对其失明。
3. **R2-C 优先级进一步上升**：在投入任何实时配准工程前，先用 fmriprep 固定空间表示检验同人历史是否有增量预测价值；若阴性，整个实时观测算子工程失去科学对象。
4. **报告措辞修正**：H0-L-R 的 stable_pass 不应解读为"2 mm 可重复"；它只是"完整性未翻转"。任何引用该诊断的下游文档必须保留此限定。

## 4. 方法备忘

- 位移分解：max、p99、p50、核心区（质心 60 mm 内）max、最大位移体素距质心距离。
- 翻转判据：max abs angle > 90°；近简并判据：min flipped-metric − min correct-metric 绝对值 < 0.01。
- 全部计算复用归档内压缩 mask/affine/pose，不依赖驱动代码，结果可逐位复核。
