# D4 冻结设计卡：Bayesian Functional Distillation（贝叶斯功能蒸馏与轨迹冻结不确定性）

_版本：v1.0（2026-12-06 冻结，承接 D3 与 D5）；目标模块：[`decoder/bayesian_distillation.py`](../../decoder/bayesian_distillation.py)；基准脚本：[`d4_bayesian_distillation.py`](d4_bayesian_distillation.py)。_

---

## 一、 科学问题与设计铁律

在 `D3` 中，`FunctionalGraphDecoder` 在重复多靶点仿真（`D3-sim`）中通过有符号 1-hop 连接组显著降低了邻域误差（`-31.0%`）；但在样本稀疏的真实光遗传数据（`D3-real`，`RawRandi_top26`）上，自由逐边回归 `D3-C1` 因每条边平均仅约 1 次有效刺激脉冲而发生过拟合（`hop1MSE = 1.1198`，反输于 `Disjoint 1.1135`）。

**`D4`（Bayesian Functional Distillation）** 要回答的核心问题是：能否把慢速生物物理 SVI 后验 $q_\varphi(\theta)$ 所蕴含的**功能响应分布**，经输入–输出因果探测轨迹蒸馏为一个快速、**逐轨迹参数冻结**的功能图集成先验 $\{ \mathcal{G}^{(m)} \}_{m=1}^M$（$M=8$），从而：
1. 在稀疏数据与未见靶点上以**功能先验**稳定压低 1-hop 误差（同时给出非退化的 Epistemic 不确定性）；
2. 在慢速 Pyro rollout 上实现 `>20x`（目标百倍级）前向加速；
3. 严格区分 Epistemic / Dynamical / Observation 三类不确定性，并在跨协议无激光队列上守住“无效不强行有害迁移”的安全门。

### 三条刚性边界（Zero-Violation Contracts）
1. **纯功能蒸馏（Functional-Only Distillation）**：学生端**严禁**读取 `functional_connectome_pack.npz` 中的任何微观参数或雅可比权重（`J_rest_mean`、`J_high_mean`、`E_rev_mean`、`g_max_mean`、`predicted_kernel_auc_mean`）；只允许从教师在纯解剖连接组 `A_union` 上的输入–输出刺激脉冲响应轨迹 $(u, y^{(m)})$ 提取功能核基底权重。
2. **逐轨迹冻结后验抽样（Trajectory-Frozen Posterior Sampling）**：每个成员 $m\in\{1,\dots,M\}$ 对应一条在 `0..T` 全时程冻结的参数实现 $\theta^{(m)} \sim q_\varphi(\theta)$，**严禁**在每一步时间帧重新抽取成员索引 $m_t$（单设反面对照 `D4-B_Wrong_PerStepResample` 定量检验其对时间自相关与二阶矩结构的破坏）。
3. **强制 $\lambda_{\text{SVI}}=0$ 基线与正值尺度约束**：任何含 SVI 功能先验的实验臂必须同场配备 $\lambda_{\text{SVI}}=0$ 基线与配对负对照（`Disjoint`、`Shuffled`、`SignFlip`）；从 0-hop `fit` 估计的单位换算系数 `g_scale` 必须**严格为正**并在全部对照间共享，使 `SignFlip` 真正检验突触极性符号而非被自适应比例因子自我翻正。

---

## 二、 三轨实验架构

### Track 1：`D4-sim`（受控教师–学生功能蒸馏）
* **教师源**：`H/off`（`seed42_heterogeneous_off.tgz`）抽取 $M=8$ 条独立后验参数 $\theta^{(1..8)}$ 及后验中位 $\theta_{\text{med}}$，批量探测 `300` 个神经元在无过程噪声下的单位刺激冲激响应，投影到因果滞后基 $\tau \in \{0.5, 1.5, 3.5, 7.5\}\text{ s}$（合并 $\tau_{\text{Ca}}=1.0\text{ s}$ 报告先验），形成紧凑产物 `d4_teacher_ensemble.npz`（含真实 `A_union` 边及等边数 `Disjoint` 非边的蒸馏核，以及稀疏归一化 1-hop 功能耦合矩阵 $G^{(m)}$）。
* **严格留出测试集**：全部由**新的 `H/off seed42` 随机抽样**（$8$ 条新 $\theta$）以及**独立训练种子 `seed43_heterogeneous_off`**（$4$ 条 $\theta$）生成：
  * **Protocol 1A（稀疏重复刺激 `scarce_repeated_hoff`）**：$T=900$，16 个高频靶点在 `fit` 期**每靶仅刺激 1 次**，检验 `D4-C_BayesianPrior_MAP` 相对 `D4-0_ZeroSVI`（$\lambda_{\text{SVI}}=0$）与 `Disjoint / Shuffled / SignFlip` 的稀疏样本纠偏能力。
  * **Protocol 1B（零样本未见靶点与双靶叠加 `unseen_and_superposition_hoff`）**：$T=600$，包含 10 个未见单靶与 6 个双靶同时脉冲，检验零样本 1-hop 预测、Epistemic 包络相关性、概率评分（NLL / Energy Score）以及 SVI vs 蒸馏学生实测加速比；额外对比 `D4-A_MeanTeacher`（塌缩中位教师）与 `D4-B_Wrong_PerStepResample`。
  * **Protocol 2（`H/on` 三重方差分解 `hon_variance_separation`）**：$4\text{ draws }(\theta) \times 4\text{ noise seeds }(\text{ssm\_eps})$ 嵌套仿真，对比真值 `H/on`、轨迹冻结 `D4-B` 及每步重采反例的 Epistemic / Dynamical / Observation 三分方差与时间自相关恢复。

### Track 2：`D4-real-same`（同协议光遗传 `RawRandi_top26`，Fold 2）
* **诚实披露与重叠分层（Overlap Caveat）**：本地缓存 `randi_causal_f32.npz` 含 `3197` 个试次（SHA256 前缀 `d0f14737`），而远端 Colab 训练 `H/off` 时的 `deployment.tgz:inputs/fold_0.json` 对应 `3184` 试次版本（SHA256 前缀 `0f5a3f72`）。为杜绝过度宣称“严格零训练重叠”，`D4-real-same` 按 `d4_fold0_overlap_map.json` 保守标记可能重叠记录，除报告 `all_26` 全量结果外，严格分层报告 `conservative_unseen_subset` 与 `potentially_seen_subset` 的逐指标表现。
* **比较臂**：`D4-0_NoOpto`、`D4-0_ZeroGraph`（`D3-A`）、`D4-0_SharedGraph_Intact`（`D3-B`）、`D4-0_SignedGraph_Intact`（`D3-C1`）、`D4-R1_ZeroShot_SVI_Ensemble`（$\lambda_{\text{SVI}}=\infty$）、`D4-R2_BayesianPrior_MAP`（`cal` 调优 $\lambda_{\text{SVI}} \in \{0,1,5,25,100,500,\infty\}$）、`D4-R3_SharedPlusSVIPrior`，以及 `D4-R2_Ctrl_{DisjointPrior, ShuffledPrior, SignFlipPrior}`。

### Track 3：`D4-real-cross`（零重叠跨协议队列：`Toyoshima_Benchmark5` / `RawRandi_clean14` / `HF_Venkatachalam2024`）
* 利用 `../data_ladder/c_elegans_salt/calcium_ids/<rid>.txt` 为 `Toyoshima_Benchmark5`（5 条）建立精确 1-to-1 规范标签映射（对 `RawRandi_clean14` 使用 `<id>_labels.txt`；对无细胞标签的 `HF_Venkatachalam2024` 严格保持 `0` 解剖边验证零幻觉退化为 `D2-A`）。
* 以 `D4-X0_ZeroSVI`（纯 `D2-A`）为基线，同场比较 `D4-X1_Forced_SVI_Transfer`（强行注入 lag-1 稀疏功能耦合 + `Disjoint / SignFlip` 对照）与 `D4-X2_Gated_Bayesian_Transfer`（严格在 `cal` 选择耦合门控 $\alpha \ge 0$，允许选择 $\alpha=0$ 拒绝负迁移），评估 Track A（1 步过滤）与 Track B（`W_46` 6H 零观测开环）。

---

## 三、 12 项预注册晋升门禁

1. `sim_zeroshot_1hop_beats_no_opto_and_neg_controls`：零样本 `D4-B` 在 `H/off` 留出 `seed42` 与 `seed43` 的 `unseen_and_superposition_hoff` 上 `hop1_mse` 严格优于 `NoOpto`、`Disjoint`、`Shuffled`、`SignFlip`；
2. `sim_scarce_MAP_reduces_hop1_mse_ge_15pct_vs_zero_svi`：稀疏脉冲下 `D4-C` 相对 `D4-0_ZeroSVI`（$\lambda_{\text{SVI}}=0$）降 `hop1_mse >= 15%`；
3. `sim_scarce_MAP_beats_all_neg_controls`：`D4-C` `hop1_mse` 严格低于 `Disjoint / Shuffled / SignFlip`；
4. `sim_epistemic_nondegenerate_and_correlated`：非退化（`epistemic_var > 0`），且局部预测不确定性 $\sigma_{\text{epi}}$ 与实际预测误差呈正相关（Spearman $r > 0.1$）；
5. `sim_ensemble_beats_collapsed_mean_prob`：完整 $M=8$ 集成的 `hop1_nll` 与 `hop1_es` 优于均值塌缩 `D4-A_MeanTeacher`；
6. `sim_frozen_beats_perstep_resample_temporal`：轨迹冻结 `D4-B` 的响应平滑度/自相关恢复误差（`acf_mse`）严格优于每步重采反例 `D4-B_Wrong_PerStepResample`；
7. `sim_hon_variance_separation_valid`：`H/on` 下满足非退化 Epistemic 与 Dynamical 方差分离，且冻结合同真值维持时间相关结构；
8. `sim_speedup_gt_20x`：蒸馏学生 $M=8$ 前向生成相对原版 SVI `H/off` 加速 `> 20x`；
9. `real_same_MAP_beats_D3C1_zero_svi_and_60pct`：`RawRandi_top26` 上 `D4-R2` 均值 `hop1_mse` 优于 `D3-C1` 且记录级胜率 `>= 60%`；
10. `real_same_MAP_beats_all_neg_controls`：`RawRandi_top26` 上 `D4-R2` 均值 `hop1_mse` 严格优于 `Disjoint / Shuffled / SignFlip`；
11. `real_same_unseen_subset_no_degradation`：在保守未见训练子集 `conservative_unseen_subset` 上 `D4-R2` 同样不劣化（`hop1_mse <= D3-C1` 且不差于负对照）；
12. `real_cross_protocol_no_harm`：在 `Toyoshima_Benchmark5` 与 `RawRandi_clean14` 上，门控臂 `D4-X2` 在 Track A 与 `W_46` 上相对 `D4-X0_ZeroSVI` 不引入显著负迁移（相对 MSE 恶化 `< 1%`）。
