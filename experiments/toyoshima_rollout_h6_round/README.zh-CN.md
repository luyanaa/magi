# Toyoshima H6：冻结状态核六宏步生成诊断（执行与验证说明）

> **阶段 I–III 定量汇报与审慎定稿**：[`STAGE_I_TO_III_FINAL_TECHNICAL_REPORT.zh-CN.md`](STAGE_I_TO_III_FINAL_TECHNICAL_REPORT.zh-CN.md) 已统一汇编本轮全系列 `H6 → C0–C16` 跨 131 条 *C. elegans* 记录的定量结果、冻结架构规范（`H6-PlainEWMA-TTT / Bias`）、阴性边界与 46 项单元测试校验清单。

本目录实现 [`toyoshima_rollout_h6_design`](../toyoshima_rollout_h6_design/EXPERIMENT_CARD.zh-CN.md) 中冻结的 **`TOYOSHIMA-H6-ROLLOUT`** 协议。

## 核心约束与边界

- **零重训、零选参、零重校准**：直接加载已保存 B1 四折生产参数文件（`experiments/toyoshima_state_kernel_b1_round/training_run_current_readiness/record_{4,6}_outer_{1,2}_parameters.json`），使用其 `pca_chart`、`fit_heads.state_h`（四折均为 $K=1$）、`fit_heads.clock_h`（`4/1` 为 $K=2$，其余为 $K=1$）以及各自 `fit_heads.*.temperature` 的最终校准温度，不使用 inner `selected_configuration.temperature`。
- **信息隔离与开环递推**：每条 `state_h` 路径仅在起点 $u$ 读取观测初态 $S_0=(x_u, x_{u-29})$，随后 $j=1,\dots,6$ 步（共 174 帧 $\approx 30\text{ s}$）仅使用前一步模型生成的 $(x_{j-1}, x_{j-2})$ 与对应存储段 $D_h(u+(j-1)29)$；未来真实观测 $x_{u+29}, \dots, x_{u+174}$ 仅用于打分与诊断，不进入递推。
- **统计口径**：
  - 主指标：完整 18D 路径多变量 Energy Score（独立抽样流 A、B 各 $256$ 条，有限样本负值保留不裁剪）；numerical MCSE 按每周期内各 origin 数值积分误差平方和开根号均值化报告，跨模型 $\Delta\text{ES}$ 使用正交和 $\sqrt{\text{MCSE}_{state}^2 + \text{MCSE}_{clock}^2}$。
  - 逐步/逐坐标诊断：基于每 origin 合并的 A+B 共 $512$ 条条件采样轨迹计算预报均值偏差（`forecast_mean - observed`）、预报方差及 50%/80%/90% 中央分位区间宽度与经验覆盖率（并同步保留解析均值偏差与解析方差）。
  - 残差交叉矩 $M_\ell$（$\ell=0,1,2,3$）：观测、生成模型均以同一冻结 `clock_h` 条件均值 $m_j$ 为参照，保留 `later × earlier^T` 方向且不对称化；模型期望同时计入 $\operatorname{Cov}(X_{j+\ell}, X_j)$ 与 $(\mu_{j+\ell}-m_{j+\ell})(\mu_j-m_j)^\top$。
  - 短程只读锚：仅从保存的 B1 `test_artifacts.npz` 读取精准 H6 起点交集上的 `state_plus_Y_GMM_direct_2h` 分数，不重算且不与 H6 18D ES 相减。

## CLI 命令与运行记录

在仓库根目录通过 `.venv/bin/python` 运行：

1. **元数据、哈希、头部与模型契约预检（已完成，不解码真实神经信号 `calcium/*.npy`）**：
   ```sh
   .venv/bin/python -u experiments/toyoshima_rollout_h6_round/runner.py preflight
   ```
   最新收据：[`latest_preflight.json`](latest_preflight.json)（`status: "passed"`，`real_calcium_payload_decoded: false`）。
2. **七项确定性解析矩/反例控制（已完成，不解码真实神经信号 `calcium/*.npy`）**：
   ```sh
   .venv/bin/python -u experiments/toyoshima_rollout_h6_round/runner.py verify --preflight experiments/toyoshima_rollout_h6_round/latest_preflight.json
   ```
   最新收据：[`latest_verification.json`](latest_verification.json)（`status: "passed"`，`real_calcium_payload_decoded: false`）。
3. **四折冻结模型 H6 生成诊断（已完成，`4/4` 折 `ok`）**：
   ```sh
   .venv/bin/python -u experiments/toyoshima_rollout_h6_round/runner.py run --preflight experiments/toyoshima_rollout_h6_round/latest_preflight.json --verification experiments/toyoshima_rollout_h6_round/latest_verification.json --execute
   ```
   运行产物：[`runs/rollout_h6_20261116T053253200676Z_f569117fe0/`](runs/rollout_h6_20261116T053253200676Z_f569117fe0/)（`results.json`、`run_manifest.json`、四折 summary JSON 与 NPZ）；完整分析结果见 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。
4. **只读 H6 多步误差与一步新息代数分解（方案 A，已完成，零重训，未改动任何运行产物）**：
   ```sh
   .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_error_decomposition.py
   ```
   输出：[`error_decomposition_summary.json`](error_decomposition_summary.json) 与分析报告 [`ERROR_DECOMPOSITION.zh-CN.md`](ERROR_DECOMPOSITION.zh-CN.md)。
5. **直接 6h（174 帧）端点预测与冻结 H6 迭代展开对比（方案 B `H6-DIRECT`，已完成，未改动冻结运行产物）**：
   ```sh
   .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_direct_6h_card.py
   ```
   输出：[`direct_6h_results.json`](direct_6h_results.json) 与分析报告 [`DIRECT_6H_RESULTS.zh-CN.md`](DIRECT_6H_RESULTS.zh-CN.md)。
6. **严格因果慢基线纠偏（C2）与慢均值增强重拟合（C1）（方案 C `H6-TONIC`，已完成，未改动冻结运行产物）**：
   ```sh
   .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_tonic_slow_baseline_card.py
   ```
   输出：[`tonic_slow_baseline_results.json`](tonic_slow_baseline_results.json) 与分析报告 [`TONIC_BASELINE_RESULTS.zh-CN.md`](TONIC_BASELINE_RESULTS.zh-CN.md)。
7. **PCA 正交补低秩慢读出增广与耦合 VAR(2) 展开（方向 1 `H6-SLOW-SUBSPACE`，已完成，未改动冻结运行产物）**：
   ```sh
   .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_slow_subspace_card.py
   ```
   输出：[`slow_subspace_results.json`](slow_subspace_results.json) 与分析报告 [`SLOW_SUBSPACE_RESULTS.zh-CN.md`](SLOW_SUBSPACE_RESULTS.zh-CN.md)。
8. **短记忆阻尼因果纠偏、漂移协方差膨胀与联合对照（方向 2 `H6-DAMPED-DEBIAS`，已完成，未改动冻结运行产物）**：
   ```sh
   .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_damped_debias_card.py
   ```
   输出：[`damped_debias_results.json`](damped_debias_results.json) 与分析报告 [`DAMPED_DEBIAS_RESULTS.zh-CN.md`](DAMPED_DEBIAS_RESULTS.zh-CN.md)。

9. **晚期路径 $W_{4:6}$ 方法复验与 $W_{6:8}$ 外推压力测试（`H6-LATE-PATH-REPLICATION`，已完成，未改动冻结运行产物）**：
   ```sh
   .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_late_path_replication_card.py
   ```
   输出：[`late_path_replication_results.json`](late_path_replication_results.json)、每折 49 数组算子档案 [`late_path_models/`](late_path_models) 与分析报告 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md)。

10. **`C0` 222 维驱动基底匹配对照与 `RRR_perp`-PCA 子空间诊断（`H6-C0-DRIVER-BASIS`，已完成，未改动冻结运行或算子档案）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c0_driver_basis_card.py
    ```
    输出：[`c0_driver_basis_results.json`](c0_driver_basis_results.json)，分析已合并写入 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md)。

11. **`C1` 冻结均值的多步 $\kappa Q$ 校准（`H6-C1-MULTISTEP-CALIBRATION`，已完成，尺度校准收益不稳定，未改动冻结运行或算子档案）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c1_multistep_calibration_card.py
    ```
    输出：[`c1_multistep_calibration_results.json`](c1_multistep_calibration_results.json)，分析已合并写入 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md)。

12. **`C2` 2×2 晚期 RRR 目标 × 严格因果过去基线扣除析因实验（`H6-C2-LATE-TARGET-BASELINE`，已完成，作为负结果结案，未改动冻结运行或算子档案）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c2_late_target_baseline_card.py
    ```
    输出：[`c2_late_target_baseline_results.json`](c2_late_target_baseline_results.json)（仅存配置与评分）。

13. **`C3` 同设置显式慢基线 $m_t$ 有/无干净配对消融实验（`H6-C3-EXPLICIT-SLOW-BASELINE-ABLATION`，已完成，完整共享算子已落盘至 `c3_models/`）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c3_slow_baseline_ablation_card.py
    ```
    输出：[`c3_slow_baseline_ablation_results.json`](c3_slow_baseline_ablation_results.json) 与 10 折完整 `.npz` 算子档案 [`c3_models/`](c3_models)，分析与 18 项单元测试校验已写入 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md) 与 [`tests/test_h6_controls.py`](tests/test_h6_controls.py)。

14. **`C4`（Path 1）冻结原坐标下严格开环 Zero-DC 外生 $q^{\text{hp}}$ 与半参数 3D Itô SDE（`H6-C4`，已完成，完整算子已落盘至 `c4_models/`）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c4_zero_dc_exogenous_card.py
    ```
    输出：[`c4_zero_dc_exogenous_results.json`](c4_zero_dc_exogenous_results.json) 与 10 折完整 `.npz` 算子档案 [`c4_models/`](c4_models)（使用 [`physics/stochastic_process.py`](../../physics/stochastic_process.py) 的 `ControlledSDE`）。

15. **`C5`（Path 2）因果 Huber 一致慢锚状态分解与多尺度 `VAR(2)` vs Itô SDE 对照（`H6-C5`，已完成，完整算子已落盘至 `c5_models/`）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c5_ito_consistent_state_card.py
    ```
    输出：[`c5_ito_consistent_state_results.json`](c5_ito_consistent_state_results.json) 与 10 折完整 `.npz` 算子档案 [`c5_models/`](c5_models)；Part A 审计状态与半群一致性，Part B 对比 `VAR(2)` 与 `ControlledSDE` 在 $h=29$、`dt=5/4`、`dt=1` 尺度及耦合重建原空间表现，完整分析与 20 项单元测试校验见 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md) 与 [`tests/test_h6_controls.py`](tests/test_h6_controls.py)。

16. **`C6` 评估设定尝试、内层门控慢快融合与半群对齐连续 `dt=1` Itô 生成元（`H6-C6`，已完成，完整算子已落盘至 `c6_models/`；含审计更正说明）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c6_gated_multiscale_ito_card.py
    ```
    输出：[`c6_gated_multiscale_ito_results.json`](c6_gated_multiscale_ito_results.json) 与 10 折完整 `.npz` 算子档案 [`c6_models/`](c6_models)。

17. **`C7` 预注册两阶段对照：留一动物/逐任务无跨折污染重选 Step 3、统一校准估计量与 Itô/FP 分布检验（`H6-C7`，已完成，完整算子已落盘至 `c7_models/`）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c7_clean_redesign_card.py --stage all
    ```
    先锁定 [`C7_DESIGN.zh-CN.md`](C7_DESIGN.zh-CN.md) 判据后再分阶段运行：`--stage inner` 输出 [`c7_inner_design_scan.json`](c7_inner_design_scan.json)（含严格 `loocv_selection` 与 `per_task_adaptive_selection`），`--stage test` 输出 [`c7_clean_redesign_results.json`](c7_clean_redesign_results.json) 与 10 折 `.npz` 档案 [`c7_models/`](c7_models)。

18. **`C8` 冻结模型的零噪声混合最小消融（`H6-C8`，已完成）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c8_zero_noise_blend_card.py
    ```
    输出：[`c8_zero_noise_blend_results.json`](c8_zero_noise_blend_results.json)；固定已训练的 `C4`/`C5` 漂移与 `C6` 门控权重，关闭扩散与慢锚随机项，按动物比较零噪声确定性混合 vs 随机混合粒子均值及强参照（`VAR2_rec`, `Arm4_fullY`），完整分析与回归校验见 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md)。

19. **`C9` 因果快慢分解 + 自我包含隐状态 $z_t$ + Kimi-Delta 在线 TTT（`H6-C9`，已完成）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c9_self_contained_kimi_ttt_card.py
    ```
    输出：[`c9_self_contained_kimi_ttt_results.json`](c9_self_contained_kimi_ttt_results.json)；执行 $2\times 2$ 正交四臂检验（冻结 `3D` vs 谱带投影 `SelfZ` $z_t=[s_t, h_t]$，配对冻结骨干 vs 严格因果 Kimi-Delta 快权重擦写及在线门控 TTT），同时报告 8 步闭合/自治隐能量比与余弦/$R^2$ 诊断，完整结果见 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md)。

20. **`C10` SNR 谱带与 6 步闭环自洽 $z_t$ + 全状态双门控 Kimi-Delta 在线 TTT（`H6-C10`，已完成）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c10_closed_loop_fullz_ttt_card.py
    ```
    输出：[`c10_closed_loop_fullz_ttt_results.json`](c10_closed_loop_fullz_ttt_results.json)；以信噪比自适应谱下界（$\sigma_{\text{noise}}=0.25, \sigma_{\text{full}}=0.55$）与 6 步闭环展开对齐修复低信噪比隐模态噪声膨胀，并引入全状态 $(W_u^{(s)}, W_u^{(h)})$ Kimi-Delta 擦写及因果在线双门控 $(\alpha_u, \zeta_u)$；完整逐动物结果见 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md)。

21. **`C11` 解析 6 步闭环读出 `C_sh` + Kimi Surprise 松弛门控 + 6H 自验证快速权重（`H6-C11`，已完成）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c11_closed_loop_surprise_ttt_card.py
    ```
    输出：[`c11_closed_loop_surprise_ttt_results.json`](c11_closed_loop_surprise_ttt_results.json)；将 `C_sh` 替换为精确 6 步线性 Jacobian 级联解析 $18\times 18$ Cholesky 岭回归（带非线性闭环不劣校验），对因果门控引入带死区（`surp_thresh=0.25`）的漂移 surprise 先验松弛与真实 `in_cal → in_val` 锚点选参，并对快速权重 $(W_s, W_h)$ 施加零初值信任（`prior_weight_val=0.0`）的 6H 自验证门控 $\beta_{\text{ttt},u}$；完整逐动物结果见 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md)。

22. **`C11b` 高先验上界修正与外部 15 条记录分层复核（`H6-C11b` & `Blind`，已完成因果修复复核）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c11b_surprise_prior_blind_card.py --stage c11b
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c11b_surprise_prior_blind_card.py --stage blind
    ```
    输出：[`c11b_surprise_prior_results.json`](c11b_surprise_prior_results.json) 与 [`c11b_blind_external_results.json`](c11b_blind_external_results.json)（审计修复 `d_scale_beta` 前视依赖并重跑复核后 `protocol_sha256: 852448cf8095de77d8e9709b89e573ca1640c3e9c75b79e90b99e81d4131c264`，数值偏差 `0.000e+00`）；以 `KAPPA_PRIOR ∈ {4, 16}`、`TAU_GATE=2.0`、`SURP_THRESH=0.50` 结合 `"step1"` 防过拟合读出在基准 `2,4,5,6,7` 收敛后冻结超参网格，并在全部 **15 条外部 Toyoshima 记录**（清醒 6 只独立动物 + 麻醉 8 只动物，按物理步 $H_{\text{step}}=\operatorname{round}(5.0\cdot f_s)$ 端到端重训）按 `anesthesia` 分层评测；完整逐动物结果见 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md)。

23. **`C12` 正交 $D_{\text{mean}}$ / $V_{\text{cen}}$ 中心化突发门控保护 + 先验遗憾滤波、因果审计修复与分层验证（`H6-C12` & `Blind`，已完成）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c12_inphase_structural_ttt_card.py --stage c12
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c12_inphase_structural_ttt_card.py --stage blind
    ```
    输出：[`c12_inphase_structural_results.json`](c12_inphase_structural_results.json) 与 [`c12_blind_external_results.json`](c12_blind_external_results.json)（审计移除 `d_scale_beta` 前视依赖改用 $v+6H \le u$ 因果前缀均值并全量重跑，新锁定 `protocol_sha256: 9cc12bce81dce447a9fb9ece04d53c67eb21a306c3edd3992c9c97bd603377ab`，前后 `tr(S_E)` 数值差 `0.000e+00`）；在线计算 9D 误差矢量 EWMA 将总误差分解为慢漂移 $D_{\text{mean}}=\|\bar{e}\|^2$ 与中心化突发 $V_{\text{cen}}=\max(L-D_{\text{mean}},0)$，在 $b_{\text{cen}} > 3.2$ 时对先验尺度做三次方突发防护并结合先验遗憾滤波，使基准 `2, 4, 5, 6, 7` 实现 `Arm4 < Arm1` **5/5**（含动物 `6` `-0.0241`、动物 `5` `-0.2186`），在清醒外部样本 `19_fold_1` 将 `Arm3` 相对 `Arm2` 的突发反冲由 `+0.7073` 大幅缓解至 `+0.1296`（`Arm4` `+0.0255`，未超越 `Arm2` `12.5280`）；分组件在清醒层呈现 `Arm3 < Arm2` `0/6`、`Arm4 < Arm1` `3/6`，麻醉层呈现 `Arm3 < Arm2` `6/8`、`Arm4 < Arm1` `8/8`，支持工况相关预测适应性而非统一控制动力学。

24. **`C13` 门控 × TTT 3×2 析因消融与 `C14` 状态无关因果偏差 vs 快权重对照（已完成）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c13_gate_ttt_factorial_card.py --stage all
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c14_bias_vs_ttt_card.py --stage all
    ```
    输出：[`c13_benchmark_factorial_results.json`](c13_benchmark_factorial_results.json)、[`c13_external_factorial_results.json`](c13_external_factorial_results.json) 与 [`c14_benchmark_bias_vs_ttt_results.json`](c14_benchmark_bias_vs_ttt_results.json)、[`c14_external_bias_vs_ttt_results.json`](c14_external_bias_vs_ttt_results.json)。`C13` 将 `gamma_surp` 从 $\zeta,\beta$ 解耦后证实：在麻醉层与基准集上，`C12` 结构门相对普通正则 `PlainEWMA` 均无实质中位数增量（麻醉 `Struct+TTT − Plain+TTT` 中位数 `+0.0000`，`Plain+TTT − Arm1` 已 `8/8` `-5.96%`），清醒层则 `Fixed (Arm2)+TTT` `6/6` 全面优于两类自适应 $\alpha$ 门；但 `TTT` 在固定与普通门上均带来稳定 `-1.6% ~ -1.85%` 增量并触发 `C14`。`C14` 进一步表明同参数一步因果偏置（`k=[1.0]`）在麻醉层获得 `TTT` 总 `tr(S_E)` 净收益的 `75.6%–82.6%`（`D_mean` 降幅比达 `103.3%–113.3%`）但抬高中心化误差，状态键 `k(s,ds)` 改善误差权衡并在 `Track B` 稳定胜出 `6/8 ~ 8/8`。

25. **`C15` 阶段三第一批外推分析验证：`RawRandi_PumpProbe`（导出荧光后因果处理，带质量条件筛选）与 `HF_Kaplan2020`（已完成）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c15_long_cohort_batch1_card.py --cohort kaplan2020
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c15_long_cohort_batch1_card.py --cohort randi_raw --randi-stratum top26 --opto-mode valid_pulse
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c15_long_cohort_batch1_card.py --cohort randi_raw --randi-stratum clean14 --opto-mode none
    ```
    输出：[`c15_batch1_hf_kaplan2020.json`](c15_batch1_hf_kaplan2020.json)（`n=19` 记录, `3.003 Hz`）、[`c15_batch1_raw_randi_top26_valid_pulse.json`](c15_batch1_raw_randi_top26_valid_pulse.json)（`n=26` 记录, `2.0 Hz`, 导出荧光输入后严格因果处理 + 回顾后缀质量筛选）与 [`c15_batch1_raw_randi_clean14_none.json`](c15_batch1_raw_randi_clean14_none.json)（`n=14` 记录无外驱对照）。以物理 5s 步长 $H_{\text{step}}$、`half_period = inf`（禁用虚假周期谐波）及严格前缀通道筛选评估 `45` 条非 Toyoshima 长轨迹记录。

26. **`C16` 阶段三第二批外推分析验证：`HF_Nichols2017`（2×2 睡眠/觉醒品系分层）、`HF_Venkatachalam2024`（高通道长时序）与 `RawRandi` 子空间维数对照（已完成）**：
    ```sh
    .venv/bin/python -u experiments/toyoshima_rollout_h6_round/h6_c16_long_cohort_batch2_card.py --stage all
    ```
    输出：[`c16_batch2_hf_nichols2017.json`](c16_batch2_hf_nichols2017.json)（`n=44` 记录, `1080 s`）、[`c16_batch2_hf_venkatachalam2024.json`](c16_batch2_hf_venkatachalam2024.json)（`n=22` 记录, `1830 s`, `185–189` 通道）与 [`c16_batch2_randi_subspace_diag.json`](c16_batch2_randi_subspace_diag.json)（`clean14` 上 `d_h ∈ {3, 8}` 与 `VAR2_raw_kD` $k \in \{3,6,12,24\}$ 严格同目标对照）。两批次累计检验 `111` 条非 Toyoshima *C. elegans* 记录；全部 **46 项**单元测试位于 [`tests/test_h6_controls.py`](tests/test_h6_controls.py)，完整逐卡细表见 [`LATE_PATH_REPLICATION_RESULTS.zh-CN.md`](LATE_PATH_REPLICATION_RESULTS.zh-CN.md)，**阶段 I–III 定量总结与审慎定稿见 [`STAGE_I_TO_III_FINAL_TECHNICAL_REPORT.zh-CN.md`](STAGE_I_TO_III_FINAL_TECHNICAL_REPORT.zh-CN.md)**。
27. **`C17` 阶段 IV 线性双分支慢快对照（探索性）**：Fold 2 / W46 的新臂与已保存旧臂配对结果见独立报告 [`C17_LINEAR_SLOW_FAST_RESULTS.zh-CN.md`](C17_LINEAR_SLOW_FAST_RESULTS.zh-CN.md)；阶段 I–III 定稿正文保持不变。
28. **`C18` 慢锚漂移观测器（Fold 2，探索性）**：冻结设计见 [`C18_DESIGN.zh-CN.md`](C18_DESIGN.zh-CN.md)，正式结果见 [`C18_ANCHOR_DRIFT_RESULTS.zh-CN.md`](C18_ANCHOR_DRIFT_RESULTS.zh-CN.md)，权威 v2 分组索引为 [`c18_fold2_results/c18_anchor_observer_results.json`](c18_fold2_results/c18_anchor_observer_results.json)。
29. **`C19` 低秩残差读出（Fold 2，W46，探索性）**：140/140 任务完成，结果、配对对照与解释边界见 [C19 正式报告](C19_LOW_RANK_RESIDUAL_RESULTS.zh-CN.md)；冻结方案见 [C19 设计卡](C19_DESIGN.zh-CN.md)，执行脚本为 [h6_c19_low_rank_residual_card.py](h6_c19_low_rank_residual_card.py)，权威分组索引为 [c19_fold2_results/c19_low_rank_residual_results.json](c19_fold2_results/c19_low_rank_residual_results.json)。
30. **`C19b` 低秩非线性残差尺度修复与纯状态消融（Fold 2，W46）**：修复 `col 21`（`alpha_u`）标准化爆炸并扩展正则网格、加入 `ZOnly/ZOnlyNoInt` 对照（140/140 任务完成），确立低秩静态非线性残差阴性定论；脚本 [h6_c19b_low_rank_residual_fix_card.py](h6_c19b_low_rank_residual_fix_card.py)，索引 [c19b_fold2_results/c19b_low_rank_residual_fix_results.json](c19b_fold2_results/c19b_low_rank_residual_fix_results.json)。
31. **`C18b` 成熟残差在线偏置追踪器（Fold 2，W46/W68）**：直接追踪已落地 6H/1H 真实观测预测残差并配零初值信任 6H 自验证门（140/140 任务完成），以纯闭式线性体系在 4/6 外部队列反超归档 `OrdTTT`；脚本 [h6_c18b_matured_bias_tracker_card.py](h6_c18b_matured_bias_tracker_card.py)，索引 [c18b_fold2_results/c18b_matured_bias_tracker_results.json](c18b_fold2_results/c18b_matured_bias_tracker_results.json)。
32. **`C20` 全 6 队列严格因果 9D 概率校准与事件锁定诊断（Fold 2，W46）**：Part A（140/140 任务）验证 `fit`-only 9D 协方差 + `final.cal` 温度 + `v+6H<=u` 在线方差缩放；Part B（`RawRandi clean14`）诊断无符号标量脉冲事件锁定瓶颈；脚本 [h6_c20_probabilistic_and_event_locked_card.py](h6_c20_probabilistic_and_event_locked_card.py)，索引 [c20_fold2_results/c20_probabilistic_calibration_results.json](c20_fold2_results/c20_probabilistic_calibration_results.json) 与 [c20_fold2_results/c20_event_locked_randi_results.json](c20_fold2_results/c20_event_locked_randi_results.json)。
33. **`C21` & `C21b` `RawRandi` 目标感知零样本光遗传预测与因果概率校准闭环（Fold 2，`clean14` & `top26`）**：以严格 `fit-only` 白化载荷 $\mathbf{v}_k = \text{components}[k]/\sqrt{\lambda}$ 配合 12 标量各向同性滞后核，在 ~87.5% 未见神经元上解锁定向诱发响应预测及 `W_46 / W_24` 四维概率收益；脚本 [h6_c21_target_aware_opto_card.py](h6_c21_target_aware_opto_card.py) / [h6_c21b_opto_probabilistic_card.py](h6_c21b_opto_probabilistic_card.py)，索引 [c21_fold2_results/c21_target_aware_opto_results.json](c21_fold2_results/c21_target_aware_opto_results.json) 与 [c21_fold2_results/c21b_opto_probabilistic_results.json](c21_fold2_results/c21b_opto_probabilistic_results.json)。
34. **阶段 IV 定量汇报与技术定稿（`C17–C21b`）**：全系列阶段 IV 权威汇总、架构定稿、全量验证表与 SHA-256 指纹总账见 [STAGE_IV_FINAL_TECHNICAL_REPORT.zh-CN.md](STAGE_IV_FINAL_TECHNICAL_REPORT.zh-CN.md)（联合阶段 I–III 门禁共计 `65 passed in 42.51s`）。
35. **`C22` 目标验证审计结果**：[报告](C22_TARGET_VALIDATION_AUDIT_RESULTS.zh-CN.md)。
36. **`C23` 等变迁移设计（仅设计）**：[设计](../../C23_EQUIVARIANT_TRANSFER_DESIGN.zh-CN.md)。
37. **`C23` 记录级迁移回顾性探索（已执行，非动物层确认）**：[正式报告](C23_RECORD_TRANSFER_RESULTS.zh-CN.md)、[正式 JSON](c23_transfer_results/c23_record_transfer_results.json)；22/26 条通过前缀元数据门、22/22 完成计分，身份与时钟限制见报告。
