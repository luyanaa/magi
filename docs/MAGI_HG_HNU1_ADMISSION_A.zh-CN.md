# HNU1-A 轻量化预处理与因果准入探针（HNU1-A Admission Probe）

- 关联结果归档：[hnu1_admission_a_v1_results.json](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/results/magi_hg/hnu1_admission_a_v1_results.json)
- 探针脚本：[hnu1_admission_probe.py](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/experiments/magi_hg_round/hnu1_admission_probe.py)
- 状态：`scored = false`、`retrospective = true`、`promotion = "none"`（仅验证空间配准、Schaefer-100 覆盖与 Level-2 因果性，不对目标模型评分）。

## 1. 核心裁决

**准入裁决：`GO_HNU1_B_C`**。

在跳过 `Outputs/denoise`、不依赖本地 ANTs/FSL 二进制的前提下，基于 `fcp-indi` 的 fMRIPrep 解剖资产（`from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5` + `desc-brain_mask.nii.gz`）、原始 BIDS `bold.nii.gz` 与首帧 $t=0$ 6-DOF 刚体对准，已稳定打通 MNI152 1mm Schaefer-100 到原始 EPI 空间的因果投影链路：

- 全部 4 个探针扫描（`sub-0025427`、`sub-0025428` 各 `ses-1` / `ses-2`，shape 均为 `64×64×43×300`）满足 4 项硬门槛：
  - `covered_parcels_ge5vox = 100/100`（门槛 `>= 95/100`）；
  - `epi0_vs_t1mask_dice_after_rigid` 达 `0.8926–0.9003`（门槛 `>= 0.70`）；
  - `schaefer_vs_aparcaseg_cortex_dice` 达 `0.5589–0.5735`（门槛 `>= 0.50`）；
  - `level2_future_impulse_max_leak_pre200 = 0.0`（门槛严格 `0.0`）。
- 磁盘控制：单次流式下载至 `/tmp` 并在 `finally:` 中立即删除，4 次扫描累计传输 `415,466,438` 字节（约 `396.2 MiB`），结束后 `/tmp/hnu1_*` 零残留。

## 2. 技术实现核查点

1. **ITK `.h5` 复合变换核查**：读取 `TransformGroup/0`（`CompositeTransform_float_3_3`）、`TransformGroup/1`（`DisplacementFieldTransform_float_3_3`，shape `(193, 229, 193, 3)`）及 `TransformGroup/2`（`AffineTransform_float_3_3`），直接在纯 NumPy/SciPy 中按 ITK 物理坐标（LPS）逆向复合映射 `Schaefer2018_100Parcels_7Networks_order_FSLMNI152_1mm.nii.gz` 到被试 `T1w` 空间，`schaefer_inside_t1_brain_frac` 分别为 `0.9844`（`sub-0025427`）与 `0.9849`（`sub-0025428`）。
2. **Level-1/Level-2 因果性**：仅使用各 run 首帧 $t=0$ 与 `T1w` 脑掩模做 6-DOF 刚体配准（不使用后续任何帧）；逐区时间序列只做前向因果缩放，在 $t \ge 200$ 注入 `+1e5` 未来脉冲后，$t < 200$ 的最大变化严格为 `0.0`。

## 3. 逐扫描实测指标与 MRIQC 对照

| Subject | Session | 覆盖脑区 ($\ge 5$ vox) | 最小体素 / 中位体素 | EPI$_0$-T1 Dice (配准前 $\to$ 配准后) | 刚体平移量 (mm) | aparcaseg 皮层 Dice | 因果 tSNR (post-$t_0$) vs MRIQC tSNR | MRIQC `fd_mean` / `dummy_trs` | 未来脉冲预泄漏 |
|---|---|---|---|---|---|---|---|---|---|
| `sub-0025427` | `ses-1` | `100/100` | `55 / 190.5` | `0.7724 -> 0.8982` | `14.93` | `0.5735` | `74.51` vs `75.44` | `0.0503` / `1` | `0.0` |
| `sub-0025427` | `ses-2` | `100/100` | `57 / 191.5` | `0.8883 -> 0.8961` | `1.28` | `0.5727` | `71.05` vs `74.16` | `0.0659` / `1` | `0.0` |
| `sub-0025428` | `ses-1` | `100/100` | `62 / 207.0` | `0.7848 -> 0.9003` | `19.32` | `0.5589` | `91.35` vs `92.54` | `0.0454` / `2` | `0.0` |
| `sub-0025428` | `ses-2` | `100/100` | `63 / 202.0` | `0.8749 -> 0.8926` | `3.47` | `0.5651` | `105.14` vs `107.95` | `0.0378` / `1` | `0.0` |

*注*：两个 `ses-1` 原始序列存在 `14.93 mm` 与 `19.32 mm` 的头位/坐标系偏移，刚体配准将其 EPI$_0$-T1 掩模 Dice 从 `0.77–0.78` 拉升至 `0.898–0.900`，证明首帧 6-DOF 因果配准步骤不可或缺。

## 4. 对 Wave 2 (`HNU1-B/C` 与 `HNU1-R`) 的准入结论

1. **跳过 `Outputs/denoise` 的原位重建路线可行**：不需本地安装 ANTs/FSL，也不用一次缓存全部 300 scans，可按流式单扫描方式在 `HNU1-B/C` 中提取原生前缀安全的 Schaefer-100 时间序列与首帧运动/去噪特征（例如首帧对齐 + 在线因果投影）。
2. **需注意 `dummy_trs`**：MRIQC 报告 `dummy_trs` 为 `1–2` TR，且各扫描耗时仅 `17.4–19.1s/scan`；在 `HNU1-B/C` 制定因果预处理规范时，需明确跳过初始未稳态 TR（例如固定前 2 TR 不计入统计或显式因果初始化）并保持前缀隔离。
