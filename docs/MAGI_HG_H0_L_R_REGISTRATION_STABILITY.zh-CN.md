# MSC H0-L-R 因果注册稳定性诊断

日期：2026-12-12  
分支：`exp/magi-v2-sync-objective`  
结果归档：`results/magi_hg/h0_l_registration_stability_v1_results.json`  
归档 SHA-256：`ceb405306c22fa690e617de1d41c4e2afdebaf189b26cd24823b775419f82550`  
状态：**诊断完成；诊断-only；不评分、不晋级；原始 H0-L 轴仍 HOLD。**

## 1. 结论

| 判定项 | 结果 | 证据 |
|---|---:|---|
| R1 多种子 causal estimator 全队列验证 | **否** | 16/20 `stable_pass`，4/20 `unstable` |
| R1 存在任意不稳定 run | **是** | MSC01 ses-func06、ses-func09、ses-func10；MSC02 ses-func10 |
| R0 centroid-zero 对初始化敏感 | **是** | 5/20 `unstable` |
| R0 表现为稳定失败型 | **否** | 0/20 `stable_fail` |
| 原始 H0-L 结论 | **不改写** | partial-order stage-0 veto 保持 |

**核心解释：** H0-L 失败不能归因于“所有初始化都会稳定失败”；R0/R1 都在多数 run 达到 `stable_pass`。但 causal registration 并非完全 estimator-robust：20 个 run 中 R1 有 4 个不稳定，R0 有 5 个不稳定，且主要发生在被试尾部时间点或特定早期帧删除。

## 2. 独立审计

独立脚本没有调用驱动代码，而是只读取归档中的压缩 foreground masks、affine、完整 rigid pose（matrix/center/translation/offset），重新计算：

- 冻结种子选择（metric 1e-12 tie tolerance + 固定种子顺序）
- atlas 完整性（100 labels、每 label ≥10 voxels）
- LPS 物理点集与刚体位移
- 单帧删除翻转
- R1 full-reference seed-consensus competing minima
- R0/R1 分类和 cohort 计数

结果：**通过，0 个错误**。重算计数与归档完全一致：

| 规则族 | stable_pass | stable_fail | unstable |
|---|---:|---:|---:|
| R1 principal-axis seeds | 16 | 0 | 4 |
| R0 centroid-zero | 15 | 0 | 5 |

传输审计：**46 个回执**。模板 6 个 whole-object GET；20 个 BOLD 对象均严格 `HEAD → GET`，每个 GET 只有一次 attempt，无重复/重试；全部 status 200。总接收字节 **2,369,514,213 B**（约 2.37 GB），其中 BOLD HEAD 申报对象字节合计 2,367,688,967 B。所有对象均限于 `sub-MSC01/MSC02`、`/func/`、`ses-func01..10`；未保留图像或逐帧信号。

## 3. 每 run 分类与几何幅度

位移单位 mm；`R0−R1 disp` 是 full reference 上两种估计器的最大刚体位移，`gap` 是 R1 best metric − R0 metric。

| run | R0 | R1 | R0 删除最大位移 | R1 删除最大位移 | R0−R1 disp | gap |
|---|---|---|---:|---:|---:|---:|
| MSC01 ses-func01 | stable_pass | stable_pass | 7.17 | 13.33 | 0.00 | 0 |
| MSC01 ses-func02 | **unstable** | stable_pass | 20.07 | 203.50 | 9.53 | -0.00687 |
| MSC01 ses-func03 | stable_pass | stable_pass | 11.69 | 9.23 | 0.00 | 0 |
| MSC01 ses-func04 | stable_pass | stable_pass | 10.32 | 9.59 | 9.05 | -0.00345 |
| MSC01 ses-func05 | stable_pass | stable_pass | 6.46 | 7.57 | 5.19 | -0.00387 |
| MSC01 ses-func06 | **unstable** | **unstable** | 10.06 | 14.48 | 9.46 | -0.00254 |
| MSC01 ses-func07 | **unstable** | stable_pass | 9.18 | 16.22 | 0.00 | 0 |
| MSC01 ses-func08 | stable_pass | stable_pass | 15.33 | 8.24 | 0.00 | 0 |
| MSC01 ses-func09 | stable_pass | **unstable** | 7.24 | 7.90 | 6.85 | -0.00036 |
| MSC01 ses-func10 | **unstable** | **unstable** | 12.40 | 214.31 | 14.16 | -0.0318 |
| MSC02 ses-func01–09 | stable_pass | stable_pass | 3.25–10.42 | 3.25–14.34 | 0.00 | 0 |
| MSC02 ses-func10 | **unstable** | **unstable** | 7.47 | 7.47 | 0.00 | 0 |

注意：大位移本身不是 `unstable` 的判据；判据是 atlas 完整性翻转或 R1 consensus competing minimum。若干 `stable_pass` run 的删除位移仍较大，说明 deletion sensitivity 的幅度高但没有跨越完整性判据。

## 4. 不稳定机制

| run | 规则族 | 机制 | 关键证据 |
|---|---|---|---|
| MSC01 ses-func02 | R0 | 删除翻转 | omit_4、omit_16；最大位移 20.07 mm |
| MSC01 ses-func06 | R0 | 删除翻转 | omit_8；最大位移 10.06 mm |
| MSC01 ses-func06 | R1 | 删除翻转 | omit_8；最大位移 14.48 mm；consensus 通过 |
| MSC01 ses-func07 | R0 | 删除翻转 | omit_20；最大位移 9.18 mm |
| MSC01 ses-func09 | R1 | seed consensus 失败 | centroid_zero 与 best 的 metric gap 0.000362 ≤ 0.001，但刚体位移 6.85 mm > 2 mm |
| MSC01 ses-func10 | R0 | 删除翻转 | 10 个删除帧翻转；最大位移 12.40 mm |
| MSC01 ses-func10 | R1 | 删除翻转 | omit_14；最大位移 214.31 mm |
| MSC02 ses-func10 | R0 | 删除翻转 | omit_16；最大位移 7.47 mm |
| MSC02 ses-func10 | R1 | 删除翻转 | omit_16；最大位移 7.47 mm |

因此 R1 的 4 个不稳定不是单一机制：3 个来自逐帧删除导致的完整性翻转，1 个来自 competing minimum。特别是 MSC01 ses-func09 表明 frozen Mattes metric 近并列时，几何位姿仍可显著不同。

## 5. 对 H0-L 诊断问题的回答

原问题：H0-L 的 stage-0 rejection 是否由 centroid-zero 初始化敏感性造成？

- **R0 确实对初始化敏感**：5/20 run 在单帧删除下发生完整性翻转。
- **但这不是稳定失败型解释**：没有任何 run 是 `stable_fail`，也没有证据表明所有初始化一致失败。
- **R1 多种子不能声明全队列 causal-validated**：16/20 稳定通过，但 4/20 仍不稳定。
- 所以该诊断支持“注册估计存在局部不稳定/初始化敏感”，但不支持用注册敏感性直接改写 stage-0 partial-order veto；veto 仍保持。

## 6. 执行与中止透明披露

在最终成功执行前有两次受控中止：

1. 第一次已完成 1/20 个对象，发现 pose center 未归档，不能独立复算几何；主动中止。消耗约 1 个 BOLD GET（约 118.8 MB）+ 20 个对象 HEAD + 模板/redirect GET。
2. 第二次未输出 stdout、未完成任何 BOLD 对象，进一步发现 foreground mask/affine 未归档；主动中止。主要消耗模板 GET，可能有至多一个对象 HEAD。

两次中止产生的均为 0 字节未完成占位文件，均已删除；不计入最终归档；未保留图像或逐帧信号。最终完整执行为单独一次，归档内记录全部 46 个回执。

## 7. 可追溯性

- 驱动哈希、协议哈希均嵌入结果归档并由独立审计复核。
- 压缩 mask 编码：`packbits`（C-order）→ zlib level 9 → base64；只表示 foreground 体素索引，不含强度。
- `promotion: none`、`scored: false`、`diagnostic_only: true`、`original_axis: HOLD` 均经审计确认。

## 8. 下一步决策选项

1. **接受 veto 保持**：把 H0-L-R 作为解释性负结果归档，不改变 stage-0。
2. **机制追踪**：仅针对 4 个 R1 不稳定 run 做无需新图像访问的归档内几何解剖，区分 pose 发散、mask 拓扑变化与 atlas support 边缘效应。
3. **方法学修订（非本诊断范围）**：若未来要恢复 causal registration 轴，需要新的预注册协议；不能用本结果事后放宽既有阈值。
