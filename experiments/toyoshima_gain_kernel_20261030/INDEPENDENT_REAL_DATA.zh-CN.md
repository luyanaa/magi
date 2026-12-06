# 独立真实数据数值审计（INDEPENDENT_REAL_DATA）

状态：**独立数值复核完成；修正验证器缺陷后重跑，0 failures。**
本文件只记录技术性数值复核证据。它**不是**独立动物队列/实验室重复，**不**给出任何科学假设接受/拒绝、全局通过、群体 p 值或置信区间。

- 审计脚本（本目录自有）：`independent/real_data_audit.py`
  SHA-256 `5a5fbd0893ffeb6c57dd5c0664ad46b71cab0d6134250780ab048954f72ea3eb`
- 审计结果：`independent/real_data_audit.json`
  SHA-256 `f9f14a3fb32f6971c3ccc50f6b38ca8b917ded19d62ce55be1bd55fe1f8014db`
- 生成时间（UTC）：2026-10-29T21:38:25Z（本机 2026-10-30 06:38）
- 解释器/环境：仓库字面 `.venv/bin/python`（3.11.17，NumPy 2.4.6）；
  `PYTHONDONTWRITEBYTECODE=1`、`OPENBLAS_NUM_THREADS=VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`；
  未使用保留的 eval 运行时。
- 复现命令（全量，约 6 秒，退出码 0）：
  ```bash
  cd experiments/toyoshima_gain_kernel_20261030
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
    ../../.venv/bin/python independent/real_data_audit.py
  ```
- 验证器自检（写出永久回归收据，退出码 0）：
  ```bash
  ... independent/real_data_audit.py --selfcheck
  # independent/audit_history/regression_mdiff.json
  ```
- 冒烟证明（子集 CLI，退出码 0）：
  ```bash
  ... independent/real_data_audit.py \
      --only primary20/sample_2,row_clock_all24_far_only/sample_3 \
      --skip-integrity --no-canonical --skip-archive --out /tmp/real_data_audit_smoke.json
  # {"cases":2,"deep":4,"failures":0}
  ```
  冒烟命令实际覆盖 2 个**不同** case：`primary20/sample_2`（深度 C1a ASEL、C1b ASER、C3 BAGL）
  与 `row_clock_all24_far_only/sample_3`（深度 S1 ASER）；全量命令实际覆盖 **44 个不同 case**
  （primary20 20 + all24 24），两套命令均已在本机实际执行并通过（退出码 0）。

## 0. 验证器缺陷更正（重要）

**审计历史**：`independent/audit_history/` 保存了修正前的脚本、结果与本文旧版，
以及更正记录 `ERRATUM_MDIFF_FIX.json`。

- 缺陷：`_mdiff` 使用 `np.isnan(a) == np.isnan(b)` 作为“同时为 NaN”的掩码。
  对任意一对**有限**值，两侧 `isnan` 均为 `False`，表达式为 `True`，于是
  `np.where(same_nan, 0.0, |a−b|)` **把全部有限差值清零**。
- 修正前演示（已记录在 ERRATUM 中）：`[1,2] vs [1,3] → 0.0`（应为 1）；
  `[nan,1] vs [nan,3] → 0.0`（应为 2）；NaN 位置错配与形状不匹配仍返回 `inf`。
- 影响范围：所有经 `_mdiff` 的比较——校准 mean/scale、truth/known、次任务
  history/truth/common/valid、深度源拟合、校准参数、预测、缓存矩。修正前这些
  “0.0”**作废并撤回**。
- 不受影响（当时未用 `_mdiff`）：逐通道/分组 MSE·MAE 重算、matched/coverage、
  recency 直接差值、canonical 64 单元与归档汇总比较、封印/成员/供体成员检查。
- 修正后语义：形状不匹配 → `inf`；NaN 位置 XOR → `inf`；同时 NaN 忽略；
  其余任何非有限 → `inf`；否则在有限对上返回真实 `max|a−b|`；
  空数组或双方全 NaN → 0（unsupported 另行计数）。
- 永久回归（10 例，全部通过）：`independent/audit_history/regression_mdiff.json`
  （SHA-256 `b1235f348a9c524879a3cbbc242d6d0ed6ba707f8610252f15909641944a03a3`），
  并嵌入主结果 `verifier_selfcheck` 字段。

| 回归用例 | 期望 | 修正后实测 | 修正前实测 |
|---|---|---|---|
| finite_unequal `[1,2] vs [1,3]` | 1.0 | 1.0 | **0.0（错）** |
| finite_equal `[1,2] vs [1,2]` | 0.0 | 0.0 | 0.0 |
| matching_nan_plus_unequal_finite `[nan,1] vs [nan,3]` | 2.0 | 2.0 | **0.0（错）** |
| nan_placement_mismatch `[1,nan] vs [nan,1]` | inf | inf | inf |
| nan_vs_finite `[nan,1] vs [0,1]` | inf | inf | inf |
| shape_mismatch `[1,2] vs [1,2,3]` | inf | inf | inf |
| empty `[] vs []` | 0.0 | 0.0 | 0.0 |
| both_all_nan `[nan,nan] vs [nan,nan]` | 0.0 | 0.0 | 0.0 |
| infinity_rejected `[inf,1] vs [inf,1]` | inf | inf | inf |
| finite_vs_inf `[1,2] vs [1,inf]` | inf | inf | inf |

  即：旧实现只有在“两侧都不含任何有限差值可测”时恰好正确；任何真实有限差异都被清零。
- **容差未放宽**：数组 1e-12、深度参数 1e-8、深度预测 1e-8、指标 1e-9、汇总 1e-9。
  下列所有数字均为修正后**实测**值。

**补充更正（canonical 覆盖率 min/max，`ERRATUM_COVERAGE_COMPARE.json`）**：

- 旧版本文称 canonical-only 字段“280 个叙述字段”，不准确：其中 **80 个是数值**
  `record_coverage[*].valid_far_frames_min_max`（8 个 recency 单元 × 20 条记录）。
  它们此前未进入递归数值比较。
- 逐 case 的 recency 组 min/max 早在 `audit_case` 的 `recency.groups` 检查中与
  case 元数据比对并通过；缺口只在动物级 roll-up 的覆盖字段。
- 修复：per-case recency roll-up 组与 roll-up coverage 均保存
  `valid_far_frames_min_max`（无匹配通道时为 `None`）；`compare_canonical` 逐项比较
  **全部 80 对**，并要求比较对数恰为 80、任何不一致即失败；同时把 canonical-only
  字段分为数值/文本，出现任何未比较的数值字段即失败。
- 结果：**80/80 对比较，0 不一致，maxdiff 0.0**；canonical-only 字段剩余
  **200 个纯文本**（`convention`、`interpretation`、`paired_support_rule`），
  **0 个被忽略的数值字段**。
- 修复前的 post-fix 收据已保留在 `audit_history/*_PRE_COVERAGE_FIX.*`
  （脚本 `c145bbdd…`、结果 `2b4e6b5f…`、文档 `48f8ac74…`、旧勘误 `fbeda1b9…`）。

## 1. 边界

- 原始 `experiments/raw/production`、主实现 `gain_experiment.py`、`pure_core.py`、
  `protocol.json`、封印归档、旧树实验：**全部只读**。
- 未导入/未调用主拟合、主矩合并、`derived_stratified_summary.py` 或任何主聚合助手。
  唯一复用的独立助手是 `independent/verify_core.augmented_ridge_solve`（事先已存在、
  独立编写的增广最小二乘求解器），该文件未被修改。
- 未新增模型臂、未调阈值、未改协议、未重拟合封印内的任何结果。

## 2. 封印与绑定（一次性核验）

| 项目 | 实际值 | 结论 |
|---|---|---|
| `evidence_v2.tar` 字节 / SHA-256 | 753070080 / `9b77fbc2…f7a031` | 与声明一致（审计前后不变） |
| 归档成员数 | 138 | 与 `run_manifest.archive_member_index` 一致，逐一 SHA-256 重算 0 差异 |
| `inputs_v2.tar` 字节 / SHA-256 | 87572480 / `3fe4cfa5…9c56d0` | 66 个成员全部与 `input_archive_manifest_v2.json` 一致 |
| `run_manifest.json` 自身 SHA | `47f01792…d07be7` | 内部 `freeze_manifest_sha256 = b6e3fb8c…` = 磁盘实际值 |
| `freeze_manifest_v2.json` SHA | `b6e3fb8c…` | `implementation = b4ddefee…`、`input_archive = 3fe4cfa5…` 均=磁盘/归档 |
| 执行主代码 | `inputs_v2.tar:code/gain_experiment.py` = `b4ddefee…` = 磁盘 = run/freeze 记录 | 三处一致 |
| `pure_core.py` / `protocol.json` | `545efd88…` / `94a4d0cd…` | 磁盘 = 归档成员 = run/freeze 记录 |
| `run_state.json` / `run_state_complete.json` / `completion_manifest.json` | INCOMPLETE → COMPLETE，44 例，case_index SHA 一致 | 通过 |
| `progress/0001..0044` | 44 个，`last_case` 覆盖全部 44 个 case key | 通过 |

> 早前 handoff 中的 `efd384…` / `b600a39c…` / `af16db6e…` 在**实际封印字节**中不存在。
> 实际外部 manifest、freeze、run_state、归档内执行代码与当前磁盘字节互相一致，
> 19/19 绑定检查通过；这些旧值属于过期快照声明，不作为权威。

## 3. 方法（逐 case 流式，718 MB TAR 不入队列内存）

对全部 44 个 case（`primary20` 20 例 / `row_clock_all24_far_only` 24 例）逐例读取
`cases/<scenario>/sample_<id>.npz + .json`，同一份字节同时用于成员 SHA 校验。

1. **元数据/结构**：schema、scenario/路径一致、`sample_id`/`animal` 为字符串、`anesthesia`
   为整数、manifest 的 fps/first_frame/half_period/frames 一致、`N=floor((T−F)/2P)`、
   主场景 `N>=10`、all24 `N>=5`、窗口边界 `floor(F+k·2P)` 半开区间、窗口互不相交且在记录内
   （all24 元数据可声明 `guard`，若 `N>=10` 也声明完整窗口，两套逐项比对）。
2. **快照重建**：用 dataset 快照 calcium + 缓存前缀 mean/scale 重建归一化目标；
   前缀 `stop=min(floor(F)−1, floor(60·fps))`、`>=30` 帧、`std>1e-8` 规则独立重算；
   逐帧比对 `truth_*`、`valid_truth_*`、`known_*`（17 公共特征：drift、level+4 个一阶滤波、
   shaped+4 个滤波、6 个 60 s 谐波）与 `valid_known_*`。**不对预测做任何再归一化**。
3. **次任务（10 s 条件预测）**：独立重建 `s_<partition>_{origins,targets,history,truth,common,valid}`、
   `s_history_lag_frames=[0,1,2,5,10,20]·fps` 最近整数帧、`ahead=max(1,rint(10·fps))`、
   裁剪后长度与 `realized_horizon_seconds`；**绝不用完整 `truth_near/far` 对齐次任务数组**。
4. **指标重算**：在声明的 `valid_*` 掩码上逐通道重算 MSE/MAE；掩码内已声明 fitted 的臂若
   非有限即计数值失败（本审计 0 例）；支持不足保持 `unestimable`；全 NaN 预测逐臂单独计数
   （累计 1176 个臂×通道块），**从不零填充**。随后重算 `matched_channel_names`、四组
   （`all_named`、`prespecified_sensory`、`ASEL_only`、`ASER_only`）通道均值与
   expected/observed/matched/coverage。
5. **配对早-近/远稳定性**：只在该通道同一条 `truth_far`、同一 `valid_far` 掩码、五臂在
   early 与 recent 都 fitted 且有限的联合通道集上计算；两者共用同一集合。
6. **ASEL/ASER 字面提取**：核对存在性（对照缓存 names）、通道号、`channel_case`，
   以及逐分区 `support_and_coverage` 行与 `per_channel` 记录逐字段相等；缺失标签保留
   `absent_label` 与 0/1 覆盖，不借用另一标签。
7. **供体成员**：对 44 case 的**全部 5493 个通道**验证 46470 次供体记录使用：场景队列、
   同麻醉、`animal` 字符串不等于目标动物、字面神经元存在、`count_10>=140`、≥3 不同动物、
   `used_source_record_ids`、按真实供体动物分组、`donor_animal_count`、`R_a`（实际贡献
   记录数）与目标动物全层剔除（15/18、17/19 跨层同动物；23/24 同层）。0 问题。
8. **7 个神经元级深度重建（C1a/C1b/C2a/C2b/C3/C4/S1）**：直接从
   `source/dataset/record_N.npz` 原始行重建供体设计矩阵，行权
   `w=1/(D·R_a·n_valid_rows)`（动物内记录等权、动物间等权），用**增广最小二乘**
   `[sqrt(w)Z; sqrt(α)I]`（α=0.001、中心化总体 SD、截距不惩罚）独立解三族源拟合
   （input6、phase7、joint12；共 21 次），并核对缓存足够矩（count/mx/my/cov/cross）；
   目标校准在真实残差上重拟合六臂（early 与 recent）与次任务三臂，原始截距按
   `c=mean(r)−mean(X)β` 复原（真实非零均值数据，不是均值零夹具）。

## 4. 数值结果（修正后实测）

- case 级检查：**3892 项，0 失败**。
- 数组级实测最大差：
  - truth（4 个窗口）、前缀 mean/scale、次任务 origins/targets/history/truth/common/valid：
    **0.0**；
  - 17 个已知公共特征（4 个窗口）：**4.44e-16**（逐帧因果递推实现 vs 归档滤波器的浮点顺序差异，
    容差 1e-12）；
- 指标级实测最大差（直接误差平方/绝对值和）：
  - 逐通道 MSE/MAE：**8.73e-11**（仅 `primary20/sample_1` 与 `all24/sample_1` 的
    `primary.early.far`，drift 臂 MSE 达数千量级，浮点求和顺序；容差 1e-9，未放宽）；
  - 分组 MSE/MAE：**3.64e-12**；
  - recency 配对 early/recent：**0.0**（直接差值，非 `_mdiff`）；
  - 声明 valid 支撑上的非有限预测：**0**。
- 深度神经元 case（7 个，**153 个预测块** = 6 个主场景例 × 24 + S1 far-only × 9）：
  - 三族源 β/scale/intercept：最大 **3.40e-12**（21 次拟合；正态方程 vs 增广 lstsq 的正常差异）；
  - 六臂参数（theta/raw/centered/sd_x/intercept）：最大 **9.22e-12**（`delta_g`）；
  - 全部预测块：最大 **4.75e-12**；
  - 缓存矩 count/mx/my/cov/cross：最大 **8.88e-16**；行权总和 = 1（容差 1e-12）；
  - 容差 1e-8，未放宽；无一超出。
  - 供体组成与冻结的 `audit_case_plan.json v1.1` 完全一致：

| case | 标签 | 场景/样本 | 供体动物数 | 记录 | R(23) |
|---|---|---|---|---|---|
| C1 | ASEL | primary20/2 | 7 | 4,5,7,19,20,22,23 | 1 |
| C1 | ASER | primary20/2 | 8 | 1,4,5,6,7,19,20,23 | 1 |
| C2 | ASEL/ASER | primary20/15 | 7 | 9,10,11,12,13,14,17（15 与 18 均剔除） | — |
| C3 | BAGL | primary20/2 | 10 | 1,4,5,6,7,18,19,20,22,23,24（含 23+24） | 2 |
| C4 | BAGL | primary20/23 | 10 | 1,2,4,5,6,7,18,19,20,22（23/24 均剔除） | 0 |
| S1 | ASER | all24/3 | 11 | 1,2,4,5,6,7,8,19,20,21,23 | 1 |

## 5. 已确认并已独立复算的归档聚合缺陷

**缺陷（主代码 `_comparison_summary`，非 case 数据、非预测、非源拟合）**：
分区循环按麻醉层遍历，但键 `analysis/calibration/assessment/group` 未含麻醉层，
后一层（anesthesia=1）覆盖前一层（anesthesia=0）。

- 封印 `reports/results.json` 的 `animal_level_summary` 共 36 个键：
  **28 个非 recency 键只剩 AN1**，**AN0 的 28 个单元被覆盖丢失**（primary20 20 + all24 8）；
  recency 的 8 个键本来就含 `an0/an1`，未受影响。
- 独立重算：归档存活的 36 个单元与我用 arrays 重建的动物级数值
  **最大差 7.96e-13，0 处不一致**（直接数值比较）——证明丢失仅是键覆盖，不是数值错误。
- 主复算 `--recompute` 差 0 与本案一致：同一助手自洽复现无法发现该覆盖。

## 6. 规范汇总（canonical）核对

对照 `reports/animal_level_summary_by_anesthesia.json`
（SHA-256 `20e698d7…c43491`，64 单元，直接数值比较）：

| 项目 | 结果 |
|---|---|
| 单元集合 | 64 = primary20 48 + all24 16；`primary20/an{0,1}` 各 24、`all24/an{0,1}` 各 8 |
| 恢复的 AN0 非 recency 单元 | **28**（primary20 20 + all24 8） |
| AN0 单元总数（含 recency） | 32 |
| recency 单元 / 含 `.arms` | 8 / 8 |
| 动物数 | primary20 an0=11、an1=8；all24 an0=14、an1=9 |
| 数值最大差（arrays 重建 vs canonical） | **3.64e-12**，0 处超容差 |
| recency 覆盖率 min/max（`record_coverage.valid_far_frames_min_max`） | **80/80 对逐项比较，0 不一致，maxdiff 0.0**（73 个数值列表 + 7 个 `None`，`None` = 该记录/组无匹配通道） |
| canonical-only 字段 | 总计 200 = **0 个未比较的数值字段** + 200 个纯文本（`convention`/`interpretation`/`paired_support_rule`） |

### 未定义（undefined）与覆盖的显式记录

- `all_named`、`prespecified_sensory`（以及 recency 的二者）：primary20 an0/an1 的
  动物级 MSE/MAE 全部 defined（an0 11/11、an1 8/8）。
- `ASEL_only`（primary20 an0，11 只合格动物，所有主/次分区一致）：MSE/MAE defined **8/11**，
  undefined = `['1','6','15']`（该记录无 ASEL 或不支持）；
- `ASER_only`（primary20 an0，所有分区一致）：defined **9/11**，undefined = `['15','22']`；
- `ASEL_only` / `ASER_only`（an1 8 只）：8/8 defined。
- 上述 undefined 计入分母、以显式列表保留，未做任何插补或替换。
- canonical 的 recency `.arms`（中位有符号相对 MSE 差、中位绝对差、±5% 比例、MAE 均值与
  相对差、undefined 列表）与独立重算一致；数值方向保持 (recent−early)/early（负=改善），
  未改写符号或阈值。本审计自身 medians：input_gain an0 −0.5535368388（1/11 落在 ±5%）、
  an1 −0.7347678974（0/8）。

## 7. 限制与未做事项

- 这是**同一批已交付处理数据的独立数值实现复核**，不是新动物队列、不是实验重复、
  不是生物机制证据；`YFP/CFP` 比值仍非电压或已知潜变量。
- 不给出任何全局科学通过、群体 p 值、生物置信区间或新阈值。
- 已存在的 `independent/input_design_receipt.json`（命令级 D4 复现）未重复；
  旧 within-h10 输出与旧冻结 bundle 的已知无关性未再检查。
- 主实现的 `reports/derived_stratified_summary.py` 与 `ERRATUM_AN_STRATUM_SUMMARY.json`
  仅作为被核对对象，未被导入、未作为数值证明。
- 归档中未声明为 fitted 的臂/通道保持 unsupported/unestimable 原样；全 NaN 预测共
  1176 个臂×通道块被单独计数，未零填充、未替换。
