# 独立真实数据数值审计（INDEPENDENT_REAL_DATA）

状态：**独立数值复核完成，全部机械检查通过（0 failures）**。
本文件只记录技术性数值复核证据。它**不是**独立动物队列/实验室重复，**不**给出任何科学假设接受/拒绝、全局通过、群体 p 值或置信区间。

- 审计脚本（本目录自有）：`independent/real_data_audit.py`
  SHA-256 `6413978bbe94fc2b03cb1ee205fb6ba4eed3a4fb5ef15896806da899733a4c19`
- 审计结果：`independent/real_data_audit.json`
  SHA-256 `458923a28847fc79a0c1d1c6fbc515c4dbae5d0596554ffb4fba4113c7e65294`
- 生成时间（UTC）：2026-10-29T20:45:10Z（最终全量运行 2026-10-30 05:57 本地）
- 解释器/环境：仓库字面 `.venv/bin/python`（3.11.17，NumPy 2.4.6）；
  `PYTHONDONTWRITEBYTECODE=1`、`OPENBLAS_NUM_THREADS=VECLIB_MAXIMUM_THREADS=OMP_NUM_THREADS=1`；
  未使用保留的 eval 运行时。
- 复现命令（全量，约 6 秒）：
  ```bash
  cd experiments/toyoshima_gain_kernel_20261030
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
    ../../.venv/bin/python independent/real_data_audit.py
  # 退出码 0；结果写入 independent/real_data_audit.json
  ```
- 冒烟证明（子集 CLI，退出码 0）：
  ```bash
  ... independent/real_data_audit.py \
      --only primary20/sample_2,row_clock_all24_far_only/sample_3 \
      --skip-integrity --no-canonical --skip-archive --out /tmp/real_data_audit_smoke.json
  # {"cases":2,"deep":4,"failures":0}
  ```

## 1. 边界

- 原始 `experiments/raw/production`、主实现 `gain_experiment.py`、`pure_core.py`、
  `protocol.json`、封印归档、旧树实验：**全部只读**。
- 未导入/未调用主拟合、主矩合并、`derived_stratified_summary.py` 或任何主聚合助手。
  唯一复用的独立助手是 `independent/verify_core.augmented_ridge_solve`（事先已存在、
  独立编写的增广最小二乘求解器），本次未修改该文件。
- 未新增模型臂、未调阈值、未改协议、未重拟合封印内的任何结果。

## 2. 封印与绑定（一次性核验）

| 项目 | 实际值 | 结论 |
|---|---|---|
| `evidence_v2.tar` 字节 / SHA-256 | 753070080 / `9b77fbc2…f7a031` | 与声明一致 |
| 归档成员数 | 138 | 与 `run_manifest.archive_member_index` 完全一致，逐一 SHA-256 重算 0 差异 |
| `inputs_v2.tar` 字节 / SHA-256 | 87572480 / `3fe4cfa5…2ba45e` | 66 个成员全部与 `input_archive_manifest_v2.json` 一致 |
| `run_manifest.json` 自身 SHA | `47f01792…d07be7` | 内部记录 `freeze_manifest_sha256 = b6e3fb8c…` = 磁盘实际值 |
| `freeze_manifest_v2.json` SHA | `b6e3fb8c…` | 内部 `implementation = b4ddefee…`、`input_archive = 3fe4cfa5…` 均=磁盘/归档 |
| 执行主代码 | `inputs_v2.tar:code/gain_experiment.py` = `b4ddefee…` = 磁盘 = run/freeze 记录 | 三处互相一致 |
| `pure_core.py` / `protocol.json` | `545efd88…` / `94a4d0cd…` | 磁盘 = 归档成员 = run/freeze 记录 |
| `run_state.json` / `run_state_complete.json` / `completion_manifest.json` | INCOMPLETE → COMPLETE，44 例，case_index SHA 一致 | 通过 |
| `progress/0001..0044` | 44 个，`last_case` 覆盖全部 44 个 case key | 通过 |

> 关于早前 handoff 中的 `efd384…` / `b600a39c…` / `af16db6e…`：在**实际封印字节**中不存在这些值。
> 实际外部 manifest、freeze、run_state、归档内执行代码与当前磁盘字节**互相一致**，绑定检查 19/19 通过。
> 这些旧值属于过期快照声明，不作为权威。

19 项绑定检查：`run/freeze ↔ 磁盘 ↔ 归档成员 ↔ 证据归档 SHA/字节` 全部为真。

## 3. 方法（逐 case 流式，718 MB TAR 不入队列内存）

对全部 44 个 case（`primary20` 20 例 / `row_clock_all24_far_only` 24 例）逐例读取
`cases/<scenario>/sample_<id>.npz + .json`，同时把同一份字节用于成员 SHA 校验。

1. **元数据/结构**：schema、scenario/路径一致、`sample_id`/`animal` 为字符串、`anesthesia`
   为整数、manifest 的 fps/first_frame/half_period/frames 一致、`N=floor((T-F)/2P)`、
   主场景 `N>=10`、all24 `N>=5`、各窗口边界 `floor(F+k·2P)` 半开区间、
   窗口互不相交且落在记录内（all24 元数据仅声明 `early/guard/far`，若 `N>=10` 也声明完整窗口，
   两套都逐项比对）。
2. **快照重建**：用 dataset 快照 calcium + 缓存前缀 mean/scale 重建归一化目标；
   前缀区间 `stop=min(floor(F)-1, floor(60·fps))`、`>=30` 帧、`std>1e-8` 规则独立重算；
   逐帧比对 `truth_*`、`valid_truth_*`、`known_*`（17 个公共特征：drift、level 及其 4 个
   一阶滤波、shaped 及其 4 个滤波、6 个 60 s 谐波）与 `valid_known_*`。
   **不对预测做任何再归一化**。
3. **次任务（10 s 条件预测）**：独立重建 `s_<partition>_{origins,targets,history,truth,common,valid}`、
   `s_history_lag_frames=[0,1,2,5,10,20]·fps` 的最近整数帧、`ahead=max(1,rint(10·fps))`、
   裁剪后的数组长度与 `realized_horizon_seconds`；**绝不用完整 `truth_near/far` 对齐次任务数组**。
4. **指标重算**：对每臂在声明的 `valid_*` 掩码上重算逐通道 MSE/MAE；
   掩码内已声明 fitted 的臂若出现非有限值即计为数值失败（本审计 0 例）；
   资源/支持不足保持 `unestimable`，全 NaN 预测逐臂单独计数（累计 1176 个臂×通道块），
   **从不零填充**。随后重算 `matched_channel_names`、四组（`all_named`、`prespecified_sensory`、
   `ASEL_only`、`ASER_only`）的通道均值、expected/observed/matched/coverage。
5. **配对早-近/远稳定性**：只在该通道同一条 `truth_far`、同一 `valid_far` 掩码、
   五臂在 early 与 recent 都 fitted 且有限的联合通道集上计算；early/recent 共用同一集合，
   不比较不同 matched 集。
6. **ASEL/ASER 字面提取**：核对存在性（对照缓存 names）、通道号、`channel_case`，
   以及逐分区 `support_and_coverage` 行与 `per_channel` 记录逐字段相等；缺失标签保留
   `absent_label` 与 0/1 覆盖，不借用另一标签。
7. **供体成员**：对 44 个 case 的**全部 5493 个通道**验证 46470 次供体记录使用：
   case 场景队列、同麻醉、`animal` 字符串不等于目标动物、字面神经元在供体缓存中、
   `count_10>=140`、≥3 个不同动物、`used_source_record_ids`、按真实供体动物分组与
   `donor_animal_count`、`R_a`（实际贡献记录数）以及目标动物全层剔除
   （记录 15/18、17/19 跨层同动物；23/24 同层）。0 问题。
8. **7 个神经元级深度重建（C1a/C1b/C2a/C2b/C3/C4/S1）**：
   直接从 `source/dataset/record_N.npz` 的原始行重建供体设计矩阵，行权
   `w=1/(D·R_a·n_valid_rows)`（每动物等权、动物内记录等权），用**增广最小二乘**
   `[sqrt(w)Z; sqrt(α)I]`（α=0.001、中心化总体 SD、截距不惩罚）独立解
   三族源拟合（input6、phase7、joint12；共 21 次），并核对缓存足够矩
   （count/mx/my/cov/cross，全部最大差 0.0）；目标校准在真实残差上重拟合六臂
   （early 与 recent）与次任务三臂，原始截距按 `c=mean(r)-mean(X)β` 复原
   （均值零夹具无法暴露该 bug，这里用真实非零均值数据验证）。

## 4. 数值结果

- case 级检查：**3892 项，0 失败**。
- case 级最大差：
  - 目标真值 / 17 公共特征 / 前缀 mean,scale / 次任务 origins,targets,history,truth,common,valid：
    **0.0（逐位相等）**。
  - 逐通道与分组 MSE/MAE 重算 vs 归档：总体最大 `8.73e-11`
    （仅 `primary20/sample_1` 与 `all24/sample_1` 的 `primary.early.far`，源于浮点求和顺序；
    容差 1e-9，未因结果放宽）。
  - 早-近配对（recency）逐通道/分组：最大 `0.0`。
  - 声明 valid 支撑上的非有限预测：**0**。
- 深度神经元 case（7 个）：
  - 三族源 β / scale / intercept：**21 次拟合，最大差 0.0**；
  - 六臂 × 3 预测窗口 + 次任务 3 臂 × 2 窗口：每例 24 组预测，**全部最大差 0.0**；
  - 供体矩（count/mx/my/cov/cross）：**最大差 0.0**；行权总和 = 1（容差 1e-12）。
  - 供体组成与预先冻结的 `audit_case_plan.json v1.1` 完全一致：

| case | 标签 | 场景/样本 | 供体动物数 | 记录 | R(23) |
|---|---|---|---|---|---|
| C1 | ASEL | primary20/2 | 7 | 4,5,7,19,20,22,23 | 1 |
| C1 | ASER | primary20/2 | 8 | 1,4,5,6,7,19,20,23 | 1 |
| C2 | ASEL/ASER | primary20/15 | 7 | 9,10,11,12,13,14,17（15 与 18 均被剔除） | — |
| C3 | BAGL | primary20/2 | 10 | 1,4,5,6,7,18,19,20,22,23,24（含 23+24） | 2 |
| C4 | BAGL | primary20/23 | 10 | 1,2,4,5,6,7,18,19,20,22（23/24 均剔除） | 0 |
| S1 | ASER | all24/3 | 11 | 1,2,4,5,6,7,8,19,20,21,23 | 1 |

## 5. 已确认并已独立复算的归档聚合缺陷

**缺陷（主代码 `_comparison_summary`，非 case 数据、非预测、非源拟合）**：
分区循环按麻醉层遍历，但键 `analysis/calibration/assessment/group` 未含麻醉层，
后一层（anesthesia=1）覆盖前一层（anesthesia=0）。

- 封印 `reports/results.json` 的 `animal_level_summary` 共 36 个键：
  其中 **28 个非 recency 键只剩 AN1**，**AN0 的 28 个单元被覆盖丢失**
  （primary20 20 + all24 8）；recency 的 8 个键本来就含 `an0/an1`，未受影响。
- 本审计独立重算：归档中存活的 36 个单元（含 8 个 recency）与我用 arrays 重建的
  动物级数值**最大差 7.96e-13，0 处不一致**（证明丢失仅是键覆盖，不是数值错误）。
- 主复算 `--recompute` 差 0 与本案一致：同一 `_comparison_summary` 助手的自洽复现，
  不能发现该覆盖。

## 6. 规范汇总（canonical）核对

对照 `reports/animal_level_summary_by_anesthesia.json`
（SHA-256 `20e698d7…c43491`，64 单元）：

| 项目 | 结果 |
|---|---|
| 单元集合 | 64 = primary20 48 + all24 16；`primary20/an{0,1}` 各 24、`all24/an{0,1}` 各 8 |
| 恢复的 AN0 非 recency 单元 | **28**（primary20 20 + all24 8） |
| AN0 单元总数（含 recency） | 32 |
| recency 单元 / 含 `.arms` | 8 / 8 |
| 动物数 | primary20 an0=11、an1=8；all24 an0=14、an1=9 |
| 数值最大差（我的 arrays 重建 vs canonical） | **3.64e-12**，0 处超容差 |
| canonical 额外字段 | 280 个叙述/派生字段（`convention`、`paired_support_rule`、`interpretation` 等），不影响数值 |

canonical 的 recency `.arms`（中位有符号相对 MSE 差、中位绝对差、±5% 比例、
MAE 均值与相对差、undefined 列表）与我的独立重算一致；数值方向保持
(recent−early)/early 定义（负值=改善），未做任何符号或阈值改写。

## 7. 限制与未做事项

- 这是**同一批已交付处理数据的独立数值实现复核**，不是新的动物队列、不是实验重复、
  不是生物机制证据；`YFP/CFP` 比值仍非电压或已知潜变量。
- 不给出任何全局科学通过、群体 p 值、生物置信区间或新阈值。
- 已存在的 `independent/input_design_receipt.json`（命令级 D4 复现）未重复；
  旧 within-h10 输出与旧冻结 bundle 的已知无关性未再检查。
- 主实现的 `reports/derived_stratified_summary.py` 与 `ERRATUM_AN_STRATUM_SUMMARY.json`
  仅作为被核对对象，未被导入、未作为数值证明。
- 归档中任何未声明为 fitted 的臂/通道保持 unsupported/unestimable 状态原样保留；
  全 NaN 预测共 1176 个臂×通道块被单独计数，未零填充、未替换。
