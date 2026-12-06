# Toyoshima 现有信号视觉合理性 + 整体历史收益

状态：**第一阶段被数据读取阻断**（配置根不可读，仓库内无可验证的逐字节副本）。本 Card 冻结了输入、图规格与下一阶段汇总口径；**尚未生成任何真实信号图，也未计算任何总体 loss 统计**。

用户口径（本轮）：单动物处理崩溃是预期，不要求每只动物/每个分层改善；只要现有信号整体肉眼合理、历史项整体更有利即可。因此本轮不做"删一敏感性"主导分析，不给统一科学验收，也不按 loss/risk 挑样本。

### 执行修订（在首次 global stats 之前登记）

原顺序是"先出真实信号图，再做整体收益汇总"。I/O 阻断（见第 2 节）使前者不可达，因此改为：**在完全不改动 cohort、单元权重、指标与对比定义的前提下，先执行 conditional 整体收益汇总**。该修订只改执行顺序，不改任何统计定义；其结论**不证明视觉前提**，也不构成对用户条件的完整满足。若日后信号可读，图会照第 3 节规格补出，且与本节结果并列呈现。

---

## 1. 输入（冻结）

| 输入 | 路径 | SHA-256 | 状态 |
|---|---|---|---|
| 记录/标签计划 | `experiments/toyoshima_state_sufficiency/source_plan.json` | `9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe` | 已核对，等于 pin |
| 数据合同 | `experiments/toyoshima_observable_state/data_contract/contract.json` | `c84315955a73fd9d38e5034e203429a69d22c16b1a3f01d902b019d19cefa82e` | 已核对，等于 pin |
| 下一阶段唯一 loss 输入 | `experiments/toyoshima_support_stability/results.json` | `4f9ce9932ff74f619c33334ff8cefa3ab3242d85d3ba713ae40cc7847bbac736` | 本阶段只读元数据，未取 stats |
| 信号源 | `../data_ladder/c_elegans_salt/calcium/{sample_id}.npy` | 20 个 pin 见 plan | **当前不可读** |
| 标签源 | `../data_ladder/c_elegans_salt/calcium_ids/{sample_id}.txt` | 20 个 pin 见 plan | **当前不可读** |

队列（来自 plan，非重算）：20 条 record、17 只 physical animal、19 个 animal×AN、80 个 record×neuron 槽位、15 个缺标签槽位，故 **65 个 present 的 record×neuron 轨迹槽位**；每神经元 present 计数 ASEL 13 / ASER 14 / BAGL 19 / BAGR 19。AN=0 有 45 个 anchor、AN=1 有 20 个，合计 **65 个 record 级 episode anchor**——这是与"65 个 present 轨迹槽位"数值相同但对象完全不同的量（前者是画图对象，后者是旧 episode 计划的锚点计数），不得混用。同一 physical animal 的多 record：15←{15,18}、17←{17,19}、23←{23,24}。`sample_id` 不等于 animal。

Loss 侧（只引用，不重算）：`unit_risks` 共 76 个 animal×AN×neuron 单元，62 个 `scored` + 14 个 `unsupported_target_unit`；对应 64 个已评分 record 槽位。每单元已有四模型 losses（B0/B1/BH/BQ）与 contrasts（H_noP、H_vs_Q）。

## 2. 数据可得性（阻断，含证据）

`../data_ladder/c_elegans_salt` 的元数据可读（`stat`/目录列举正常，size/mtime 由 Drive 元数据库提供），但**任何字节读取都失败**：`open`+`read`、`np.load(mmap_mode='r', allow_pickle=False)`、`np.load` 非 mmap、`cp` 均返回 `TimeoutError: [Errno 60] Operation timed out`。40 个文件（20 信号 + 20 标签）全部如此。同一 Drive 上已在本地缓存的仓库文件与 `cleandata_smoothened2/*.csv` 却能正常读，说明这是 Drive 客户端侧未水合，不是权限或路径问题。

原因与现场状态：Google Drive 133.0 已安装；DriveFS core 已于 `2026-11-01T03:10:43Z` 以 `SUCCESSFUL_EXIT` 结束时序，日志随后出现 `Core is stopped`；`com.google.drivefs.fpext` 已注册但无进程；挂载点仍在服务元数据。内容缓存中 74 个 chunk、`chunks.db` 70 条 range，均不包含 `calcium/1.npy` 的 item id。**本轮未启动 GUI、未登录、未改 DriveFS 数据库或缓存。**

逐字节副本搜索（规则：候选必须能重现 plan 的 sha256 pin 才算恢复；形状相同、标签相同、配方等价都不算）：

- 仓库内"大小等于 `array_nbytes+128`"的文件：0 命中；`.venv` 外的 `*.npy`：0 命中。
- 6 个 gain_kernel tar（含 portable_replay 副本）、E5 `portable_full_evidence.tar.gz`：成员合计 ~500，无任何 `.npy`/calcium 载荷。
- `toyoshima_control_20261029/frozen_evidence_bundle_manifest.json`：列出 272 成员，但 1.63 GB 的 `frozen_evidence.tar` 不在可读树内，且其成员是旧 npz 与代码。
- 旧 `dataset/record_{1..24}.npz`：`calcium (6000, C) float64`，C=78/114/148/147…，与配置数组的 `(C,6000) float32`（C=50/60/58/66/83/71/73/73/39/88/110/73/78/64/10/50/82/94/68/31）通道宇宙和行序都不同，**不可能逐字节相同**，仅可作候选容器。
- `cleandata_smoothened2/{sample_id}_ratio.csv` + `_uniqNames.csv` 可读，但仓库内不存在产生配置数组的确切 materialization 实现，无法证明能重现 pin，故按"不同 source"处理，不重建、不画成当前数据。

结论：`CONFIGURED_SIGNAL_AND_LABEL_FILES_UNREADABLE_NO_EXACT_COPY_FOUND`。证据文件 `receipts/data_unavailability.json`，逐文件读取错误 `receipts/input_manifest.json`。

## 3. 图规格（已实现，仅 synthetic smoke 验证过代码，非真实图）

每条 record 一张 PNG，20 张，顺序 = plan 的 `records` 顺序（`1,2,4,5,6,7,9,10,11,12,13,14,15,17,18,19,20,22,23,24`），不按 loss/risk 排序，不因历史个体崩溃删图。

- 画布 1000×880 px（`figsize=(10.0, 8.8)`, `dpi=100`，constrained layout，不裁边）。
- 4 个纵向子图，固定顺序 ASEL / ASER / BAGL / BAGR；每图标注 `row N (1-based M)`、`n`、该行真实 `min`/`max`、`own y-axis`。
- x = **stored sample index** 0..5999，6000 点全绘；不 decimate、不重采样。轴标题明确写"not a verified physical clock"。
- y = **stored scaled YC2.60 ratio**（dimensionless）。上游已做 5 点 CFP/YFP median、outlier median fill、ratio 线性去趋势、per-trace 均值扣除与 SD 缩放；本轮不再加任何平滑/滤波/归一化/插补。
- 每子图独立 ylim = 该行 finite 精确 min/max 再各留 4% span 余量，**不剪任何峰谷**；刻度用 `MaxNLocator(4)` + `%.2f`；子图内注明"own y-axis"，图脚注再声明各 panel 量程不同。
- 为零点画灰色点线（含义 = 上游 per-trace 均值位置），不画任何阈值线，不用自动阈值判定 good/bad。
- 缺 literal 标签：灰色面板 + 文字"no literal label … row not plotted — nothing substituted for 0"，不画 0、不填任何值。NaN：折线自然断开成 gap。
- 图脚注两行：源相对路径 + sha256 前 16 位 + "stored float32 plotted as-is: no smoothing, decimation, filtering, detrending, or normalization added this round"；第二行写独立 y 轴/零点/x 轴含义。

绘图脚本 `scripts/make_traces.py`；行选择只认 `receipts/input_manifest.json` 里"标签某行原文 == 神经元名"的校验结果，绝不按位置猜。synthetic smoke（`scripts/smoke_renderer.py`）已验证：输出恰为 1000×880、缺标签面板无数据、NaN 成 gap、注入的 +12.5 峰与 −9.0 谷完整落在轴内。smoke 图存放在 `receipts/smoke/figures/`，文件名带 `SYNTHETIC`，**不是 gallery**。

## 4. 整体收益汇总口径（冻结；仅 conditional 分支已执行，视觉前提未核查）

按第 0 节的执行修订，本节在信号不可读的情况下先行执行；只用 `experiments/toyoshima_support_stability/results.json` 的既有 unit losses；不新 fit/predict、不新 CV、不改 unit losses、不重聚合 epochs。

"available" 的定义（冻结）：`results.json.unit_risks` 中 `status == "scored"` 的 62 个 animal×AN×neuron 单元。`status == "unsupported_target_unit"` 的 14 个单元不进入任何平均、记为 null、并单独列计数。**不施加任何额外 QC mask**：不按 loss 大小、不按 leverage/risk、不按单动物异常剔除动物或单元、不设阈值、不选子集。census（"all-scored"）与 loss hierarchy 使用同一批 62 单元，所以不存在"先筛后算"。

Hierarchy（事前固定，不从结果挑）：

1. 每个 physical animal 内，先对每个 AN 的 **available scored** literal-neuron units 等权取 mean，得 `d_{a,AN}`（每 AN 最多 4 个单元）。
2. 再对 **available scored** 的 AN 等权取 mean，得 `D_a`（属于该 animal 的 2 个 record 不额外加权，record→unit 权重已由旧 study 固定；record 23、24 同属 `animal=23|AN=0`，只贡献一个 `d`）。
3. 最后对 available physical animals 等权，报 mean、median、negative/zero/positive 计数、改善比例（`D_a < 0` 的动物占比）。

Cohort 固定为 plan9500 的 20 条 record（不多不少），映射到 19 个 animal×AN 与 17 只 physical animal；本轮不因视觉审阅结果增删 record 或 animal。

`unsupported` 14 个单元保留 null，绝不 0 插补；全部单元 unsupported 的 animal 也保留在表内、`D_a = null`，并从 mean/median 分母剔除，同时**显式报告有效 animal 分母**。不默删动物。

对比（三者并列，同一权重，不挑最有利）：

- 主：`H_noP = BH − B1`（负 = BH 更低）。
- 次参照：`H_vs_Q = BH − BQ`（非嵌套替换；BQ 只是另一种同族设定，不作因果或嵌套模型解释）。
- 第三：`BH − B0`（B0 是当前 sign-onehot，不是 global constant）。前两者直接取源 contrasts 的 float 值；`BH − B0` 由现有四 losses 做一次逐单元配对差，不重评分。

分层（AN、neuron）只作分解展示，不要求每层胜，不做逐层验收。

### 算术控制（合成，用于抓层级错误）

A 动物：AN0 的 d = [−3, +1] → mean −1；AN1 的 d = [+2] → +2；`D_A = (−1 + 2)/2 = +0.5`。
B 动物：单 AN，d = −2 → `D_B = −2`。
C 动物：全 unsupported → `D_C = null`（保留，进有效分母说明）。
两 available animal：global mean = median = **−0.75**；negative 1 / zero 0 / positive 1；改善比例 **1/2**。
若把 4 个单元直接 pool，mean = (−3+1+2−2)/4 = **−0.5** ≠ −0.75，因此该控制能抓住"漏掉 AN/animal 层级加权"的错误。

## 5. 声明边界

- 这是 post hoc 汇总：本轮汇总口径在 cohort/MSE 已暴露之后才选定；cohort 本身沿用原 study 的既有 cohort，本轮不新选、不重组。它不是 blind prereg、不是新 replication；不宣称因果、在线、物理时钟或 latent state 识别。
- 上游预处理的确切时间支撑与边界处理（5 点 median 的 edge 处理）未知，属于合同已记录的限制；本轮不补做。
- 未读 raw YFP/CFP/movie，未读新采集数据，未重算 dF/F；y 轴不得称作 voltage/raw ratio/dF/F/物理秒。
- 视觉审阅只描述合理性与显著问题，不自动改评分 mask、不删动物、不造"好看子集"。

## 6. 文件清单

| 文件 | 说明 | SHA-256 |
|---|---|---|
| `scripts/preflight_read.py` | 40 文件 sha/shape/label 一对一预检 | `5d7cbbb1b2e37c39e6b8fc35ae14eb8cb6e8dbd6b048857524767a3aa73bb580` |
| `scripts/make_traces.py` | 真实数据绘图 + gallery/统计 CSV 生成 | `d0c79decaa450023efe0c0d088b82fcf71d86d20535195b8c2d87ce277cc1e19` |
| `scripts/smoke_renderer.py` | 仅 synthetic smoke | `4f1acfe2ca1880ae73c8f539dd0b4c55f47e1a654786f4d818eefe272435cbac` |
| `scripts/write_availability.py` | 生成本节可得性证据 | `2d9ad7241d30739d6126b04fb8ac30405d09cdc23d6a301b8d335bc0731243d2` |
| `receipts/input_manifest.json` | 逐文件 pin 对照（当前记录 20 个 signal + 20 个 label 读取失败） | `73c8bb4a020dd0fb46bb56d39c2026f4765e85516ed719856127f1c651ae20bc` |
| `receipts/data_unavailability.json` | 不可用判定、候选 archive 逐项否决理由、环境状态 | `45e89865974574a8c9d05e5467b82fa2c7a67f867c5ccd9530fd005a561d35c6` |
| `receipts/smoke/smoke_receipt.json` | 渲染器 synthetic 验证（含一次误写已删除的披露） | `09817a8675d9d49ed56b1e9c83964095b810e5ecb79abe23bb740d25c9537954` |

缺：`figures/record*.png`（20 张）、`figures/figure_manifest.json`、`gallery.md`、`receipts/trace_summary.csv`。这些只有在 40 个 pin 全部通过后由 `scripts/make_traces.py` 一次性生成。

## 7. Conditional 分支产物（视觉前提未核查）

按第 0 节修订执行的整体收益汇总写在 `CONDITIONAL_RESULTS.zh-CN.md`（人读）与 `conditional_results.json`（机器读，由 `scripts/produce_conditional.py` 生成），独立复核写在 `audit/conditional_reference_results.json` 与 `receipts/conditional_reference_comparison.json`。这些文件只覆盖 conditional 收益分支：**没有任何真实 gallery，视觉前提仍是 NOT_VERIFIED**，不得被读作对用户条件的完整满足。
