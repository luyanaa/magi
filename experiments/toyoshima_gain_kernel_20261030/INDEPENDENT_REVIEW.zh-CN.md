# 独立机械核验计划（INDEPENDENT REVIEW PLAN）

本文件是**核验计划**，不是结果。`experiments/toyoshima_gain_kernel_20261030/independent/` 内只放独立重算实现与证据；本文件与 `INDEPENDENT_REVIEW.zh-CN.md` 是本工作流唯一可写目标。
**不编辑** Good 的代码、协议、结果或旧目录树（`experiments/toyoshima_control_20261029/` 与 `experiments/control_id_20261029/` 全体只读）。

**写入范围如何取证（不用 Git）**：本工作流的写操作**全部**经 `write`/`edit` 工具落在下述三处，除此之外未发出任何写调用：

- `experiments/toyoshima_gain_kernel_20261030/INDEPENDENT_REVIEW.zh-CN.md`
- `experiments/toyoshima_gain_kernel_20261030/independent/*`
- （上一工作流）`experiments/toyoshima_gain_kernel_20261030/literature/*`

因此「Good 文件未被本工作流改动」的依据是**实际工具调用轨迹**（写目标白名单）＋ 对 Good 只读文件的**稳定哈希**（如需逐文件核对，用 `sha256` 比对 captured 值，而不是看仓库状态）。**Git 状态在此既不作证据也不作校验手段**：未跟踪目录的存在/缺少并不能证明任何一个具体文件未被修改，故不引用。

**技术性核验，不是全局科学通过判定。**

---

## 1. 已核实的权威事实（metadata 层，父任务已确认）

**权威来源**：`experiments/toyoshima_control_20261029/dataset/manifest.json` 的 `records[].animal`（键名就是 `animal`，**不是** `animal_id`）。凡 Good 侧或任何清单用 `animal_id`/别标签组织队列，一律以本地 manifest 实际行**为准**；不据标签推断权重。

本会话直接从该 manifest 读出并逐条比对（24 条记录，`sample_id` 1–24）：

| 事实 | 实际值 |
|---|---|
| 记录数 / 生物个体数 | 24 / 21（`animal` 值 1–24 中有重复） |
| `primary`（排除 3、8、16、21） | 20 条 / 17 个个体 |
| 麻醉 0 | 12 条 / 11 个体 |
| 麻醉 1 | 8 条 / 8 个体 |
| 同层内同一动物多记录 | **只有 animal 23**：`23`(an0) + `24`(an0) |
| 跨层同动物 | animal 15：`15`(an1) + `18`(an0)；animal 17：`17`(an1) + `19`(an0) |
| 每记录完整周期数（`complete_post_onset_cycles`） | 13–23（primary 全部 ≥ 10，与协议 `N>=10` 一致） |
| 每记录 fps | 3.69–5.7207（逐记录不同） |
| 帧数 | primary 全部 6000；排除的 3/8/16/21 为 3000/2450/4600/3900 |

**由此得到的权重与排除含义（这是核验的关键约束）**

1. `wrow = 1 / (donorAnimals * recordsInDonorAnimal * validRowsInRecord)` —— 其中 `recordsInDonorAnimal` 指**该记录所属生物个体在这一供体层内实际贡献的供体记录数**。在麻醉 1 的供体池里，**每只动物只有 1 条记录**（8 条记录 / 8 个体，无重复），故 `recordsInDonorAnimal = 1` 对 an1 的每个供体都成立。
2. 在麻醉 0 的供体池里，**只有 animal 23 有 2 条记录**（23、24）；其余 9 只动物各 1 条。因此 `recordsInDonorAnimal = 2` **仅**对 animal 23 成立。
3. **跨层动物 15、17 的记录按集合隶属被排除**：目标为 15 时 `18`(an0) 不是供体；目标为 17 时 `19`(an0) 不是供体。这是「动物不等」与「同层」两条**集合条件合取**的结果，两者可交换——**不**依赖任何代码顺序，也**不**因为「只按 anesthesia 过滤」才泄漏（同层条件本身就会移除别层记录）。协议 `cohort_handling` 要求按生物个体全局排除；实现上只需保证三条条件对每个实际供体同时成立。
4. 因此「同一层内 >1 条供体记录」这一**分支的元数据上界**只可能由 animal 23 行使（池中 23 与 24 同时存在）。但**是否真的行使**取决于逐神经元可用性：若该通道只在该两条之一存在或某条 `count_{h10}=0`，则实际 `R_23 = 1`，分支未被覆盖。要覆盖它，需选一个 an0 source 案例，且**在该案例该神经元下 23 与 24 都实际贡献**——按可得性/结构选择，不是按结果选择。

**这些事实我未从任何标签/摘要推断，均来自 manifest 行本身；见 §6 的复读命令。**

---

## 2. 核验对象（Good 产物，待其冻结完成后由父任务通知路径与 schema）

预计需覆盖的案子类别（父任务将按 eligibility 而非结果选择具体案例）：

- 麻醉层：an0 / an1
- 神经元组：`all_named` / `prespecified_sensory`（后者再拆 **ASEL 单独**、**ASER 单独**、两者合并）
- 场景：`primary`（20 条）与 `all24`（行时钟敏感性，仅 far、条件性纳入 4 条裁剪不确定记录）
- 校准臂：`early` 与 `recent`（同一 far 测试帧上比较）
- 读出：主 input-only 读出（shared / offset / gain / drift / phase / five-coefficient）＋ 次要条件 `AR_level` 10 s（shared / offset / gain）

**不做的**：不新增模型、不重新解释假设、不改变阈值、不做因果或生物学结论。

---

## 3. 必须独立复现的项目（逐项给出「独立实现口径」，不得复制 Good 的 helper）

### 3.1 全部案子保存的 truth/prediction 的 MSE/MAE
- 用**独立 NumPy** 计算：`mse = mean((pred - truth)^2)`、`mae = mean(|pred - truth|)`，**逐元素**，`float64`。
- 口径必须与冻结协议一致：truth/prediction 用**同一**前景（pre-stimulus）前缀归一化；不得用各自预测的均值/尺度归一化。
- **有限性口径（修正）**：`np.isfinite` **只作用于已声明的有效支持**（该记录的该通道存在、前缀尺度有效、truth 有限）。**不支持的行/通道不是错误**：NaN 预测在这些位置属预期，必须**单独计数上报**（unsupported 行数/通道数），**绝不 zero-fill**，也**不得**把「有 NaN」判为失败。只有**在有效支持内**出现非有限值才是错误。
- 交叉核对：对每案同时给出 `n`（参与评分的元素数），并核对 Good 报告的 `n`。

### 3.2 层级动物聚合
- 独立实现：**记录内**先对通道取均值（loss scale）→ **同动物重复记录**取均值 → 再在麻醉层内跨动物取中位数/均值/范围/正比例。
- 禁止：把帧或通道当作独立动物；禁止跨层把 15/17 的别层记录计入。
- 校验：动物数与 §1 一致（primary：17；an0：11；an1：8），并且重复动物（15/17/23）的 `records` 计数正确。

### 3.3 供体排除与加权（覆盖全部案例）

**供体集是三条集合隶属条件的合取**（`animal != 目标动物` AND `anesthesia == 目标层` AND 该记录在此神经元下可用），三者**可交换**，因此**不规定内部求值顺序、也不声称「先 AN 后 animal」本身会造成泄漏**——只要三条对每个实际供体同时成立就没有泄漏。文档层面只断言隶属关系，不叙述代码顺序。

- **`>=3` 个不同供体动物的门槛**：用**不同 `animal` 值**计数，不是记录数。
- **跨层动物 15/17**：它们各自在另一层的记录**同时**被「动物不等」和「同层」两条条件移除，所以任一条件单独都不是该分支的唯一证明；要求的是**两条同时成立**。跨层全局排除仍是正确不变量，但不是「唯一分支证据」。
- **目标动物 23 必须排除 23 与 24 两条记录**（两者 `animal` 都是 23）。
- **分组顺序（必须照此）**：先按**目标层内、该神经元下实际可用**的记录分组 → 组内按动物合并矩 → 动物矩等权合并。不得先把不可用记录算进动物再合并。

**权重公式（修正版，考虑实际可用性）**

`wrow = 1 / (donorAnimals * R_a * validRowsInRecord)`

| 符号 | 定义 |
|---|---|
| `donorAnimals` | 该案例供体动物数（去重 `animal`） |
| **`R_a`** | **该动物在本案例中「实际贡献」的记录数**——即该神经元可用且 cache `count > 0` 的供体记录数。**不是**该动物在池中的记录数 |
| `validRowsInRecord` | 该记录在本神经元/本窗口内实际有效行数（有限特征且有限真值） |

> **关键修正**：此前写作「an0 对 animal 23 恒为 2」是**错的**。2 只是 `R_23` 的**上界**（池里确有 23、24 两条）。逐神经元可用性（该通道在该记录存在、前缀归一化尺度有效、`count_{h10}[channel] > 0`）**可能只留下其中一条**，此时 `R_23 = 1`；若两条都不可用则该动物不进入组，`donorAnimals` 也要相应减 1。**不得**用固定的 `R_23 = 2`。

因此：**若要行使「同一层内一动物多记录」这一分支，必须选一个 an0 source 案例，且在该案例、该神经元下 23 与 24 都实际贡献**——这是**结构/可得性选择**，并需在证据里写明「本案例 23 与 24 均通过可用性筛选」。若找不到这样的案例，该分支在本队列中**未被覆盖**，须如实标注而不是假装覆盖。

- 独立性要求：**不得**调用 Good 的 fit helper 或复制其权重代码路径；用「原始供体行 + 独立构造的设计矩阵」做**增广最小二乘**（见 3.5/3.6）。
- 校验：(a) 每动物总权重 = `1/donorAnimals`；(b) 移除任一动物后其总权重为 0；(c) 目标动物权重恒为 0；(d) 断言 `R_a` 等于该案例内该动物的实际贡献记录数，并与 `donorAnimals` 自洽（若某动物 `R_a = 0`，它不得出现在 `donorAnimals` 里）。

### 3.4 精确的 early/guard/near/recent/far 掩码（归一化 truth vs snapshot）
- 独立实现零基半开区间，**帧号由 `first_frame`、`half_period_frames`、`N`（完整周期数）显式算出**，不读 Good 的掩码数组：
  - `early_calibration = [0, 2)` cycles
  - `guard_1 = [2, 3)`
  - `near_assessment = [3, 5)`
  - `recent_calibration = [N-5, N-3)`
  - `guard_2 = [N-3, N-2)`
  - `far_assessment = [N-2, N)`
  - 帧号换算：`frame = floor(first_frame + k*half_period_frames)`（k 为半周期序号），与旧 core `split_bounds`/`known_series` 的取整规则一致。
- `N>=10` 时六块**互不重叠**：逐案断言区间交集为空、并集不越过记录末尾、且 `N` 取自 `complete_post_onset_cycles`（primary 13–23）。
- `all24` 敏感性：`N>=5`，只允许 early / 单 guard / far；断言不生成 near/recent 结论。
- 归一化 truth 必须与**同一**前缀校准（`prefix_max_seconds=60`、`end_before_first_stimulation_frames=1`、`minimum_prefix_frames=30`、`minimum_std=1e-8`）对齐；独立复算前缀 mean/std 并与快照对照。

### 3.5 代表性校准 ridge（独立增广最小二乘）
- 独立实现：把「校准参数的 design 行」**增广**到供体加权系统后求解，**不复制 fit helper**：
  - 参数化与协议一致：`A(t)+K_d(t)+c`（offset，1 参数）／`+g*K_d(t)`（gain，2 参数）／`+delta_d*(s-s_center)`（drift，2）／`+delta_p*P(t)`（phase，2）／`+U*delta_beta`（five-coefficient，6）。
  - **中心化标准化**：`sd_cal(x)=sqrt(mean((x-mean_cal(x))^2))`（`ddof=0`，总体 SD），`z=(x-mean_cal(x))/sd_cal(x)`。
  - **零修正先验**：惩罚作用在 `delta_*` 上（`alpha=0.001`），**不**把 `beta_target` 拉向 0。
  - **截距不惩罚**（unpenalized `c`）。
  - 求解（**强制**）：必须走**增广最小二乘矩阵**路径——把 `[sqrt(w)*Zc ; sqrt(alpha)*P] z = [sqrt(w)*yc ; 0]` 交给 `np.linalg.lstsq`，**不得**只做正规方程。正规方程路径仅保留为自测交叉核对（`verify_core.augmented_ridge_solve` 已实现并于自测中与正规方程路径比对一致）。
- 校验：残差梯度接近 0；`rank` 满秩；奇异值/条件数一并记录。
- 校验：(a) 与 Good 保存的系数/预测在 `float64` 容差内一致；(b) 用**独立**构造的解析小例子（已知闭式解）验证求解器本身；(c) `alpha=0` 时退化为 OLS，与独立 OLS 一致。

### 3.6 代表性 SOURCE ridge（真实加权原始供体行）
- **必须用 actual weighted raw donor rows**，权重按 §3.3 的 `wrow`，**不复制 fit helper**、不读 Good 的充分统计量作为捷径（可作为**二次交叉核对**，但不能作为主证明）。
- 构造：`Y = b + d*s + U*beta`（input-only 主读出，列 `[drift, u, f1, f3, f10, f30]`），逐供体行加权后**用增广最小二乘**（`np.linalg.lstsq` 作用于 `[sqrt(w)*Xc ; sqrt(alpha)*P]`），截距不惩罚。
- 零方差列走冻结的 **`sd = 1.0` 回退约定**（该列标准化后为 0、惩罚 delta 为 0、不产生效应），**不**因常数列报错。
- 校验：(a) 与 §3.5 的增广路径在同一案例上给出一致结果（两条独立路径互证）；(b) 与 Good 保存结果一致；(c) 权重和/动物总权重断言同 §3.3。

### 3.7 代表性覆盖矩阵
- **ASEL 单独**、**ASER 单独**、`prespecified_sensory`（4 名单中实际出现者）、`all_named`
- 两个麻醉层（an0 / an1）
- `primary` 与 `all24`
- 以上每种组合报告：fit 状态、供体动物数与来源记录、校准/评分有效帧数、matched-support 状态、适用时的 effective gain、MSE、MAE。
- 缺失标签/不支持通道/不可估拟合/未定义对比**全部保留**并显式标为缺失（不静默丢弃）。

### 3.8 （可选）input-only D4 复现
- 仅**固定数组**的技术复现：`[u,u^2,f1,f3,f10,f30]` 与 `[u,f1,f3,f10,f30]` 在 dt=0.25 s、540 s、18 区间、seed 20261030、显式命令序列下，报告 SVD/rank/2-norm condition 与中心化单位尺度 condition；rank 容差 `max(dims)*eps*largest_sv`。
- **无神经 Y**，不产生生物结论；只复现协议里已冻结的四个调度与两条审计。
- 结论仅限「命令设计矩阵」；**不得**外推到钙历史秩或神经可辨识性。

---

## 4. 独立性与可复现要求

- 解释器：`/Users/yanlu/Library/CloudStorage/GoogleDrive-arkw.hideki@gmail.com/マイドライブ/brain_moe_pinn/.venv/bin/python`（已核实 NumPy 2.4.6 / SciPy 1.17.1）。
- **fresh script imports**：每个核验脚本独立进程启动，不依赖上一个脚本的运行时状态；不 `import` Good 的模块（只允许把只读数据文件当输入）。
- 不新增 API、不安装包、不用 GPU、不下载数据集。
- 所有输入先按冻结 manifest 的 SHA-256 校验（`dataset_manifest_sha256`、`previous_protocol_sha256`、`previous_pure_core_sha256`、`previous_training_cache_manifest_sha256`）；不符即停，不继续。
- 输出写入 `independent/`（证据 + 每案的独立数值），**不写** Good 的目录。

---

## 5. 当前状态与等待事项

- 状态：**已读**新冻结协议 `experiments/toyoshima_gain_kernel_20261030/protocol.json`（`status: FROZEN_EXPLORATORY_BEFORE_NEW_FITS`）、`DESIGN_NOTES.zh-CN.md`、`metadata_feasibility.json`、旧 `analysis_core.py`（含 232–246 的 `fit_ridge`）、旧 `transfer.py` 供体加权、`dataset/manifest.json`。
- Good 正在冻结/实现，**尚无可用产物**。**不轮询、不对部分产物计算**。
- 等待父任务通知：产物路径 + 案例清单 + schema（数组键名、`.npz` 布局、`result.json` 结构）。

## 6. 已完成的准备工作（primitives，仅解析/合成自测；未读任何神经结果）

`independent/verify_core.py`（独立实现，不 import Good 模块）已写就并通过 **55/55** 自测，证据见 `independent/primitive_selftest_receipt.json`：

| 覆盖项 | 自测内容 | 结果 |
|---|---|---|
| 掩码 | 零基半开区间边界（`N=14` early `[1000,1240)`、far `[2440,2680)`、recent `[2080,2320)`）；primary 六块不重叠且在记录内 | PASS |
| 掩码（all-24） | `N=5` 时**不**生成 near/recent（协议只允许 early/guard/far）；far `[1360,1600)`；保留块仍不重叠 | PASS（此前实现有缺陷，已修） |
| 权重（`R_a` 口径） | `wrow=1/(donorAnimals*R_a*validRows)`，`R_a` = **该神经元实际贡献记录数**；自测覆盖 `R_23=1/2/0`（上界 2 只在实际两条都可用时成立）；每动物总权重 = 1/donorAnimals，全池 = 1；元数据层面的 19 案校验仅证明**上界**等价性 | PASS |
| 供体隶属 | 三条集合条件合取（动物≠目标 AND 同层 AND 可用），可交换、不依赖求值顺序；跨层 15/17 的别层记录由「同层」与「动物不等」**任一**即可移除，因此不称其为唯一分支证明；目标 23 排除 23 与 24 两条 | PASS |
| ridge | `alpha=0` 退化为解析 OLS；`alpha>0` 与稠密闭式解逐位一致；标准化后梯度范数 `<1e-10`（驻点） | PASS |
| 校准（含**非零均值**回归） | offset 臂返回残差加权均值；**raw intercept** `c = mean(r) - mean(X_raw)@coef`（父任务指出的旧 bug 已修：此前 `mean(r - centered_X@coef)` 恒等于 `mean(r)`，在零均值夹具下不可见）；`q=2+linspace(-1,1), r=3+2q, α=0` → `c=3, coef=2`，预测精确；`α=0.001` → 解析收缩解与 raw `c` 双对；常数列走 `sd=1` 回退且效应可忽略 | PASS |
| 增广最小二乘 | `augmented_ridge_solve` 与正规方程路径系数/intercept 一致（`1e-8`）、秩满；后续真实审计**强制**走该路径 | PASS |
| 有限性口径 | `valid_support` 只在声明支持内检查；不支持行的 NaN **不算错**、单独计数、不 zero-fill | PASS |
| 损失 | MSE/MAE 逐元素；`skill` 在基线 ≤1e-12 时返回 `None`；**NaN 输入抛错不修补** | PASS |
| **周期语义修正** | 掩码以**周期**为单位，1 周期 = `2*half_period_frames`（从 `pure_core.cycle_count/cycle_boundary` 读到后**独立重实现**；最初误按半周期，已修正） | PASS |
| **与真实几何一致** | 20 条 primary 的六块帧宽独立算出：early 443–686、near 443–687、recent 442–687、far 443–687，**与 DESIGN_NOTES 声明逐一相同**；六块互不重叠且不越界 | PASS |

**权重与旧两阶段方案的等价性**：对 primary 的全部 19 个（目标动物 × 层）案例，独立实现的 `wrow` 求和与旧「记录等权 → 动物等权」语义给出**相同的总权重（=1）**且**每动物总权重相等**；唯一 `>1 record within stratum` 的供体动物是 **23**（其 23/24 两条记录合并为一个动物份额）。证据在同一 receipt 的 `weighting_check.cases`。

**周期语义的关键修正（值得记录的坑）**：`complete_post_onset_cycles` 是**完整 60 s 周期数**，一个周期 = `2*half_period_frames`。最初我把块边界按**半周期**推进，导致所有帧号缩小 2 倍；该错误会让掩码取到完全不相交的错块。已按 `pure_core.cycle_count/cycle_boundary` 的语义独立重实现并加自测锁死。

**N<10 的一个结构性事实**：`N=5` 时 `far [N-2,N)=[3,5)` 与 `near [3,5)` **完全重合**——这正是协议禁止对 all-24 报告 near/recent 的原因，不是任意的取舍。自测已把该等式作为断言。

**`R_a` 的上界 ≠ 实际值（重要）**：animal 23 在元数据上确有 23、24 两条记录，但那只是 `R_23` 的**上界**。逐神经元可用性（通道存在、前缀尺度有效、`count_{h10} > 0`）可能只保留一条，此时 `R_23 = 1`，且若两条都不可用则该动物根本不进入 `donorAnimals`。因此权重必须用**该案例内该神经元的实际贡献记录数**，`rows_in_donor_animal(..., contributing_sample_ids=...)` 已支持该口径并加了 `R=1/2/0` 四种自测；不能固定 `R_23 = 2`。

**尚未执行**：任何 Good 产物读取、任何神经数组计算、任何真实案例评分。等待父任务给出路径与 schema。

## 6b. input-only D4 复现（已完成，命令数学，无神经 Y）

`independent/input_design_verify.py` ＋ `independent/input_design_receipt.json` ＋ `independent/input_design_arrays.npz`
（literal `.venv/bin/python` 实际 CLI 运行，命令见下）。

**性质标签**：这是对**冻结前已观察**的命令设计诊断（`protocol.json → finite_design_input_only_diagnostic_card`）的**技术复现**；
**不是**新的神经验证、**不是**因果可辨识性证据、**不是** PE 条件检查，也**不**对钙历史秩/可控性/跨协议有效性作任何陈述。

**重建口径**：严格按 card 的声明数组（不取 RNG、不调 seed、不改调度）。`u` 在首个变化帧之前为 0（以断言检查，**不是**靠索引取「前一帧」）。滤波器的**刺激前状态是显式零初始化累加器** `v = np.zeros_like(u)`，并在**首个变化帧即施加递推**，故 `v[first]=(1-exp(-dt/τ))*u[first]`（**不是**延迟的零值）。

> **一个必须避免的取证错误**：首个变化帧在本网格上**恒为 `first = 0`**（四个调度皆如此）。因此用 `v[first-1]` 检查「刺激前状态」会得到 `v[-1]`——NumPy 负索引**回绕到最后一个样本**，那是记录**末尾**的值，与刺激前无关。该索引**不能**作为 pre-state 证据；pre-state 依据是上述零初始化 ＋ 首帧公式 ＋「`u` 在 `first` 之前全为零」的断言。

**结果（与 metadata_feasibility 规划值逐一对照，最大奇异值差 ≤ 5e-10）**

| 调度 | X5 秩 | X5 κ₂（原始 / 中心化单位尺度） | X6 秩 | X6 κ₂ | `max|u²+u|` | 电平数 |
|---|---|---|---|---|---|---|
| fixed30_binary | **5/5** | 52.2225 / 34.6041 | **5/6**（秩亏） | 未定义（Smin≈1e-15） | **0** | 2 |
| fixed30_three_level | **5/5** | 64.4074 / 40.5121 | **6/6** | 75.4640 | 0.25 | 3 |
| aperiodic_binary | **5/5** | 51.2060 / 33.7682 | **5/6**（秩亏） | 未定义 | **0** | 2 |
| aperiodic_three_level | **5/5** | 64.3368 / 39.6743 | **6/6** | 73.5358 | 0.25 | 3 |

四案 `x5_rank_matches`、`x6_rank_matches`、原始/中心化 κ₂ 匹配**全部为真**。

**必须保留的限定**

1. **线性五列在所有四个调度上本来就满秩**——因此**不能**由此得出「周期输入整体不可辨识」这类笼统结论。
2. **二值下 `u²=-u` 精确成立**（`max|u²+u|=0`）：二次项不增加任何方向；**只有** 37.5 mM 这一第三电平打破**这一个二次别名**，并不识别任意静态非线性。
3. **秩亏矩阵的 κ₂ 是浮点噪声比**：本 receipt 保留比值以便连续性，但**不**断言其末位数字，并把「精确退化」标为**未定义**而非「高精度有限值」；满秩 κ₂ 才与规划值在舍入内一致。
4. **抖动只带来很小的 κ₂ 变化**（固定 30 s → 非周期 20/30/40 s：相对变化 **1.95%**），**不**把满秩设计变成亏秩。

**复跑命令**

```bash
cd <repo root>
.venv/bin/python experiments/toyoshima_gain_kernel_20261030/independent/input_design_verify.py \
  --protocol experiments/toyoshima_gain_kernel_20261030/protocol.json \
  --out      experiments/toyoshima_gain_kernel_20261030/independent/input_design_receipt.json \
  --npz      experiments/toyoshima_gain_kernel_20261030/independent/input_design_arrays.npz \
  --planning experiments/toyoshima_gain_kernel_20261030/metadata_feasibility.json
```

## 6c. 训练缓存可用性前提审计（已完成，结构检查，无拟合）

`independent/training_cache_availability.py` → `independent/training_cache_availability.json`
（literal `.venv/bin/python` 实跑）。**只做 key/header/shape/dtype/SHA 检查**；无系数、无关联统计、无测试损失、无重建。

**结论：24/24 全部存在且逐字节 SHA-256 与 `training_cache/manifest.json` 匹配，且每条都含 `h10`（horizon 5/10/20 齐全，无缺 h10 的文件）。** 必需 8 个键（`names`、`calibration_mean`、`calibration_scale`、`mx_10`、`my_10`、`cov_10`、`cross_10`、`count_10`）在全部 24 条中均存在；`names` 为 `<U32`、`count_10` 为 `int64`、其余浮点 `float64`；形状按记录通道数自洽（`mx_10` 为 `[C,23]`、`cov_10` 为 `[C,23,23]`、标定数组长度 `C`）。

> **按指示未复核**：Good 的 3 个成员与冻结 bundle 属于「权威缺失」，本审计**不再检查这些路径或存档缺失**；此处仅覆盖**直接缓存文件**。

**逐神经元 `R_a`（primary 队列，结构可得性，非效应量）**

| 神经元 | an0 贡献动物/记录 | an0 `R_23` | an1 贡献动物/记录 | an1 `R_23` |
|---|---|---|---|---|
| ASEL | 8 / 8 | **1**（仅 23；24 无 ASEL） | 8 / 8 | 0（23 属 an0） |
| ASER | 9 / 9 | **1**（仅 23） | 8 / 8 | 0 |
| BAGL | 11 / 12 | **2**（23 与 24 均贡献） | 8 / 8 | 0 |
| BAGR | 11 / 12 | **2** | 8 / 8 | 0 |

**由此确立的两件事**

1. 我之前把「animal 23 恒有两条记录」当作可用的 `R_23 = 2` 是**错的**：**对 ASEL/ASER 实际只有 1**（record 24 没有这两个标签），**只有 BAGL/BAGR 才是 2**。因此要行使「同层一动物多记录」这一分支，只能用 **BAGL/BAGR** 的 an0 案例；ASEL/ASER 在本队列中**无法**覆盖该分支，必须如实标注而非假装覆盖。
2. **标识符类型陷阱（必须写进任何实现）**：manifest 里 `records[].animal` 是**字符串**（如 `'23'`），`anesthesia` 是整数。写成 `record['animal'] != 23` 会把 str 与 int 比较、结果**恒为 True**，于是**目标动物不会被排除、其记录会静默泄漏**且不报错。所有比较必须同类型，禁止隐式强制转换。本审计全部使用与 manifest 一致的字符串键。

## 6d. 案例计划已冻结（`independent/audit_case_plan.json`，元数据选案）

**在尚未看到任何新神经结果之前**冻结。选案依据仅为 `training_cache_availability.json` 的 **names / count_10 结构性可得性**；**未**使用任何 loss、性能或响应量。若 artifact 就绪时点名的记录缺失，**记录该限制**而不做基于性能的替换。

| ID | 队列 | 目标 | 标签 | 作用 | 元数据核实 |
|---|---|---|---|---|---|
| C1 | primary20 | sample `2`（an0） | ASEL, ASER | 感觉神经元，麻醉 0 | 两者 present，count_10 = 3261；**供体数按标签不同**：ASEL **7** 个动物（R_23=1），ASER **8** 个动物（R_23=1） |
| C2 | primary20 | sample `15`（an1） | ASEL, ASER | 感觉神经元，麻醉 1 | 两者 present，count_10 = 2066；ASEL 与 ASER 都是 **7** 个动物（R_23=0，因 animal 23 属 an0）；animal 15 另有 sample `18`(an0)，目标为 15 时**两者都要排除** |
| C3 | primary20 | sample `2`（an0） | BAGL | **行使 `R_a > 1`**：BAGL 在**全部** an0 记录可用，故供体池同时含 `23` 与 `24` | 供体记录预期含 23、24；`R_23 = 2` |
| C4 | primary20 | sample `23`（an0） | BAGL | **行使目标动物两条记录全排除** | 目标动物 `'23'` 拥有 23、24；供体池**不含** `23`、`24`，供体动物 10 |

**敏感性案 S1（all24，行时钟）**：按规则「3/8/16/21 中数值最小、有 ASEL 或 ASER、且同层供体动物 ≥3；标签 ASER 优先」→ 元数据解析为 **sample `3` + ASER**。**队列必须是 ALL24，不是 primary20**（行时钟敏感性要用全部记录，含裁剪时钟那几条）。

**S1 的供体数已更正**：早前写的「10」是按 **ASEL** 可得性算的，但选定标签是 **ASER**。按 **ASER** 逐记录可得性：an0 有 9 个 primary 动物，加上裁剪记录的 `3/8/21` 三条也都含 ASER，此时留出目标动物 `'3'` → **11 个不同同层供体动物**。ASEL 会给出 10，**只作交叉核对、不作期望值**。仅 **early 校准 + 单 guard + far 评分**，不产生 near/recent 结论，且与 primary20 分开报告。

**artifact 就绪并收到 freeze_manifest 通知后，每个 source case 要证明三块**（**真实加权原始供体行 + 增广最小二乘**，不得调用 Good helper，不得只做正规方程）：

| 块 | 列（0-based，23 特征 AR_level 布局） | 含义 |
|---|---|---|
| primary input-only **6** | `6..11` | drift(6) + `u, f1, f3, f10, f30` |
| phase template **7** | `6, 17..22` | drift(6) + 六个 60 s sin/cos(1,3,5) |
| joint AR **12** | `0..5` 历史（滞后 0,1,2,5,10,20 s，**共六个**）、`6` drift、`7..11` 五输入 | **恰好六个**钙历史列，**没有第七个历史槽**；`A_joint`/`Q_joint` **必须**来自同一次共享拟合，不得用单独 AR 基线替代 |

**校准臂**：primary 六臂 × {early, recent}；secondary 为 10 s 的 early 三臂（shared AR_level / offset / offset+gain on `Q_joint`）。

**勘误（元数据转录错误，无性能信息参与）**

1. **joint AR 12 的列义**：先前写成「七个钙历史滞后 + 第七个历史槽」是**错的**。权威定义见旧 core `examples()`（`lags` 取自 `protocol.prediction.history_lags_seconds`，共 **6** 个）与 `channel_examples()`；正确为 **6 个历史列（0..5）+ drift(6) + 5 输入(7..11) = 12**。
2. **供体数必须按「选定字面神经元」逐条算**：先前 C1/C2 只给了一个通用动物数、S1 用 ASEL 的可得性对应 ASER 标签，均为错误。修正后如上表与 S1 所述。
3. 案例 ID、选定标签、队列归属**均未改变**；未使用任何 loss/性能/神经结果做选案或替换。

**供体可得性强规则（后续审计的硬门槛）**：每一个供体池都必须按**该神经元自己的字面名**且该文件内 `count_10 >= 140` 构造；**不得**用泛化的「ASE」成员、ASEL/ASER 并集或其它标签的可得性来替代。当两标签可得性不同时（C1 即如此：ASEL 7 vs ASER 8），**两个标签各自独立算供体池**。

**与样例案无关、始终要做的**：全案例 MSE/MAE、全层级聚合（record→animal→层）、全掩码审计（early/guard/near/recent/far，N≥10 不重叠）、全案例供体排除与 `R_a` 权重核查。

## 7. 复读事实的命令（可审计，只读）

```bash
cd experiments/toyoshima_control_20261029
.venv/bin/python - <<'PY' 2>/dev/null || "../../.venv/bin/python" - <<'PY'
import json
m=json.load(open('dataset/manifest.json'))
for r in m['records']:
    print(r['sample_id'], r['animal'], r['anesthesia'], r['frames'], r['complete_post_onset_cycles'])
PY
```
（在项目根目录时用 `.venv/bin/python`。）
