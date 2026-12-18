# MAGI-HG M7｜输入驱动动力学（Input-driven Dynamics）设计稿

| 项目 | 值 |
|---|---|
| 性质 | 设计稿（非预注册；无执行、无数据读取、无新信号访问）；`scored=false` · `promotion="none"` |
| 方向来源 | 2026-12-16 用户指示 M7 = Input-driven Dynamics。原方向序列表中「行为、运动、刺激与状态依赖响应」列于 `docs/MAGI_HG_DIRECTION_FREEZE_M6_INTERFACE.zh-CN.md` §2 的 M6-2 行；M6-2/M6-3 已分别于仿真门阶段终止（`docs/MAGI_HG_M6_2_NONLINEAR_RESULTS.zh-CN.md`、`docs/MAGI_HG_M6_3_PEM_RESULTS.zh-CN.md`），自主非线性路线的机器族结论不改变 M7 的输入驱动问题 |
| 现有队列 | n=7：CSH_ZAD_025、PL050、KS043、UCLA048、DY_016、PL033、DY_009（`results/magi_hg/m6_1_decomposition_v1_screen.json` 的 `cohort`；协议 `results/magi_hg/m6_1_decomposition_v1_protocol.json`） |
| 现有窗口/模型 | [0,180)s；fit [0,110)，embargo [110,120)，origins 120..167s，horizon 1s，bin 50ms，k=4；P/NB/G/H0/SL/FH/PI 臂（`results/magi_hg/m6_count_lds_v2_protocol.json` 的 `data_interface`/`model`；`results/magi_hg/m6_1_decomposition_v1_protocol.json` 的 `arms`/`endpoints`） |
| 拟议模型类 | $z_{t+1}=A z_t+B u_t+w_t$，$w_t\sim\mathcal N(0,Q)$；观测 $y_{i,t}\mid z_t\sim\mathrm{Poisson}(\Delta t\exp(c_i^\top z_t+b_i))$（NB 为可选镜像，同 `m6_plds.py`） |
| 拟议核心端点 | $R(I3)-R(I1)$，操作化 $I(Y_{t+h};F_t\mid U)$；负值支持给定输入后神经历史的增量预测信息 |

## 1. 科学问题与 estimand 操作化

M6-1 在无输入、固定 [0,180)s 窗口上已给出在线历史新鲜度的支持性负向裁决：$P-FH$ 均值 $-0.0374$ nats，7/7 动物为负，精确 Wilcoxon $p=0.0078$（`results/magi_hg/m6_1_decomposition_v1_analysis.json` 的 `P_minus_FH_P.wilcoxon_negative`；`docs/MAGI_HG_M6_1_LATENT_DECOMPOSITION.zh-CN.md` §2）。该裁决尚未控制已知外源输入。M7 的核心问题是：

> 在给定因果可用的已知外源输入 $U$ 后，神经历史 $F_t$ 对 $Y_{t+h}$ 还剩多少预测信息；以及输入是否以加性方式进入状态转移，还是通过输入依赖的转移矩阵 $A(u)$ 改变动力学。

**信息集与因果边界。** 令 $F_t=\sigma(y_{i,s}: s<t)$ 为原点 $t$ 之前严格更早的神经计数历史；令 $U_t=\sigma(u_{m,e}:\tau_{m,e}<t)$，其中 $\tau_{m,e}$ 为输入事件/样本的**可用时刻**（实验预设时刻或实际发生时刻，见 §2、§5）。谓词一律取严格小于原点：与 M6-0 v3 评分口径「state at origin O consumes only counts in bins strictly before O ([0,O) absolute)」一致（`results/magi_hg/m6_count_lds_v2_protocol.json` 的 `scoring.causality`），并与现有因果轮特征 `searchsorted(..., side="left") - 1` 一致（`experiments/magi_hg_round/m0_ibl.py` 的 `_window_inputs`）及 PI3 过去半开窗一致（`experiments/magi_hg_round/pi3_ibl_assay.py` 的 `wheel_features`/`task_features`）。

**目标与评分单位。** $Y_{t+h}$ 为未来 1 s 视界的逐单元计数（50 ms × 20 箱），沿用 M6 的 proper scoring：每臂在每个原点输出逐单元逐箱预测计数分布，在非负整数格点 $0\ldots N_{\mathrm{grid\_max}}$ 上取负对数似然（`N_GRID_MAX=200`，尾部质量并入末箱；`m6_plds.py:_mixture_pmf`；`results/magi_hg/m6_count_lds_v2_protocol.json` 的 `scoring`）。动物内配对同原点、同单元、同视界箱；动物统计量为主单位（`results/magi_hg/m6_1_decomposition_v1_protocol.json` 的 `endpoints.scoring_unit`）。

**条件互信息操作化。** 对信息集 $(F_t,U_t)$ 与 $U_t$ 的两个预测分布 $p(Y\mid F,U)$、$p(Y\mid U)$：

$$
I(Y_{t+h};F_t\mid U_t)=\mathbb E\!\left[\log\frac{p(Y_{t+h}\mid F_t,U_t)}{p(Y_{t+h}\mid U_t)}\right].
$$

以各臂配对 NLL 均值 $R(a)=\frac{1}{|O||I||B|}\sum_{t,i,b}-\log q_a(y_{i,t+b}\mid\cdot)$ 定义经验端点 $\Delta_{ab}=R(a)-R(b)$（负值表示 a 臂更好）：

| 端点 | 定义 | 对应信息量 | 预注册方向 |
|---|---|---|---|
| E_input | $R(I1)-R(I0)$ | 输入编码模型相对固定率的预测信息；$I(Y;U)$ 的经验代理 | 负向支持（描述性） |
| E_hist | $R(I2)-R(I0)$ | 无输入时神经历史相对固定率的信息 | 负向支持 |
| E_hist_given_U（核心） | $R(I3)-R(I1)$ | 控制输入后神经历史的增量；$I(Y;F\mid U)$ 的经验实现 | **负向支持（主端点）** |
| E_input_given_F | $R(I3)-R(I2)$ | 控制神经历史后输入的增量；$I(Y;U\mid F)$ | 负向支持（次端点） |
| E_AofU | $R(I4)-R(I3)$ | 输入依赖转移矩阵相对加性输入的增量 | 负向支持（M7-2 次端点） |

全部臂必须在同一组原点、单元与视界箱上计算 NLL，且输出同一计数格点分布，才能使下述 telescoping 恒等式精确成立（对同一批观测）：

$$
R(I3)-R(I0)=\underbrace{R(I1)-R(I0)}_{E_{\mathrm{input}}}+\underbrace{R(I3)-R(I1)}_{E_{\mathrm{hist}|U}}
=\underbrace{R(I2)-R(I0)}_{E_{\mathrm{hist}}}+\underbrace{R(I3)-R(I2)}_{E_{\mathrm{input}|F}},
$$

$$
R(I4)-R(I0)=\big[R(I3)-R(I0)\big]+\big[R(I4)-R(I3)\big].
$$

边界声明：NLL 差是冻结模型类与有限样本下的预测信息估计，不是无模型互信息、不是干预因果效应；逐单元边际评分不能衡量跨单元联合相关（与 M6-1 勘误同一边界，`docs/MAGI_HG_M6_1_ERRATUM.zh-CN.md` §2、§4）。若各臂预测分布在同一格点上归一化且共享观测，端点可精确配对；模型错配与 Monte-Carlo 积分误差的残余量级须在协议中声明并以同种子配对控制（`results/magi_hg/m6_1_decomposition_v1_protocol.json` 的 `endpoints.scoring_unit`；`m6_plds.py:_pmf_from_gaussian`）。

## 2. 输入清单与因果可用性矩阵

**判据。** 「预先可知」仅指可用时刻 $\tau$ 严格早于事件发生、且存在于冻结实验调度/资产中的信息；当前仓库没有任何预调度刺激表或未来事件计划资产，故已解码的刺激/反馈时间戳均按**实际发生时刻**处理，除非 M7-0 另行冻结预调度源。对所有通道，原点 $t$ 可用输入仅含 $\tau<t$ 的事件/样本；行为事件（运动、舔水、选择、反馈）原则上只在发生后才存在，不能作为更早原点的输入。原代码的空值处理和窗口语义为：`m0_ibl._read_trials` 读 `TRIAL_COLS`（`m0_ibl.py:23`），`m0_ibl._window_inputs` 校验 `a <= stim <= feedback <= b` 并取 `searchsorted(wheel_t, edges, side="left")-1`，`m1_ibl_temporal._windows_cover_behavior` 以 `finite(a+b+stim+back+choice) & (a<=stim) & (stim<=back) & (back<=b) & (a<b)` 定义有效试次。

| 输入通道 | (a) 预先可知性 / 因果方向 | (b) 时间分辨率 | (c) 现有 ingestion 资产（已核验路径/列） | (d) 时钟对齐 / 实施风险 |
|---|---|---|---|---|
| 视觉刺激对比度 L/R 身份 | 任务/刺激设计变量，试次开始或呈现前由任务逻辑确定；当前仓无预调度/对比度列证据，严格口径按试次可用时刻记账，不得用未来结果反推 | 试次级；50 ms 箱仅能编码为类别或最近试次事件距 | **无现有 loader 读取**：`m0_ibl.py:23` 的 `TRIAL_COLS` 仅 `intervals_0, intervals_1, stimOn_times, feedback_times, choice`；同 `_ibl_trials.table.<uuid>.pqt`（`m0_ibl_sources.py:224`）可新增列投影，但列名/存在性仓内无字符串证据，须 M7-0 schema 核验后冻结 | 中：与试次表同轴则继承 bpod/AP 对齐；需 as-of 事件时刻与未来试次隔离 |
| 刺激呈现时刻 `stimOn_times` | 实际事件时刻；无预调度资产时只在 `stimOn_times < t` 后进入 $U_t$；未来视界内呈现不得用于原点 $t$ | 单试次时间戳，会话秒轴；50 ms 箱精确 | **已有**：`m0_ibl.py:23 TRIAL_COLS` 含 `stimOn_times`，`_read_trials` 读取；`pi3_ibl_assay.py:28 TASK_KEYS` 已用于「最近严格更早事件距」（上限 180 s，`task_features`）；sidecar 对象 `_ibl_trials.table.<uuid>.pqt`（`m0_ibl_sources.py:224`，`results/magi_hg/m0_ibl_v1_protocol.json sources.trials_revision="alf/#2025-03-03#"`） | 低-中：继承 trial 表 session 轴与 bpod 门；7/7 bpod_pass（见下表）；边界不泄漏即可 |
| Go cue 时间 | 行为事件时刻；仅发生时可知，无预调度证据 | 单事件时间戳（若列存在；仓内未核验） | **无现有 ingestion**：仓内无 `goCue` 字符串、无列读取；需在 `_ibl_trials.table` schema 核验后新增列投影 | 未知：同 trial 表时钟则低；须核验列存在、NaN、顺序 `goCue` 与 `stimOn/feedback` 关系 |
| 反馈时间 `feedback_times` | 行为事件时刻（结果反馈发生后才有）；仅在 `feedback_times < t` 后可用 | 单试次时间戳，会话秒轴 | **已有**：`m0_ibl.py:23 TRIAL_COLS` 含 `feedback_times`，`_read_trials` 读取；`pi3_ibl_assay.py:28 TASK_KEYS` 已使用（`task_features`）；`m1_ibl_temporal._windows_cover_behavior` 校验 `stim<=feedback<=b` | 低-中：同 trial 表时钟；注意 NaN 试次过滤与边界 |
| 反馈类型/结果（hit/miss 等） | 行为结果变量，在响应/反馈后确定；只可在结果发生后作为过去事件，不得先于发生用于预测 | 试次级离散类别（字段名/编码仓内未核验） | **无现有 ingestion**：`TRIAL_COLS` 不含 `feedbackType`/outcome；`_read_trials` 未读；需 M7-0 schema 核验并新增列投影 | 中：与 choice/结果耦合；任何用结果回推特征的路径须阻断 |
| 轮位置/速度（wheel） | 连续行为测量，只有已记录样本存在；严格 as-of：最后样本 `< t`；未来速度/位移不可用于原点 $t$ | 原生采样约 1 kHz：`results/magi_hg/pi3_ibl_local_v1_1_results.json` ZM_2240 `median_step_s=0.0009998999998970248`，三段 180 s 的 `wheel_samples` 为 52,566 / 50,307 / 46,838，`wheel_max_gap_s` 0.76–2.80 s；可聚合到 50 ms 箱 | **已有发现/下载与因果特征机器**：`m0_ibl_sources.py:226-227` 发现 `_ibl_wheel.timestamps.<uuid>.npy` / `_ibl_wheel.position.<uuid>.npy`；`m1_ibl_temporal.SIDECARS` 含 `wheel_t, wheel_x`；`m0_ibl._window_inputs` 以严格前一样本算 `np.diff(wheel_x[asof])`；`pi3_ibl_assay.py` 的 `LAGS_S=0..7`、`clip_stream`、`wheel_features`、`targets` 实现半开过去 1 s 窗位移与未来目标；`pi3_ibl_local.py:_phase_coverage` 记录样本/最大间隙/覆盖。**但 M6-0/M6-1 未取 wheel**：`m6_count_lds_v2.py:_fetch_sidecars_m6` 在 wheel 缺失时跳过，`results/magi_hg/m6_count_lds_v2_protocol.json execution_revisions` 与 `results/magi_hg/m6_1_decomposition_v1_protocol.json` 声明 wheel 免取；`m6_count_lds_v2_admission.json` 记录 CSHL053 的 `wheel_sidecar_dropped` 每个数组 18,480,840 字节 | 中-高：PI3 六鼠侧车逐字节复用且覆盖通过（`results/magi_hg/pi3_ibl_local_v1_1_results.json` `coverage_matches_archived_admission=true`），但当前 7 鼠 M6 链无 wheel；M0 `budget.max_wheel_array_bytes=16,777,216` 可能不足（CSHL053 已超限），需 M7-0 清点并在冻结前调整预算/列投影；间隙与 as-of 边界需测试 |
| 舔水事件（licks） | 行为事件，只有发生后才存在；不可预知 | 仓内无定义/未核验（事件级） | **无现有 ingestion**：仓内无 `_ibl_lick`/lick 侧车、无 loader 引用；需新增发现、下载、schema 与时间基核验 | 高：时钟/列名/采样未知；必须先做元数据清点并冻结 |
| 瞳孔（pupil） | 生理连续测量，采集/处理后样本；仅过去样本可用 | 仓内无定义/未核验（视频帧级或处理后流） | **无现有 ingestion**：仓内无 pupil 资产、无 loader 引用；需新增 | 高：视频/相机时间基未与 AP 同步，需独立时钟对齐验证 |
| 身体运动（body motion） | 连续行为测量；仅已发生样本可用 | 仓内无定义/未核验（视频帧级或姿态流） | **无现有 ingestion**：仓内无 body/video/pose 资产、无 loader 引用；需新增 | 高：跨设备时钟与图像质量门均未建立 |

**已解码但不作为 M7 输入的列。** `choice` 在 `TRIAL_COLS` 中已读取（`m0_ibl.py:23`），但它是试次响应后的行为结果，只在选择发生后可用，且 `pi3_ibl_assay.py` 明确未使用 choice/对比度/结果（`docs/MAGI_HG_PI3_IBL_BEHAVIOR.zh-CN.md` §3）；`intervals_1` 为试次结束；`_ibl_trials.intervals_bpod`（`m0_ibl_sources.py:225`）只用于 bpod 时钟门（`m0_ibl._bpod_alignment`），不是输入；`passingSpikes.table` 仅用于神经计数目标与 $F_t$。

### 2.1 现有 7 动物时钟对齐与窗口覆盖证据

| 动物 | 来源 | bpod_rows | bpod_rate | bpod_p95_s | bpod_pass | ap_anchor_span_s | AP p99/max (s) | complete_trials in [0,180)s | task / wheel coverage |
|---|---|---:|---:|---:|---|---|---|---:|---|
| CSH_ZAD_025 | `m6_count_lds_v2_admission.json` eligible | 1053 | 1.000002480988084 | 1.4761e-4 | true | [-5.3369e-5, 5779.9519] | 2.842e-14 / 2.842e-14 | 42 | false / false |
| PL050 | 同上 | 702 | 0.9999986008887223 | 2.7976e-5 | true | [-6.6324e-5, 4099.9614] | 1.421e-14 / 2.842e-14 | 33 | false / false |
| KS043 | 同上 | 514 | 1.0000096402779126 | 1.8296e-5 | true | [2.508e-6, 4759.9937]（首结点 +2.5 µs，使用 25 ms 半箱松弛） | 1.421e-14 / 2.842e-14 | 15 | false / false |
| UCLA048 | 同上 | 458 | 1.0000162932306806 | 2.3346e-5 | true | [-2.6930e-5, 3940.0024] | 1.421e-14 / 2.842e-14 | 35 | false / false |
| DY_016 | `m6_1_decomposition_v1_screen.json` eligible | 438 | 1.000002802860343 | 5.4744e-5 | true | [-5.6650e-5, 4179.9576] | 2.842e-14 / 2.842e-14 | 30 | false / false |
| PL033 | 同上 | 659 | 1.0000002945890594 | 3.3529e-5 | true | [-2.1783e-5, 4439.9552] | 1.421e-14 / 2.842e-14 | 18 | false / false |
| DY_009 | 同上 | 402 | 1.0000039087898671 | 5.4170e-5 | true | [-5.6952e-5, 3499.9681] | 1.421e-14 / 2.842e-14 | 43 | false / false |

AP 门限与记录：7/7 `ap_checks=2048`、`ap_pass=true`，节拍 `ap_knots` 分别 290/206/239/198/210/223/176（原 4 鼠见 `results/magi_hg/m6_count_lds_v2_custodian.json`，新 3 鼠见 `results/magi_hg/m6_1_decomposition_v1_screen.json` 的 `custodian[].ap`）；bpod 门限来自 `results/magi_hg/m0_ibl_v1_protocol.json clock_gate`：`max_bpod_affine_rate_error=0.001`、`max_bpod_affine_p95_residual_s=0.15`、`max_ap_map_p99_error_s=0.002`、`max_ap_map_worst_s=0.01`、`min_bpod_matches=50`。KS043 的 `+2.508e-6 s` 首结点与 25 ms **半箱松弛**见 `docs/MAGI_HG_M6_0_V1_V2_ERRATUM.zh-CN.md` §2、§4 与 `m6_count_lds_v2_protocol.json` 的 `execution_revisions`（`ANCHOR_SLACK_S=0.025` 在 `experiments/magi_hg_round/m6_count_lds_v2.py`/`v3.py`）。

**窗口覆盖事实。** 7/7 的 `task_coverage_pass=false`、`wheel_coverage_pass=false`，但 `complete_trials` 为 15–43，说明 [0,180)s 内**实际已有试次事件**（不是空任务段）；标志为 false 的直接原因是 `m1_ibl_temporal.py:_windows_cover_behavior` 要求 `left[0] <= start` 且 `wheel_t[0] < start`，而窗口起点为会话 0 s、首个试次/轮时间戳均晚于 0 s。M6-0/6-1 的 `behavior/trial coverage is recorded but NOT gated` 见 `results/magi_hg/m6_count_lds_v2_protocol.json execution_revisions` 与 `experiments/magi_hg_round/m6_count_lds_v2.py` 的 `admit_one` 文档字符串。M7 不得沿用这一未验证覆盖的窗口作为 in-task 窗口；须按 §4 重切并使覆盖门真正通过。

## 3. 臂梯 I0–I4：定义与逐臂拟合/评分要点

所有臂共享同一计数目标、同一原点集合（相对新窗口起点 $t_0$ 的 120..167 s）、1 s 视界、50 ms 分箱和同一评分格点（`N_GRID_MAX=200`，末箱吸收尾部，行和验收到 1e-9）。I2/I3/I4 沿用 M6 Laplace-EM 与 Monte-Carlo 预测机器（`m6_plds.py:fit_plds/_filter_history/_pmf_from_gaussian/predictive_count_pmf`；`m6_count_lds_v3.py:score_animal` 的配对种子与 `scored` 口径）；I0 复用 `m6_count_lds.py:poisson_homogeneous_pmf` 与 H0 评分；I1 为新增 Poisson GLM 编码基线，不进入潜变量滤波。

| 臂 | 定义（生成/预测模型） | 拟合 | 评分与要点 |
|---|---|---|---|
| **I0** 固定率 | 逐单元齐次泊松，速率 $\hat\lambda_i=$ 拟合窗计数均值$/ \Delta t$；无历史、无输入 | 闭式；`poisson_homogeneous_pmf` | 常数计数 pmf；作为 E_input 与 E_hist 的共同参照 |
| **I1** 输入编码模型 | 逐单元 Poisson GLM：$y_{i,t}\sim\mathrm{Poisson}(\Delta t\exp(\alpha_i+\sum_m\beta_{i,m}f_m(t)))$；$f_m(t)$ 仅由 $U_t$（可用时刻 $<t$ 的输入）构造，不用神经历史、不用 future | 每单元 Poisson MLE/IRLS；特征集、滞后长度、岭罚/惩罚网格与截断在拟合窗内按时间扩展折选择（模式参考 `pi3_ibl_assay.py` 的固定滞后窗与 `pi3_ibl_local.py` 的拟合段选择纪律）；拟合窗之外冻结 | 独立单元 Poisson pmf 在同一格点；不使用潜态；必须包含「无输入」截距嵌套作内部对照 |
| **I2** 神经历史（无输入） | 现有 Poisson Count LDS：$z_{t+1}=Az_t+w_t$，$y_{i,t}\mid z_t\sim\mathrm{Poisson}(\Delta t\exp(c_i^\top z_t+b_i))$，$k=4$；与 M6-1 P 臂同构但须在新 in-task 窗口重拟合 | `m6_plds.fit_plds` Laplace-EM：2 次初始化（矩+冻结抖动）、最多 50 迭代、相对容差 1e-5、A 谱半径上界（`m6_plds.py` 默认 `spectral_cap=0.995`；`m6_1_decomposition_v1_protocol.json estimation` 的迭代/初始化设置）；拟合只用 fit 工件 | 因果滤波消费原点前严格 `<O` 的计数与历史，开环 1 s 20 箱预测 pmf（`predictive_count_pmf`，`MC_DRAWS=256`，冻结种子基 `mc_seed_base=90601`，逐原点 seed=`90601+oi*7919+(0 for P)`，同 `m6_count_lds_v3.py:score_animal`）；NB 镜像同 `m6_plds` 可选次端点 |
| **I3** 神经历史 + 已知输入（加性） | $z_{t+1}=A z_t+B u_t+w_t$，观测同 I2；$A$ 不依赖输入，输入只经 $B u_t$ 进入转移；$u_t$ 为 $t$ 时刻因果可用输入向量（多通道按 §2 冻结特征定义） | 扩展 Laplace-EM：E 步条件均值转移含 $B u_t$；M 步联合回归 $z_{t+1}$ 对 $[z_t;u_t]$（带 ridge/协方差地板与谱半径 cap）；先过仿真恢复门（合成 PLDS+B 数据）再跑真实拟合；初始化与迭代上限继承 M6-1 | 滤波在原点前只见已发生的 $u_{<O}$；horizon 内未来输入必须遵守 §5：无预锁定调度资产时非预设行为通道固定 0/拟合窗均值，不得用未来事件；预测 pmf 同 I2（256 draws、配对种子）；核心 E_hist_given_U = R(I3)−R(I1)，E_input_given_F = R(I3)−R(I2) |
| **I4** 输入依赖转移矩阵 | 条件线性、输入依赖转移：$z_{t+1}=(A_0+\sum_{m=1}^{M}u_{m,t}A_m)z_t+B u_t+w_t$；只选 1–2 个预先声明标量输入通道（如轮速度/位移符号或刺激侧别），$A(u)$ 对观测输入线性、对 $z$ 线性；禁止 $z$ 的非线性项（避免重入 M6-2/M6-3 不可判决机器族） | 扩展 Laplace-EM：E 步用时间变化 $A_t=A_0+\sum_m u_{m,t}A_m$；M 步增广回归（特征 $z_t$、$u_{m,t}z_t$、$u_t$）带逐通道/低秩正则与稳定约束（观测输入支撑上 spectral radius<1）；先过硬仿真门：**功效**（输入依赖真值可恢复）与 **特异性**（纯加性真值下 E_AofU 不产生幻影收益，吸取 M6-3 教训，`docs/MAGI_HG_M6_3_PEM_RESULTS.zh-CN.md`） | 仅当 M7-1 门通过且 I3 端点归档后执行；评分同 I2/I3；主端点 E_AofU=R(I4)−R(I3)；特异性门失败即终止，不做真实数据评分 |

**复用程度与明确不重用项。** 可复用：`m0_ibl_sources.py` 的 sidecar 发现与 SHA/ETag 台账、`m0_ibl.py` 的 registry/clock gates/`_bpod_alignment`/`_read_trials`、`m1_ibl_temporal._windows_cover_behavior`、`m3_ibl_short_replication.py` 的 `IBLClient` 字节范围 GET 与 `m2_ibl_loao_v2._clock_screen`、`m6_count_lds.py`/`v3.py` 的 custodian 封存与 `score_animal` 框架、`m6_plds.py` 的 Laplace-EM/滤波/预测 pmf、`pi3_ibl_assay.py` 的因果轮/试次特征与 `clip_stream`。不重用：M6-0/M6-1 的 [0,180)s 封存计数与拟合字节（窗口将由 §4 改变；若 M7-0 保留旧窗口相关面板只能作为明确声明的对照，不得混入新窗口主分析）；M6-1 的 fit bytes 不能作为新窗口 I2 的等价拟合。

## 4. 数据窗口重设计

**现状证据。** 现有 `m6_count_lds_v2_protocol.json data_interface` 固定 `window_s_half_open=[0,180]`、`fit_end_s=110`、`embargo_s_half_open=[110,120]`、`eval_origins_s=120..167`、`bin_ms=50`、`horizon_s=1.0`；M6-1 继承该窗口（`results/magi_hg/m6_1_decomposition_v1_screen.json` 中 `selected.windows_s_half_open=[[[0,180]]]`；`m6_1_decomposition_v1_protocol.json` 的 `transport.rule` 也写明 row groups covering `[0,180)s`）。§2.1 证据表显示该窗口在 7/7 动物上 `task_coverage_pass=false`、`wheel_coverage_pass=false`，且 `complete_trials` 为 15–43（KS043=15、PL033=18 低于 `min_complete_trials_per_phase=20`，`results/magi_hg/m6_1_decomposition_v1_protocol.json enrollment`）。因此 M7 不能把 [0,180) 当作已覆盖 in-task 窗口直接使用，必须在保持相同统计几何（180 s 窗、110 s fit、10 s embargo、48 origins、1 s horizon、50 ms 箱）的同时，将起点 $t_0$ 重锚到任务覆盖通过的位置并冻结窗口。

**方案比较。**

| 方案 | 定义 | 优点 | 代价/风险 | 结论 |
|---|---|---|---|---|
| A 固定会话偏移 in-task 窗 | 对所有动物取同一固定偏移如 $[s,s+180)$，$s$ 先冻结（如 300 s） | 会话时间统一、无试次选择偏差 | 可能落入试次稀疏、wheel 长间隙或提前结束段；必须逐鼠筛覆盖，失败率不可控 | 备用/敏感性 |
| B trial-aligned 180 s 窗（推荐主方案） | $t_0=\lceil$ 首个 `intervals_0 >= s_min` 的完整试次起点$\rceil$（建议 $s_{\min}=60.0$ s），窗口 $[t_0,t_0+180)$；失败则按确定性规则取下一个完整试次起点，直到通过门或达到预声明上限 | 保证窗口内确有任务试次与刺激/反馈事件；可稳定定义 as-of 特征；窗口选择只用行为/时钟侧车，不触信号 | 不同动物会话时间不同；边界附近需严格 as-of；试次密度低动物（如当前 KS043/PL033）可能仍不过 20 试次门 | **主方案** |
| C 连续任务段（360 s 或更长） | 同 B 锚点但窗口延长，如 $[t_0,t_0+360)$，保留 fit/embargo 并扩展 origins 至 $t_0+347$ | 更多试次与原点、提高单鼠内估计精度；降低 KS043/PL033 试次不足风险 | 每鼠投影字节约翻倍（当前 [0,180) ~14.2 MB/鼠，见 `m6_1_decomposition_v1_screen.json selected.projected_bytes`；360 s 约 28 MB/鼠，仍需 ≤67 MB 上限）；需 byte-range 行组计划适配 | 敏感性/预注册备选；不作为主分析默认 |

**拟冻结的主窗口与准入/排除规则（建议，须在 M7-0 协议中冻结）。**
- 主窗口形状沿用 M6：180 s；$t_0$ 由方案 B 确定；fit 工件 $[t_0,t_0+110)$ 覆盖 2200 个 50 ms 箱；eval 工件 $[t_0+110,t_0+180)$ 覆盖 1400 箱；评测 origins $t_0+120\ldots t_0+167$（48 个），horizon 1 s = 20 箱；坐标在原协议中按窗口内相对秒/绝对 bin 索引固定，并记录绝对 $t_0$。
- **准入（全部必须，先于信号解码，`event_rows_opened=0`）**：① AP/bpod 门继承 `m0_ibl_v1_protocol.json clock_gate`（7/7 已 pass，重核不改）；② AP anchors 覆盖 $[t_0,t_0+180)$，下界允许 25 ms 半箱松弛、上界严格（`m6_count_lds_v2.py`/`v3.py` 的 `ANCHOR_SLACK_S=0.025`）；③ 行为覆盖：`task_coverage_pass=true`、`wheel_coverage_pass=true` 且窗口内 `complete_trials >= 20`（继承 `min_complete_trials_per_phase=20`，`m6_1_decomposition_v1_protocol.json enrollment`），另建议加 `wheel_max_gap_s` 门（例如 ≤5 s；PI3 六鼠 180 s 段实测 0.76–2.80 s，作为提案阈值待协议冻结）；④ `_ibl_trials.table`/`bpod`/`sync`/`ap_meta` 及选定新通道侧车齐备，SHA/ETag 入账；⑤ 投影字节 ≤ `max_projected_bytes_per_target=67108864`（`m6_1_decomposition_v1_protocol.json transport`；若 wheel 数组大于 M0 旧上限 16,777,216，须在 M7-0 协议先声明新预算或分块投影规则，不得静默沿用 M6 wheel 免取）；⑥ 若使用任何新通道（licks/pupil/body/额外 trial 列），M7-0 先做发现期元数据清点并冻结列/时钟契约。
- **排除与替换纪律**：按 `m6_1_decomposition_v1_screen.json` 的 cohort 顺序（原 4 + 扩展 3）逐鼠尝试；候选 $t_0$ 仅由 trial/wheel/sync 侧车与 manifest/footer 时间统计确定，不读任何尖峰事件，不按结果选择；每鼠的全部候选尝试与失败原因记入 admission；无符合门者按预声明短缺 cohort 规则处理，不作信号后替换；如需补足 n，只能走协议预先冻结的 registry 秩序扩展（沿用 M6-1 `screen_extension`/`stopping_rule` 纪律，`experiments/magi_hg_round/m6_1_decomposition.py`）。
- **单元面板与拟合支持**：在新 fit 窗 $[t_0,t_0+110)$ 重新计算支持门：Isocortex/TH 各自 `units_per_region_min=10`、每单元拟合窗内 `fit_min_spikes_per_unit=10`，全部合格单元入面板、不做固定截断（`m6_1_decomposition_v1_protocol.json enrollment.window_note`）；不能在旧窗口面板上沿用旧单元列表。
- **兼容性声明**：此设计保持 M6-1 的托管封存架构、零信号先于冻结、零替换/零重选与工件 SHA 链（`m6_1_decomposition_v1_protocol.json isolation`；`docs/MAGI_HG_M6_TOUCHSTONE_REMOTE_INGEST.zh-CN.md` 确立的远程同模式字节范围传输、同运行时自洽验收与 Drive 仅落终态工件原则）。远程 ingest 可继续使用同 URL 同 range 同 SHA 钉；`M6_TOUCHSTONE` §4 的跨架构浮点纪律仍适用：同运行时自洽、跨机仅容差。

## 5. 泄漏防护协议

1. **因果可用性审计（设计时 + 代码级）**：每个输入通道必须在协议中登记可用时刻定义 $\tau_e$（预先调度=冻结调度资产可用时刻；行为/生理事件=事件/样本时间戳）与 as-of 规则。特征构造统一按分箱起点 $s$：仅使用 $\tau_e < s$ 的输入；在评分原点 $O$，整个 horizon 的所有预测箱只能使用 $\tau_e < O$ 的输入（除非协议冻结了未来预调度资产且其可用时刻早于 $O$）。现有 `m0_ibl._window_inputs` 的 `searchsorted(..., side="left") - 1`、`pi3_ibl_assay.clip_stream/targets` 的半开窗语义为强制模板；任何新通道（licks/pupil/body/额外 trial 列）须实现同型 as-of 函数并逐个单元测试。禁止用 `feedback_times/feedbackType/choice` 的回填、插值或未来事件窗口构造过去特征。
2. **占位/安慰剂输入检验**：在冻结种子下对所有输入通道做 future-shuffled / circular-shifted / block-permuted 置换（保持边际分布与自相关近似、破坏与目标的因果对齐），以相同拟合与评分流程分别跑 I1、I3（及 M7-2 的 I4）。预期 E_input、E_hist_given_U、E_AofU 的收益坍缩到预冻结数值噪声阈值内（建议以配对同种子 MC 差的 0 附近容差；阈值须在 M7 协议中事先冻结）；若 shuffled 输入产生可重复收益，判为泄漏/实现失败并停，不作科学裁决。另做「未来截断不变性」：将任一时刻 $O$ 之后的所有输入/神经数据置零或删除，重算原点 $\le O$ 的特征与预测，须逐位/在冻结容差内不变（继承 `m6_count_lds_v3_acceptance.py` A2 future-perturbation 检查与 `m6_1_decomposition_v1_protocol.json acceptance_tests` B5 的索引纪律）。
3. **留出与托管隔离**：沿用 M6 的 custodial isolation（`m6_1_decomposition_v1_protocol.json isolation`、`m6_count_lds_v2_protocol.json isolation`）：screen 元数据阶段 `event_rows_opened=0`；唯一接触原始字节的 custodian 一次性解码计划字节范围，按精确半开箱生成计数工件与输入特征工件（各附 SHA-256，登记于 fit 之前）；fit 阶段只读 fit 工件，绝不打开 eval 计数/输入字节；评分阶段在所有 fit 工件封存后才打开 eval 封存工件并重验 SHA。拟合窗 $[t_0,t_0+110)$、embargo $[t_0+110,t_0+120)$、origins $[t_0+120,t_0+167]$ 冻结前不得看 eval；所有超参（特征滞后、岭罚、PCA/降维、初始化选择）只在 fit 窗内部按时间扩展折选择，不得使用任何 eval 原点信息；单元面板、输入通道集合与端点族在信号访问前冻结；若发生执行修订，必须按 M6 纪律在任何受影响阶段前写入协议 `execution_revisions`。
4. **多重比较与报告纪律**：主端点仅 `E_hist_given_U = R(I3)-R(I1)`；次端点族 `E_input, E_hist, E_input_given_F, E_AofU` 与 NB 镜像/敏感性带预冻结层级，不因结果重排；动物级精确单侧 Wilcoxon 及其符号一致 share 门槛继承 M6-1 `decision.rule`（7 动物最小可达 $p=1/128=0.0078$；6/7 或 5/7 在秩和足够小时可达 $p\le0.05$，见 `docs/MAGI_HG_M6_1_ERRATUM.zh-CN.md` §1），阴性/失败/未决结果同等归档，不做「接近显著」修辞。

## 6. 分阶段计划与冻结门

| 阶段 | 范围 | 冻结门（先于下一阶段；失败按预声明终止/归档） |
|---|---|---|
| **M7-0 ingestion + encoding baseline** | 冻结 M7 协议与 SHA；7 鼠 in-task 窗口元数据筛查（方案 B，0 信号行）；清点并冻结 sidecar 清单（含 wheel 大小、trial schema、新通道列/时钟）；重核 bpod/AP/锚点/覆盖；实现并封存输入特征工件与 I0/I1 Poisson GLM 编码模型；跑通 causality/未来截断/占位输入验证；只报 E_input 基线 | ① 协议/SHA 钉固；② 7 鼠（或预声明短缺）窗口准入表完整，screen `event_rows_opened=0`，时钟/覆盖/字节上限全过；③ 所有 sidecar/新列 SHA-256 与字节数入账，wheel 等新数组预算显式声明；④ 特征因果截断测试逐位/容差通过；future-shuffled 输入检验无收益；⑤ I0/I1 拟合可复现、pmf 行和 ≤1e-9、计数守恒；⑥ fit/eval 工件双边封存且 fit 阶段未读 eval；任一失败停 |
| **M7-1 条件增量端点（I2/I3）** | 在同一 in-task fit 窗拟合 I2（无输入 Count LDS）与 I3（加性输入驱动 LDS）；先过 PLDS+B 仿真恢复；在同 origins/units/bins 配对评分 I0–I3；报告 E_hist_given_U 主端点、E_input_given_F、E_input、E_hist 与 telescoping 恒等式；可选 NB 镜像；按 M6 纪律冻结 | ① 仿真恢复门：合成 Poisson PLDS+B 数据恢复潜子空间/输入项达到预冻结阈值（参照 M6-0 `simulation_gate` 的 `min_recovered_dims=3`、`min_subspace_abs_corr=0.8` 规范并加入 B 项恢复判据）；② causality/future perturbation/placebo 输入检验通过；③ 拟合 A 谱半径 <1、pmf 归一化、守恒与 cap 命中统计通过；④ fit 阶段零 eval 接触、所有 fit 工件 SHA 先于评分；⑤ 只有主端点 E_hist_given_U 达到预注册显著性规则（精确单侧 Wilcoxon 与 share）或至少 E_input_given_F 方向支持时，才进入 M7-2；否则归档并在 M7-1 停止 |
| **M7-2 输入依赖转移（I4）** | 仅选 1–2 个预声明输入通道实现 $A(u)=A_0+\sum u_m A_m$ 的条件线性模型；扩充 Laplace-EM 与增广 M 步；先跑**功效+特异性**双仿真门，再在已有冻结 cohort/窗口上评分 E_AofU = R(I4)−R(I3)，报告与 I0–I3 的 telescoping；敏感性按预冻结（250ms/k2/通道留一） | ① 功效门：合成输入依赖真值能恢复 $A_m$ 并在配对 NLL 上检出收益；② 特异性门：合成纯加性（$A_m=0$）真值下 E_AofU 不超过预冻结噪声阈值——**失败即终止、无真实数据评分**（M6-2/M6-3 先例，`docs/MAGI_HG_M6_2_NONLINEAR_RESULTS.zh-CN.md`、`docs/MAGI_HG_M6_3_PEM_RESULTS.zh-CN.md`）；③ 稳定性约束在全部观测输入支撑成立、pmf/守恒/因果审计全过；④ 主/次端点与多重性层级按协议冻结后一次性评分 |

## 7. 风险表

| 风险 | 机制/现有证据 | 处置与门 |
|---|---|---|
| 时钟对齐 | trial/Bpod 7/7 通过但仅覆盖已测会话轴，bpod p95 1.8e-5–1.5e-4 s，rate 偏差 ≤1.6e-5；AP p99 1.4e-14–2.8e-14；KS043 首锚点 +2.5 µs 仅靠 25 ms 半箱松弛（`m6_count_lds_v2_admission.json`、`m6_1_decomposition_v1_screen.json`、`m6_count_lds_v2_custodian.json`）；wheel 在 PI3 段有 0.76–2.80 s 间隙且 M6 7 鼠未取 wheel；licks/pupil/body 完全未建立时钟 | 继承 M0 `clock_gate` + 25 ms 下界松弛/严格上界；新通道先做独立时钟审计与 sidecar 收据；窗口 anchor 由 sidecar 元数据冻结；任何时钟门失败排除不进入信号；wheel 间隙/大小上限在 M7-0 显式预注册 |
| 行为事件因果方向 | wheel/lick/反馈/choice/结果只在发生后存在；当前 trial 表已有 `stimOn_times/feedback_times/choice`，未来视界内行为不可知；若把 post-origin 事件或逐试次结果当输入即泄漏（`m0_ibl.py:23`；`pi3_ibl_assay.py` 明确不用 choice/对比度/结果） | 可用时刻 $\tau$ 台账；严格 $\tau<O$；horizon 内非预调度输入固定为 0/拟合均值；未来截断与 future-shuffled 占位检验；新通道 as-of 单元测试；禁止用结果回填/插值 |
| input–neural 共线性 | 轮运动/舔水等行为与神经群体活动共享任务状态与慢漂移；I1/I3 的收益可能来自行为与慢状态相关的混淆；M6-1 已显示在线历史贡献与分辨率有关（`MAGI_HG_M6_1`、`ERRATUM`），且旧窗口含 15–43 试次却未用输入 | 声明为「控制已观测输入后的增量」而非干预因果；同时报告 E_hist_given_U、E_input_given_F、E_input、E_hist 与 telescoping；输入仅来自冻结 sidecar，不由神经反推；加入 future-shuffled/lead-lag/通道留一敏感性；报告共线性诊断与特征定义 |
| 多重比较 | 5 臂 × 多端点 × P/NB × 敏感性（250 ms、k2 等）易从小差异挑选显著；n=7 精确检验可达性受符号秩分布限制（`MAGI_HG_M6_1_ERRATUM` §1） | 先冻结主端点 E_hist_given_U；次端点与敏感性分层报告且不晋升；成对观测（同 origins/units/bins）与同种子 MC 配对；继承精确单侧 Wilcoxon+share 规则与 n<5 不可决声明；阴性/未决同等归档，不做事后改窗/改通道 |
| 窗口/覆盖 attrition | 当前 7 鼠 [0,180) 的 task/wheel coverage 均 false，KS043 15 试次、PL033 18 试次低于 20；in-task 重锚后仍可能因轮间隙或试次密度失败 | 采用 §4 确定性 trial-aligned 候选与预声明失败重试规则；记录每个候选失败原因；不做信号后替换；预声明 reserve 扩展秩序与 shortfall 报告；360 s 连续段仅作为冻结敏感性/备选，不临时挑最佳 |
| wheel/新通道 ingest 预算与缺失 | M6 的 `_fetch_sidecars_m6` 跳过 wheel；CSHL053 两个 wheel 数组各 18,480,840 字节超过 M0 `max_wheel_array_bytes=16,777,216`（`m6_count_lds_v2_admission.json`）；M7 7 鼠 wheel 大小未清点；licks/pupil/body 无资产 | M7-0 元数据清点全部 7 鼠 sidecar 清单与大小，冻结新预算或分块投影；缺失/超限通道不静默补零，明确从输入集合移除并记录（或整鼠排除按协议）；继续遵守远程同模式字节范围/SHA/ETag 传输纪律（`docs/MAGI_HG_M6_TOUCHSTONE_REMOTE_INGEST.zh-CN.md`） |
| 近似滤波伪造输入依赖收益 | M6-3 已证明近似 Laplace 滤波的单步残差可被灵活非线性吸收形成幻影收益（`docs/MAGI_HG_M6_3_PEM_RESULTS.zh-CN.md`）；I4 的 $A(u)$ 若不加特异性门可能重演 | I4 强制「功效+特异性」双仿真门，纯加性真值下 E_AofU 不得超阈值；不通过即终止且不读真实数据；I3 也先过仿真恢复；所有端点按冻结种子配对并报告 MC 误差 |
| 编码模型 I1 过拟合/特征爆炸 | 输入特征可含多通道、多滞后、试次事件距；PI3 v1 已遇到 16 个行为列在 112 个候选配对拟合起点上过拟合（`docs/MAGI_HG_PI3_IBL_BEHAVIOR.zh-CN.md` §1） | I1 只用 fit 窗内时间扩展折选特征/正则，eval 冻结；主分析优先紧凑预声明特征集（轮过去窗 + 刺激/反馈事件距的最小集合），新增通道分阶段启用；报告特征数、有效自由度和嵌套无输入对照 |
