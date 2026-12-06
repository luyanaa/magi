# Past-trajectory feature：existing-signal exploratory experiment

## 研究问题与观察边界

在已暴露的 primary20 队列中，对 held-out animal×AN，严格比较历史校准均值、最近周期水平与其余校准历史是否对 late 两周期的 stored-Y 均值提供不同的 retrospective prediction。上一轮 corrected full20 输出位于 `experiments/toyoshima_observable_state/results.json`，其异质 single-window affine transfer 作为本轮观察背景；本轮是 exploratory follow-up，不是盲法或独立复现。

不读取 raw YFP/CFP/movie，不下载数据，不新采集，不模拟神经 Y，不 shuffle/bootstrap，不做 p 值、population CI、整体模型排名或科学验收。该设计只研究当前预处理 stored Y 的同队列预测关联；不识别因果、online forecast、intrinsic F、physical gain/noise mechanism 或新刺激 transfer。

## 候选解释与可反驳预测

- **候选 H-history（预测性，不是机制）**：整段两周期校准的 `m` 与最近周期偏离 `z` 联合编码对未来 late-target mean 有条件预测信息。它的可观察含义分别由 `level_minus_history` 与 `recent_only_minus_history` 描述；正差值表示 history 平方误差较低。若这些差值为零/负或随 animal×AN 方向混杂，候选的简单、可迁移 history 增益会被削弱；这不是总体接受/拒绝规则。
- **R-level / recent-level sufficiency**：可预测内容只是两周期平均水平或最近一周期水平。若 history 与 level/recent-only 差异不稳定或不利于 history，此解释仍成立；`recent_only_affine` 用于避免把“更近期水平”误称为历史信息。
- **R-stable donor/animal context**：跨动物映射没有稳定目标个体信息。`donor_target_mean` 忽略目标校准值；若它相对 history 的 loss 差异多为零/负，则 target-history 信息不明显，但不能据此识别稳定性机制。
- **R-local persistence / colored residuals**：短程连续性或缓慢残差即可解释表现；`persistence` 是次要描述性锚，不是随机化/负对照，也不识别动力学。
- **R-processing / support artifact**：whole-series detrend、per-trace full-series mean/std、未知 median/fill/filter temporal support/edge handling、字面标签与缺失支持可能产生或改变表观关联。当前设计不能区分这些解释；完整系列预处理已知引入对较早窗口的未来依赖。逐窗、逐 repeat 支持与固定分母只让可计算边界可见，不消除该偏差。

候选特征 `z=r−m` 是最近周期相对两周期均值的偏离，不是速度、状态导数或物理量。history/level/recent-only 是嵌套/替代的预测模型，不是因果干预；对比项独立报告，不要求全部胜出。切换特征符号是训练与测试同步的重参数化，不是控制，不做此分析。

## 固定设计

- Cohort：同一 20 records `1,2,4,5,6,7,9,10,11,12,13,14,15,17,18,19,20,22,23,24`；17 animals、19 animal×AN units；固定 AN0=11、AN1=8。通道仅 literal `ASEL, ASER, BAGL, BAGR`；lag_cycles 仅 `1,5`。
- 仅复制 `toyoshima_state_recency_design/window_plan.json` late 的 C/T 外侧半开帧界；不得读旧 E5 的 Y、标签覆盖、拟合或 loss。`j=N−2`，C 周期区间 `[j−lag_cycles−2, j−lag_cycles)`，T 为 `[j,j+2)`；周期边界按 window plan 的 floor 公式。将 C 在 `floor(first_frame+(calibration_cycles[0]+1)*2*half_period_frames)` 分成 FIRST/LAST 完整周期，不按端点平均或 rounded fps。`m=finite_mean(整个 C)`，`r=finite_mean(LAST cycle)`，`z=r−m`，`y=finite_mean(T)`。C、T 各两完整周期；C-end 到 T-start 的间隔为 1/5 名义周期（约 60/300 s）。每一校准周期和 T 均需 ≥100 finite frames。
- 每个 record×channel×lag 仅一条 feature row。对每个 target animal 的所有 AN 跨层记录一起 held out；仅同 AN/channel/lag 的其他动物作 source。Source animal completeness 按 target-animal×AN×channel×lag 判断：该 AN 内该动物的每条预期 primary20 repeat 都须有 literal label，且 FIRST C、LAST C、T 各 ≥100 finite frames，否则排除整个 source animal 并逐 record 给出原因。每模型共用同一 eligible donors / records / normalized record weights。
- 五模型：`history_affine: a*m+c*z+b`；`level_affine: a0*m+b0 (c=0)`；`recent_only_affine: ar*r+br (a=c)`；`donor_target_mean (a=c=0)`；`persistence=m`。四个 signed contrasts：`level_minus_history`、`recent_only_minus_history`、`donor_target_mean_minus_history`、`persistence_minus_history`（最后一项次要）。每个模型 loss 为每个目标通道的 WINDOW-MEAN 预测平方误差；先对 record 的共同可评分通道等权平均，再对 animal×AN 的所有预期 repeat record losses 等权平均。任何预期 repeat 不可评分时，该 animal×AN×lag 的所有汇总 loss/contrast 为 null，保持固定分母并显式列出原因。无静默丢弃。
- 权重：拟合 D 个 eligible source animals、动物 h 有 `k_h` repeats 时每条 source record 权重 `1/(D*k_h)`，归一化和为 1。Weighted OLS 用带截距 SVD `np.linalg.lstsq(sqrt(w)X, sqrt(w)y, rcond=eps64*max(nrecords,ncols))`；须 rank=ncols，报告同一权重、rank/rcond/singular values 与 weighted-design trace。不 ridge、clip、tune、fallback。目标 channel 采用所有五模型共同支持；支持失败、rank/finite failure 和缺失支持明确报告。

## 输出与执行闸门

完整机器输出契约定义于 `protocol.json` / `result_schema.json`：feature payload 仅在 `feature_rows` 出现一次；source fits 引用 feature row IDs；score rows 仅保存预测、loss 和 contrast；animal×AN rows 保留固定重复分母；每个 AN×lag 的所有 signed animal contrasts 与 median/range/sign counts 都列明，并列 undefined 数。smoke 目标固定为 records `9,1,23,24`，但来源池仍为全部 primary20；full 目标为全部 20。

当前仅设计准备，不能读取新信号值或执行任何新 mean/fit/score。只有 parent 审阅冻结设计、给出 GO 后才可执行 smoke，再经 parent GO 执行 full。预评分 source-hash receipt 须 programmatically 绑定 source manifest 中全部 20 条记录；hash 不人工抄录。记录 `float32 Y[channel,6000]` 用 read-only mmap、`allow_pickle=False`，labels 用同 ID literal row identities；逐记录流式处理，限制 workset <1 GB，禁止持久化 host fingerprint。使用 repository `.venv/bin/python`，在进程启动时设置 `PYTHONDONTWRITEBYTECODE=1` 与 BLAS/OpenMP/VECLIB 单线程，并在导入 NumPy 前设 `sys.dont_write_bytecode=True`。生成器必须拒绝覆盖既有输出。

既有 stored Y 已经做 whole-series detrend 和 per-trace full-series mean/std normalization，因此这些回溯窗口的信号值具有 future-sample dependence；本实验提取算法支持 past-only，但其 Y 不是 causal/online。median/fill/filter support/edge 仍未知。不得外推为 intrinsic F、physical gain/noise mechanism 或新-stimulus transfer.
