# B1 合成校准：Review 1 Oracle 实施审查

## 决定

**当前决定：APPROVED，Review 1 实施/数学/来源/anti-leak gate 已关闭，可交 Parent 接续 phase 2。** 本文保留初审 HOLD 及其 G1-F1/F2/F3 原始批次；三项均由以下绑定证据关闭。此决定不是 production 启动记录；production 尚未开始，Parent 仍负责按既有授权启动完整顺序计划，Review 2 只检查 startup/provenance/live evidence，不等待 2400 个任务完成。

## 初审身份与证据边界（历史记录）

- 冻结设计协议 SHA-256：`8f776874712f5b3ee112a1562bca879c11e2300a6251fd635bc369fe091275dd`。
- execution authorization / preflight SHA-256：`667a4c0202a931652ace8d41348f5b5b48d69fae0042b4d22d49fcfbb36692af` / `1cba4bb9f1d97f18f90bbb137394bfcd2acd9854e5ad2b5b313ad5648a74d94b`。
- 初审候选代码身份（已被后续版本取代）：`calibration_core.py` `398003667c00da3bb0f4e41b5e65494d63edbee1a7caef9b36e725bfe7fa4b94`；`runner.py` `7e8d23c7af5bdd39877653ebef15c21c05461ae32883854ae04f069cf4374b8b`。
- 初审作者 receipt（历史）：`verification/verify_20261113T143723Z_6689091d58/verification.json`，SHA-256 `8eae9984835030035c8f55ad75431547c1e9e54762930d9a1b4a5d61209ab5f9`；它绑定当时有限-fit `0`、full-grid-fit `0` 的 preproduction 版本。

## 初审数学与来源审阅结论（保留历史问题记录）

初审时静态核对了冻结协议、旧 B1 stage builder / PCA / scoring 原语与新 `calibration_core.py`、`runner.py`。抽取仿射条件均值的分块、Schur 创新协方差、稳定 companion/Lyapunov、CAL-1 有序 `(x2,x1)` 联合协方差与链式密度、CAL-2 隐藏旧 lag 的边缘化及状态平均 KL、stage 仿射 chart/Jacobian、population frame-mixture 总协方差、cycle-weighted K1 联合矩（含输入—输出交叉块）、expected NLL 中的真创新协方差与逐 origin 均值误差，以及 composed 6D 高斯 KL 与 chain identity，均与设计公式相符。代码按 `D(t+29)` 取 later 输入；未来 `x1` 仅作联合密度观察值，组合自由采样器则使用采得的 `x1`。**初审识别到 CAL-2 finite excess 实质错误（已按 G1-F1 修复并关闭）**：协议的 `NLL_law−NLL_true` 两个 law 必须共用真正的 direct `p_2h` truth；初审 `runner._score_oracle_arrays` 保留了正确的 projected-composition oracle density 与 oracle Δ，却把 `oracle_excess_composed` 置零，初审 `_run_finite_replicate` 又以 projected composition 自身的 oracle NLL 作 `excess_composed` 基准。`lambda=.5` 时这会将真实的结构失配部分扣掉；现版本的 composed 与 direct 有限 excess 均减 direct `p_2h` true NLL。oracle per-origin score difference 可正可负；其状态平均条件 KL `0.43152310867767135` nats 不是每个 origin 的常数，也不能替代逐目标差值。未见拟合器额外历史/残差输入或真实 Y 解码路径；读到的唯一外部数值 payload 是经 hash/header 守卫的声明 stimulus。初审作者 receipt 记录 CAL-1 log-density oracle 差低于 `2e-15` nats、CAL-2 状态平均 gap 为 `0.43152310867767135` nats，population 6D/chain identity 最大误差为 `3.11e-15` nats；这些是作者生成的初审绑定证据，并非本 reviewer 重新执行所得；最终修复/验证绑定请见下方 closure。

初审结论不覆盖未执行的 finite-data fit/refit、预测采样、score aggregation、失败任务落盘或长运行服务行为；其中 finite consumer path 的缺口已按 G1-F2 以有界 NONPRODUCTION fixtures 关闭。正式 full-grid/R=100 production 与长运行服务仍未执行，不属于本 gate 的结论；本文也不作科学结果/生物学推断。

## 初审阻断项（G1-F1/F2/F3，均已关闭；保留原始要求）

1. **修正 CAL-2 finite excess 的共同真值。** 在 `runner._run_finite_replicate`，`excess_composed` 与 `excess_direct` 都必须分别计算为拟合 law NLL 减同一 `oracle["direct_oracle_nll_stage"]`（真正的 CAL-2 direct `p_2h` truth）。在 `runner._score_oracle_arrays`，保留 `composed_oracle_nll_stage` 作为 projected `p_h` composition oracle、保留其与 direct oracle 的正确 `oracle_delta_nll_stage`；但 `oracle_excess_composed` 应为 `composed_oracle_nll_stage - direct_oracle_nll_stage`，不得再硬编码 0。若保留“相对自身 projected oracle”的诊断，必须另起名称且不得冒充协议的 `NLL_law−NLL_true`。加一个确定性反例数学测试：`lambda=.5` 下令 fitted composition 等于已知 projected composition oracle，证明其对真正 direct `p_2h` truth 的 excess 等于 oracle `ΔNLL` 而非 0；验证逐目标/有限分数差允许负值，且不把 `0.43152310867767135` 状态平均值误用为逐 origin 常数。`lambda=0` 的两 oracle 相等作为对照。

2. **为真实 finite consumer path 增加并执行一个明确标为 `NONPRODUCTION INTEGRATION FIXTURE` 的小型集成 smoke。** 当前 receipt 的 `finite_dataset_fits_run=0`，所以它没有触达 `runner._stage_pair` / `_run_finite_replicate`。population moments 和解析 oracle 无法证明该 path 的 stage chart、选定模型 refit、finite exact scores、forecast draw 和 status/aggregation 接线。通过现有 `_run_finite_replicate(..., profile)` 接口直接传入 test-only `RunProfile`，不要新增生产 CLI/profile 框架；使用冻结实际 DGM 生成器及完整 6000 帧、冻结 cycle/split/common-origin support 和真实 stage PCA，只将拟合候选收窄为 K=1、eta=.05，不修改/覆盖 legacy globals、不调用 production `run --execute`、不改变 800+1600 / R=100 正式计划，也不得把 smoke 当作卡片估计。至少覆盖 CAL-1、CAL-2 各一条真实有限轨迹，以走到两张卡各自的 oracle/scoring 分支；按冻结 8×16（128 draw）语义验证模型 forecast/ES/ED 流，检查 per-origin/周期汇总及失败/不完整状态保留。smoke 产物必须明确记录实际窄 profile；当前 `audit.fit_grid` 写死 full-grid 值，须改为记录传入 profile 的真实值，避免 fixture 证据自相矛盾。真实 CLI `verify` 的确定性 smoke 可继续独立作为 oracle/source gate，不可替代此 finite-path 证据。保留最小 receipt/log，明确 fixture 身份、所用窄 profile、执行了哪些分支以及未运行 full grid/R100；不持久化完整 synthetic Y 或 draws。

3. **删除永久测试中前三个 literal/wiring/copy 测试**：`test_pinned_templates_extract_the_loaded_affine_h_kernel_and_pass_oracles`、`test_support_geometry_matches_all_frozen_record_fold_counts`、`test_namespace_derivation_is_frozen_and_arm_specific`。这些测试把固定源文件、支持计数和 namespace/SHA 字符串再复制一次，并非合适的长期数学判别。保留可泛化的数学不变量/状态测试；若需永久覆盖数学边界，使用独立小型合成参数构造而非读取/重钉四个生产模板。运行期的 source pins、支持、namespace 记录和解析 oracle gate 仍应保留，不要用测试移除这些执行守卫。同步修正作者所有权范围内 README/CHANGELOG/RESULTS 中对测试覆盖的描述。

此处记录的是初审时的交接要求；其后作者完成同一修复批次，本 gate 已按下方绑定证据关闭。production 尚未启动，仍由 Parent 操作 phase 2。

## Review 1 closure：绑定版本与接受证据

- **批准版本身份：** `calibration_core.py` SHA-256 `398003667c00da3bb0f4e41b5e65494d63edbee1a7caef9b36e725bfe7fa4b94`；`runner.py` SHA-256 `fbfc33720c16d3dbec60bfdb444baec93ae114af7acef3922c2992dfc732c8ae`。
- **G1-F1 closed：** `runner.py::_score_oracle_arrays` 保留 projected-composition oracle density 供 Δ 使用，且其 `oracle_excess_composed` 改为 `comp_nll - direct_nll`；`_run_finite_replicate` 的两 law excess 均减真正 direct `p_2h` oracle NLL。新增的 CAL-2 deterministic counterexample 覆盖 λ=.5 负的逐点 oracle 差值、该差值不等于状态平均常数，以及 λ=0 闭合对照。具体为作者实现，本 reviewer 检查了对应源代码和测试断言。
- **G1-F2 closed：** 绑定 verify receipt 记载两条真实 NONPRODUCTION finite fixtures（CAL-1 `K_I`、CAL-2 `lambda=.5 K_AR095`），各为完整 6,000 帧、record 6 / fold 1、全部 627 frozen test origins，真实 stage/PCA/fitting/refit/scoring 路径、K1/eta=.05、normative T81 及每 law/origin 128 个 8×16 draws；两项均 `completed`、失败数 0。profile audit 记录实际候选；fixtures 使用隔离 replicate 10000，不纳入 production 分母。production 计划仍是 800+1600、R=100，production finite fits `0`，full-grid fits `0`，未启动；synthetic Y/raw draws 未持久化。
- **G1-F3 closed：** 原前三项 pinned-template/support/namespace 字面复制测试已删除。当前 5 项均是数学、拒绝未验证 stimulus 状态、CAL-2 score-contract 或 aggregation 状态/独立 MCSE 行为测试；README、CHANGELOG、RESULTS 已更新其覆盖及 fixture 边界说明。
- **绑定的最终 phase-1 evidence：** CLI verify receipt `verification/verify_20261113T151552Z_f4ffc4d468/verification.json`，SHA-256 `86d2a6e3a2dd8ac59889a1be771889ab279f78ddcb8e1043eb74f9e4bc251e0a`；fixture receipt `verification_fixtures/verify_20261113T151552Z_f4ffc4d468/receipt.json`，SHA-256 `08fe70af8d2d2df3c1932d6515a3cecdeb59f59be8e0727b805796676afd14fc`。两份 receipt 均绑定上述批准源码 SHA。作者 RESULTS 记录 verify CLI exit 0、窄 compile/pytest 为 `5 passed`；reviewer 未重跑。
- 本次关闭仅表示 phase-1 implementation/oracle gate 通过。Parent 可在现有用户授权及操作流程下进入 phase 2；下一且仅有的正式 gate 是生产 startup/provenance/live progress/artifact review。
