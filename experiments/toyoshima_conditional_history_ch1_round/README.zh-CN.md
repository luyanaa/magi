# CH-1 conditional-history round

本目录实现冻结的 CH-1 单卡：在新起点 `u` 预测 `x_(u+29)` 的 native 3D 条件密度；baseline 输入为完整当前 `Y_u`、`x_(u-29)` 和完整已知 `D_29(u)`，history 头只额外加入 `x_(u-58)`。主量为 `Δ_CH = NLL_history − NLL_baseline`，负值表示 history 头分数较低。此任务不是旧 6D 两步 joint/composed 比较。

## 拟合与支持

- 每个记录/outer fold 的 inner 与 final stage 分别只在该 stage 的 fit-frame 前缀 `[edge[0], edge[fit_stop_cycle])` 拟合 PCA3；同一 stage 的两个头共用 chart、origin、target 与周期平衡 fit 权重。
- 每段 origin 直接枚举 `max(edge[start], 58) ≤ u < edge[stop] − 29`。完整当前 Y 通道次序保持原样；history 不重复添加当前 Y 的 PCA 表示。
- 两个头分别运行冻结 B1 条件 GMM 的完整 `K∈{1,2} × η∈{0.05,0.1,0.25,0.5,1}` inner 选择、native 3D `T` 的 81 点校准、validation 选择、selected 配置 final refit/独立校准及一次 test NLL。K2 seeds、cap 与数值失败策略不变。只报告逐 origin /逐周期精确 NLL 与 paired Δ_CH；不采样 forecast，不计算 ES/ED。

## CLI 与权限

在仓库根目录使用现有 `.venv/bin/python`：

```sh
.venv/bin/python -u experiments/toyoshima_conditional_history_ch1_round/runner.py preflight
.venv/bin/python -u experiments/toyoshima_conditional_history_ch1_round/runner.py verify --preflight <本轮preflight.json>
.venv/bin/python -u experiments/toyoshima_conditional_history_ch1_round/runner.py fixtures --preflight <本轮preflight.json> --verification <本轮verification_receipt.json>
```

`preflight` 只读取数据 manifest、通道 labels、trial metadata、NPY headers 与文件身份，并读取已存 stimulus 数值；不解码 processed calcium Y。`verify` 做冻结支持枚举、四个匹配模板的确定性真值/仿射密度检查，不生成轨迹。`fixtures` 只运行协议指定的两个完整 6000-frame NONPRODUCTION 数据集，每个均执行两头完整 normative grid；不把 fixture 当作 CH-1 finite-fit 校准，也不按分数方向决定通过。

真实 4 个 record-fold task 只能由 `run --execute` 启动，并必须提供本目录新建的 CH-1 独立授权及其 SHA、当前 preflight 和 Phase-1 verification receipt 的路径/SHA；授权还绑定通过的 fixture receipt、readiness、deterministic proof、数据身份与完整 CH-1 profile。CLI 在读取真实 processed calcium payload 前检查完整证据链、精确双 fixture 与两头有限逐 origin 分数；旧 CAL 授权不迁移。授权后的本轮 `ch1_real_four_tasks_001` 已按冻结顺序完成四项任务，详见 `RESULTS.zh-CN.md`；任务失败按原规则保留，不回退到 runner-up。

## 产物

每次 preflight、deterministic verification、fixture run 与 real run 都使用独立目录。progress/status JSON 记录阶段和任务计数；任务目录保存模型/候选诊断、stage chart 与压缩逐 origin 分数。fixture score NPZ 的键为 `origins`、`origin_cycle_ids`、`nll_baseline`、`nll_history`、`delta_ch`、`nll_oracle_baseline`、`nll_oracle_history`、`excess_baseline`、`excess_history`；不包含 target、synthetic Y 或 raw forecast draws。Phase-1 与 fixture receipt 绑定协议、源代码、source identity 和前序 receipt。`training_readiness.json` 仅表示两个 bounded fixture 的工程 readiness，不代替真实任务授权或结果解释。

### 当前验证与实际 CH-1 执行

- 最终实现源 SHA：`719edc61e99b13710d2d8bb10923a08dd94dfea8e6a43de1a4d0d03ba62202ca`；窄测试 6 passed。
- metadata preflight：`preflight/preflight_20261114T234552258999Z_719edc61e9/preflight.json`；deterministic proof receipt：`verification/verify_20261114T234556944134Z_719edc61e9/verification_receipt.json`，均 passed。
- 两项完整 NONPRODUCTION fixture 2/2、0 failures：`verification_fixtures/fixtures_20261114T234630306974Z_719edc61e9/fixture_receipt.json`；readiness 位于本目录 `training_readiness.json`。已用相同 evidence 正向执行 fixture gate smoke；receipt 为 `verification_fixtures/fixtures_20261114T234630306974Z_719edc61e9/fixture_gate_smoke.json`。同两条冻结 trajectory 的工程复验不是新增统计 replicate，也不是 FPR 校准。
- 新 CH-1 active authorization：`execution_authorization.json`（SHA `4793adad7967fbb623849fdbbb946c18347eadb037b334cd54b577568ab30d1f`）；原 b379 draft 已 byte-identical 归档于 `authorizations/execution_authorization_draft_b379.json`。未迁移旧 CAL 授权。
- Real run `runs/ch1_real_four_tasks_001/` 已按 record 4 fold 1 → record 4 fold 2 → record 6 fold 1 → record 6 fold 2 顺序完成：4/4 成功、0 失败、0 synthetic task。命名服务 `ch1_real_four_tasks_719edc61`（PID 63332）exit 0；最终计数见 `runs/ch1_real_four_tasks_001/progress.json`，逐折结果见 `RESULTS.zh-CN.md` 与该 run 的 `results.json`。
