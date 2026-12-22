# MAGI-HG ETGI v2 Moment-Constrained Emission Geometry (`etgi_v2_mceg1`) 实验计划

> 状态：`scored=false`，`promotion=none`，`nonlogconcave_nb_deployment_authorized=false`，`hnu1_deferred=true`  
> 对应设计：[MAGI_HG_ETGI_V2_MCEG1_DESIGN.zh-CN.md](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/docs/MAGI_HG_ETGI_V2_MCEG1_DESIGN.zh-CN.md)

## 1. 新增文件清单（零修改历史文件）

文档（3）：
1. `docs/MAGI_HG_ETGI_V2_MCEG1_DESIGN.zh-CN.md`
2. `docs/MAGI_HG_ETGI_V2_MCEG1_EXPERIMENT_PLAN.zh-CN.md`
3. `docs/MAGI_HG_ETGI_V2_MCEG1_RESULTS.zh-CN.md`（执行后撰写）

代码与冻结脚本（7）：
1. `experiments/magi_hg_round/etgi_v2_mceg1_common.py`
2. `experiments/magi_hg_round/etgi_v2_mceg1_engine.py`
3. `experiments/magi_hg_round/etgi_v2_mceg1_eval.py`
4. `experiments/magi_hg_round/etgi_v2_mceg1_runner.py`
5. `experiments/magi_hg_round/etgi_v2_mceg1_validation.py`
6. `experiments/magi_hg_round/etgi_v2_mceg1_score.py`
7. `scripts/magi_hg_etgi_v2_mceg1_freeze_protocol.py`

归档产物（4）：
1. `results/magi_hg/etgi_v2_mceg1_protocol.json`
2. `results/magi_hg/etgi_v2_mceg1_results.json`
3. `results/magi_hg/etgi_v2_mceg1_validation.json`
4. `results/magi_hg/etgi_v2_mceg1_score.json`

## 2. 执行步骤

1. **前置 Oracle 与 `--smoke`（`CSH_ZAD_029`）**：
   - 运行 `MCEG_ORACLE_ENGINE`（`GL(4)` 规范不变性、M1–M5 梯度 FD 与 PyTorch AD、`r=0.05` 不可行-$r$ 梯度方向）。
   - 运行 `MCEG_ORACLE_SMC`（精确 1D Grid `H=8` 对照、主滤波零污染 `== 0.0`、`CSH_ZAD_029 Ext_A_Reg d=8 gap240` 前后对比 proof）。
   - 在 `CSH_ZAD_029` 全部 3 个维度配置（`M8 d=2`, `M8 d=8`, `M16 d=2`）× `M0–M5`（`18` 个模型，单起点快测 + `P=512/1024`, `3` CRN 种子, `N_roll=20`）检查 AL 可行性、`n_r_infeasible_final == 0`、`nll1` 安全性、`stat_cov`/`K_jj` 抑制与运行时估计。
2. **协议冻结**：执行 `scripts/magi_hg_etgi_v2_mceg1_freeze_protocol.py`，写入规范体 SHA 与代码/文档/12 层历史链锁定。
3. **全量运行**（4 spawn workers，`OMP/MKL/OPENBLAS_NUM_THREADS=1`，`-W error::RuntimeWarning`）：完成 3 个分离切片共计 **`300` 拟合 / `150` 评估**（`5 × P=2048` + `1 × P=4096`，`N_ROLLOUTS=200`）。
4. **独立审计**：运行 `etgi_v2_mceg1_validation.py`（核查 `G1–G7`、`6` 个保存 `al_lam`/`al_rho` 的拟合终点 PyTorch AD、全部约束解可行性与全部 `150/150` 模型 1-step + `h8_seq` 稳定性）。
5. **评分汇总**：运行 `etgi_v2_mceg1_score.py`（分别输出 `ext6_M8_d2`, `ext6_M8_d8`, `ext6_M16_d2`, `dev7_M8_d2`、`CSH_ZAD_029` 聚焦、CRN 配对差值与 `S1–S4` 总结）。
6. **结果报告与停止边界**：仅引用已归档 JSON 精确数值撰写 `docs/MAGI_HG_ETGI_V2_MCEG1_RESULTS.zh-CN.md`，核对 `git diff --stat` 为空、`git status -s` 仅含 14 个新增 `etgi_v2_mceg1*` 文件；审阅前**不** commit/push，亦**不**启动 `Z-External-E1`。

## 3. Re-plan 触发条件

- 任一 `MCEG_ORACLE` 未达冻结容差；
- `--smoke` 中约束臂无法收敛至可行域、`n_r_infeasible_final > 0`、`M3/M5` 未能抑制 `CSH_ZAD_029` 极端方差或严重损伤 `nll1`；
- 全量运行、校验或评分中任一硬门控 `G1–G7` 未通过。
