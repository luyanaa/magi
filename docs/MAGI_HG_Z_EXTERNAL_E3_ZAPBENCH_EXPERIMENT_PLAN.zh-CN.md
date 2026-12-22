# MAGI-HG `Z-External-E3` 实验计划（Phase 2A：`z_external_e3_zapbench_v1`）

> 对应设计：[MAGI_HG_Z_EXTERNAL_E3_ZAPBENCH_DESIGN.zh-CN.md](file:///Users/yanlu/Google%20Drive/マイドライブ/brain_moe_pinn/docs/MAGI_HG_Z_EXTERNAL_E3_ZAPBENCH_DESIGN.zh-CN.md)  
> **边界**：100% 离线；零修改历史冻结文件；零访问 `03 taxis`；**审阅结果报告前不 commit/push**。

## 1. 新增文件清单（共 14 个文件）

文档（3）：
1. `docs/MAGI_HG_Z_EXTERNAL_E3_ZAPBENCH_DESIGN.zh-CN.md`
2. `docs/MAGI_HG_Z_EXTERNAL_E3_ZAPBENCH_EXPERIMENT_PLAN.zh-CN.md`
3. `docs/MAGI_HG_Z_EXTERNAL_E3_ZAPBENCH_RESULTS.zh-CN.md`（执行后撰写）

代码与脚本（7）：
1. `experiments/magi_hg_round/z_external_e3_zapbench_common.py`
2. `experiments/magi_hg_round/z_external_e3_zapbench_noise.py`
3. `experiments/magi_hg_round/z_external_e3_zapbench_ridge_route.py`
4. `experiments/magi_hg_round/z_external_e3_zapbench_runner.py`
5. `experiments/magi_hg_round/z_external_e3_zapbench_validation.py`
6. `experiments/magi_hg_round/z_external_e3_zapbench_score.py`
7. `scripts/magi_hg_z_external_e3_freeze_protocol.py`

归档 JSON（4）：
1. `results/magi_hg/z_external_e3_zapbench_v1_protocol.json`
2. `results/magi_hg/z_external_e3_zapbench_v1_results.json`
3. `results/magi_hg/z_external_e3_zapbench_v1_validation.json`
4. `results/magi_hg/z_external_e3_zapbench_v1_score.json`

## 2. 执行步骤

1. 实现 7 个 Python 文件（单线程 PyTorch/BLAS，`-W error::RuntimeWarning`，中间检查点仅写入会话 `scratch/ze3_parts/`）。
2. 运行 `--selftest`（SHA 锁定、6 套几何 + 探针标签复用核验、4 项数学 oracle、`G4` 因果扰动逐位测试）。
3. 运行 `--smoke`（`primary` `00` 与 `08` 并行 + `G5` 顺序复核 + `E1` 精确复现核对 + `00` 在全部 4 套新空间划分上的试跑与耗时预估）。
4. 运行 `scripts/magi_hg_z_external_e3_freeze_protocol.py` 冻结协议（冻结后严禁再修改文档与代码）。
5. 依次运行 `--part main_38_19`、`--part spatial_scale`（各 `4` spawn workers，`NotificationTimeoutSeconds=3600`）与 `--assemble`。
6. 运行 `z_external_e3_zapbench_validation.py`（`G1–G7` 全通过）与 `z_external_e3_zapbench_score.py`（`HE3_M1–HE3_M6`）。
7. 撰写 `docs/MAGI_HG_Z_EXTERNAL_E3_ZAPBENCH_RESULTS.zh-CN.md`（仅引用归档 JSON 精确数值，保持 `n_animals=1` 与 `taxis_accessed=false` 声明，给出 Stage 2B `03 taxis` 候选冻结规则），验证 `git diff --stat` 为空且 `git status -s` 仅包含上述 14 个新文件后暂停等待用户审阅。

## 3. Re-plan 触发条件

- 任一数学 oracle 失败、`E1` 复现误差 `> 1e-10`、`G4`/`G5` 误差 `> 0.0`；
- 任一新空间划分在底层 `c1m`/`zgc2m`/`zgc3m` 中出现维度假定错误、奇异矩阵或 `RuntimeWarning`；
- 任一分区预估耗时 `> 45 min` 或实际耗时 `> 60 min`；
- 任一门控 `G1–G7` 未通过。
