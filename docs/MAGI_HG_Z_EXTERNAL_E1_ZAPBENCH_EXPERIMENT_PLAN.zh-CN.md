# MAGI-HG `Z-External-E1` 实验计划（草案，待用户审阅确认）

> **状态**：草案，暂停等待用户批准后开始编码与执行；**尚未** commit 本计划及设计草案。  
> 对应设计：[MAGI_HG_Z_EXTERNAL_E1_ZAPBENCH_DESIGN.zh-CN.md](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/docs/MAGI_HG_Z_EXTERNAL_E1_ZAPBENCH_DESIGN.zh-CN.md)

## 1. 计划新增文件清单（零修改历史冻结文件）

文档（3）：
1. `docs/MAGI_HG_Z_EXTERNAL_E1_ZAPBENCH_DESIGN.zh-CN.md`（已起草）
2. `docs/MAGI_HG_Z_EXTERNAL_E1_ZAPBENCH_EXPERIMENT_PLAN.zh-CN.md`（已起草）
3. `docs/MAGI_HG_Z_EXTERNAL_E1_ZAPBENCH_RESULTS.zh-CN.md`（执行后撰写）

代码与脚本（6）：
1. `experiments/magi_hg_round/z_external_e1_zapbench_common.py`（SHA 锁定、3D 几何聚合、严格因果标准化、LOCO 数据加载）
2. `experiments/magi_hg_round/z_external_e1_zapbench_model.py`（复用 `z_p0_c1/c2/c5` 冻结校准/排序/权重/评估核，双轨 + 尾窗 + `G3` 因果扰动测试）
3. `experiments/magi_hg_round/z_external_e1_zapbench_runner.py`（`--selftest`、`--smoke` 2 条件、全量 `8×2×2` 并行 + `G4` 顺序复核）
4. `experiments/magi_hg_round/z_external_e1_zapbench_validation.py`（`G1–G6` 独立审计）
5. `experiments/magi_hg_round/z_external_e1_zapbench_score.py`（`HZ1–HZ4` 主几何/敏感几何/主切片/敏感切片/主窗/尾窗完整汇总）
6. `scripts/magi_hg_z_external_e1_freeze_protocol.py`（冻结规范协议 JSON）

归档产物（4）：
1. `results/magi_hg/z_external_e1_zapbench_v1_protocol.json`
2. `results/magi_hg/z_external_e1_zapbench_v1_results.json`
3. `results/magi_hg/z_external_e1_zapbench_v1_validation.json`
4. `results/magi_hg/z_external_e1_zapbench_v1_score.json`

## 2. 执行步骤（批准后推进）

1. 实现上述 6 个 Python 文件（100% 离线读取 `~/Library/Caches/magi-zapbench/`，严禁触发 `taxis` 或网络访问，零修改任何历史文件）。
2. 运行 `--selftest` 与 2 条件 `--smoke`（`gain`, `dark`，验证 `G3` 因果前缀不变性、零重叠、无 RuntimeWarning 与运行时估测）。
3. 冻结协议：`scripts/magi_hg_z_external_e1_freeze_protocol.py`。
4. 全量运行：`8 条件 × 2 切片 × 2 几何种子`（含 Track 1 `C1`、Track 2 `C2/C5/E2` 主窗 + 零重拟合尾窗、`G4` 2 条件顺序逐位复核）。预期纯 CPU 运行时间约 `5–15` 分钟（4 spawn workers）。
5. 运行独立校验（`validation.py`，确保 `G1–G6` 全通过）与评分汇总（`score.py`，对称报告 `HZ1–HZ4` 正负结果）。
6. 仅引用归档 JSON 精确数值撰写 `docs/MAGI_HG_Z_EXTERNAL_E1_ZAPBENCH_RESULTS.zh-CN.md`，核对 `git diff --stat` 为空；**审阅前不 commit/push**。

## 3. Re-plan 触发条件

- 本地 ZAPBench 缓存 SHA 不符或出现非零锚/探针交集；
- `G3` 因果扰动或 `G4` 上下文不变性误差 `> 0.0`；
- 任一几何种子出现空分区或 `r_a3` 非对角 / 非有限数值；
- 任一硬门控 `G1–G6` 未通过。
