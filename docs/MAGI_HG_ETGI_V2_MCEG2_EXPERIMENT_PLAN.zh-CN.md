# MAGI-HG `etgi_v2_mceg2` 实验计划（Stage 1A）

> **状态**：已获用户批准，执行阶段 1（`MCEG2` Stage 1A 离线实验）；**审阅前不 commit/push**。  
> 对应设计：[MAGI_HG_ETGI_V2_MCEG2_DESIGN.zh-CN.md](file:///Users/yanlu/Google%20Drive/%E3%83%9E%E3%82%A4%E3%83%89%E3%83%A9%E3%82%A4%E3%83%96/brain_moe_pinn/docs/MAGI_HG_ETGI_V2_MCEG2_DESIGN.zh-CN.md)

## 1. 新增文件清单（14 个文件，零修改历史冻结文件）

文档（3）：
1. `docs/MAGI_HG_ETGI_V2_MCEG2_DESIGN.zh-CN.md`
2. `docs/MAGI_HG_ETGI_V2_MCEG2_EXPERIMENT_PLAN.zh-CN.md`
3. `docs/MAGI_HG_ETGI_V2_MCEG2_RESULTS.zh-CN.md`（执行后撰写）

代码与脚本（7）：
1. `experiments/magi_hg_round/etgi_v2_mceg2_common.py`
2. `experiments/magi_hg_round/etgi_v2_mceg2_engine.py`
3. `experiments/magi_hg_round/etgi_v2_mceg2_eval.py`
4. `experiments/magi_hg_round/etgi_v2_mceg2_runner.py`
5. `experiments/magi_hg_round/etgi_v2_mceg2_validation.py`
6. `experiments/magi_hg_round/etgi_v2_mceg2_score.py`
7. `scripts/magi_hg_etgi_v2_mceg2_freeze_protocol.py`

归档 JSON 产物（4）：
1. `results/magi_hg/etgi_v2_mceg2_protocol.json`
2. `results/magi_hg/etgi_v2_mceg2_results.json`
3. `results/magi_hg/etgi_v2_mceg2_validation.json`
4. `results/magi_hg/etgi_v2_mceg2_score.json`

*中间分片检查点仅写入会话 scratch 目录，不写入仓库。*

## 2. 执行步骤

1. 实现 7 个 Python 文件（复用 `MCEG1` 引擎与阻尼牛顿顺序 `H=8` SMC）。
2. 运行 `--oracle` 与 `--smoke`（`CSH_ZAD_029` 端到端四模块检查），确认零 `RuntimeWarning`、零污染、预估各分片耗时均 `< 60 min`。
3. 冻结协议：`scripts/magi_hg_etgi_v2_mceg2_freeze_protocol.py`。
4. 分片执行（4 spawn workers + 逐任务原子 checkpoint）：`c4_synth` → `c1_ext6` → `c1_dev7` → `c3_m16` → `--assemble`。
5. 运行 `etgi_v2_mceg2_validation.py`（须 `7/7` PASS）与 `etgi_v2_mceg2_score.py`（严格分离 `ext6`/`dev7`）。
6. 仅引用归档 JSON 精确数值撰写 `docs/MAGI_HG_ETGI_V2_MCEG2_RESULTS.zh-CN.md`，核对 `git diff --stat` 为空且 `git status -s` 仅含上述 14 个新文件；停待审阅，不 commit/push。

## 3. Re-plan 触发条件

- 任一 oracle 检查失败（`GL(4)`、`AD`、`FD`、`lag1/2/4/8` 与 GH 尾部对比 200k MC、`M16→T8` 1D Grid `> 0.001`、或主滤波非零污染）；
- 出现任何 `RuntimeWarning`、非有限值、硬约束违约 `> 1e-3`、Fano 臂终点 `n_r_infeasible_final > 0` 或 MCEG 臂 SMC 稳定性 `> 0.01`；
- 烟雾测试预估任一分片耗时 `> 60 min`。
