# MAGI-HG ETGI v2 D1-R Phase 1 实验计划（冻结前稿）

## 0. 执行顺序

1. **前置核查**：校验 `v1`、`P0`、`D1` 全部冻结文件 SHA-256 与失败保留状态一致，确认不触碰任何既有文件。
2. **冻结协议**：运行 `scripts/magi_hg_etgi_v2_d1r_freeze_protocol.py` 生成 `results/magi_hg/etgi_v2_d1r_protocol.json`，绑定 design/plan SHA、canonical body SHA 与 `v1/P0/D1` 指纹。
3. **Smoke 验证**：运行 `etgi_v2_d1r_runner smoke` 验证 R0（`mpmath` 50 位、PyTorch float64 autograd、FD、网格收敛、MC 矩）及单种子快跑零 `RuntimeWarning`。
4. **正式运行**：运行 `etgi_v2_d1r_runner formal` 生成 `results/magi_hg/etgi_v2_d1r_results.json`（R0 + 310 条拟合记录）。
5. **独立验证**：运行 `etgi_v2_d1r_validation formal` 生成 `results/magi_hg/etgi_v2_d1r_validation.json`。
6. **评分与汇总**：运行 `etgi_v2_d1r_score formal` 生成 `results/magi_hg/etgi_v2_d1r_score.json`。
7. **报告与停止**：编写 `docs/MAGI_HG_ETGI_V2_D1R_RESULTS.zh-CN.md` 并向用户汇报，不启动 Phase 2，不执行 git commit/push。

## 1. 标准运行命令模板

所有命令均在仓库根目录使用 `.venv/bin/python` 与 `-W error::RuntimeWarning`：

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  scripts/magi_hg_etgi_v2_d1r_freeze_protocol.py

PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_d1r_runner smoke

PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_d1r_runner formal

PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_d1r_validation formal

PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_d1r_score formal
```

## 2. 产物清单（仅新建 `etgi_v2_d1r_*`）

- 文档：
  - `docs/MAGI_HG_ETGI_V2_D1R_DESIGN.zh-CN.md`
  - `docs/MAGI_HG_ETGI_V2_D1R_EXPERIMENT_PLAN.zh-CN.md`
  - `docs/MAGI_HG_ETGI_V2_D1R_RESULTS.zh-CN.md`
- 代码：
  - `experiments/magi_hg_round/etgi_v2_d1r_common.py`
  - `experiments/magi_hg_round/etgi_v2_d1r_laplace.py`
  - `experiments/magi_hg_round/etgi_v2_d1r_grid.py`
  - `experiments/magi_hg_round/etgi_v2_d1r_runner.py`
  - `experiments/magi_hg_round/etgi_v2_d1r_validation.py`
  - `experiments/magi_hg_round/etgi_v2_d1r_score.py`
  - `scripts/magi_hg_etgi_v2_d1r_freeze_protocol.py`
- 结果：
  - `results/magi_hg/etgi_v2_d1r_protocol.json`
  - `results/magi_hg/etgi_v2_d1r_results.json`
  - `results/magi_hg/etgi_v2_d1r_validation.json`
  - `results/magi_hg/etgi_v2_d1r_score.json`

## 3. 验证与合规要求

- 严格禁止 NaN/Infinity 进入 JSON；所有非有限数以 `null` 存储并附布尔失败旗标。
- 所有产物必须携带：`scored=false`、`promotion="none"`、`p1_authorized=false`、`p2_authorized=false`、`p1_p2_executed=false`、`real_panel_joint_fit_authorized=false`、`real_panel_joint_fit_executed=false`、`v1_preserved_failed=true`、`d1_preserved_failed=true`。
- `etgi_v2_d1r_validation.py` 必须独立校验：SHA 链条（design/plan/protocol/`v1`/`P0`/`D1`）、310 条拟合记录唯一完整、严格有限扫描、R0 门与数值门/汇总复算一致性。
- 若 R0 任一核心预言机校验失败、网格在 `401` 节点仍未收敛或边界质量 $>10^{-5}$、或预估总耗时 $>15$ 分钟，立即停止排查并回退重规划。

## 4. 停止条件

Phase 1 报告生成且工作区仅含新建 `etgi_v2_d1r_*` 文件（零改动任何既有 tracked 文件）后停止，等待用户指示。
