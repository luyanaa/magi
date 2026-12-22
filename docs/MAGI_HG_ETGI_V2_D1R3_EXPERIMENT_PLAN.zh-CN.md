# MAGI-HG ETGI v2 D1-R Phase 3 实验计划（冻结前稿）

## 0. 执行顺序

1. 校验 `v1`（11 项）、`P0`（15 项）、`D1`（4 项）、`D1-R Phase 1`（4 项）、`D1-R Phase 2`（4 项）全部 `38` 份既有产物 SHA-256 严格一致。
2. 运行 `scripts/magi_hg_etgi_v2_d1r3_freeze_protocol.py` 冻结 `results/magi_hg/etgi_v2_d1r3_protocol.json`。
3. 运行 `etgi_v2_d1r3_runner smoke` 确认 `P3-R0` 全部通过、零 `RuntimeWarning` 且预估正式耗时 `< 15 min`。
4. 顺序执行正式流程：`runner formal` → `validation formal` → `score formal`。
5. 编写 `docs/MAGI_HG_ETGI_V2_D1R3_RESULTS.zh-CN.md`，核验 `git status -s` 仅含新建 `etgi_v2_d1r3_*` 文件后停止。

## 1. 标准命令

```bash
PYTHONPATH="/Users/yanlu/Google Drive/マイドライブ/brain_moe_pinn" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning scripts/magi_hg_etgi_v2_d1r3_freeze_protocol.py

PYTHONPATH="/Users/yanlu/Google Drive/マイドライブ/brain_moe_pinn" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning -m experiments.magi_hg_round.etgi_v2_d1r3_runner smoke

PYTHONPATH="/Users/yanlu/Google Drive/マイドライブ/brain_moe_pinn" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning -m experiments.magi_hg_round.etgi_v2_d1r3_runner formal

PYTHONPATH="/Users/yanlu/Google Drive/マイドライブ/brain_moe_pinn" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning -m experiments.magi_hg_round.etgi_v2_d1r3_validation formal

PYTHONPATH="/Users/yanlu/Google Drive/マイドライブ/brain_moe_pinn" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning -m experiments.magi_hg_round.etgi_v2_d1r3_score formal
```

## 2. 产物清单（仅新建 `etgi_v2_d1r3_*`）

- 文档：`docs/MAGI_HG_ETGI_V2_D1R3_{DESIGN,EXPERIMENT_PLAN,RESULTS}.zh-CN.md`
- 代码：`experiments/magi_hg_round/etgi_v2_d1r3_{common,2d_lap2,r5_lm,runner,validation,score}.py`、`scripts/magi_hg_etgi_v2_d1r3_freeze_protocol.py`
- 结果：`results/magi_hg/etgi_v2_d1r3_{protocol,results,validation,score}.json`

## 3. 停止条件

Phase 3 报告完成且工作区仅含新建 `etgi_v2_d1r3_*` 文件后立即停止，不执行 git commit/push、不进入 P1/P2 或真实数据联合拟合。
