# MAGI-HG ETGI v2 Real-Mouse Phase 2 (`etgi_v2_real2`) 实验执行计划

所有命令均在仓库根目录以 `.venv/bin/python -u -W error::RuntimeWarning` 与单线程 BLAS 环境执行。

## 1. 冻结协议

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  scripts/magi_hg_etgi_v2_real2_freeze_protocol.py
```

输出：`results/magi_hg/etgi_v2_real2_protocol.json`。

## 2. Smoke 验证（含完整 `P0_GRAD_VERIFY` + `DY_009` 子集，不写正式结果）

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_real2_runner smoke
```

## 3. 正式运行（`P0` 硬门通过后自动进入 `P1`，总计 212 次拟合）

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_real2_runner formal
```

输出：`results/magi_hg/etgi_v2_real2_results.json`。

## 4. 独立验证与评分

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_real2_validation

PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_real2_score
```

输出：`results/magi_hg/etgi_v2_real2_validation.json`、`results/magi_hg/etgi_v2_real2_score.json`。

## 5. 报告与卫生检查
- 撰写 `docs/MAGI_HG_ETGI_V2_REAL2_RESULTS.zh-CN.md`（仅引用已验证 JSON 数值）。
- `git diff --stat` 为空，`git status -s` 仅含新增 `etgi_v2_real2_*` 文件；审阅前不提交不推送。
