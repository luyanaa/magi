# MAGI-HG ETGI v2 Real-Mouse Phase 1 (`etgi_v2_real1`) 实验执行计划

所有命令均在仓库根目录 `/Users/yanlu/Google Drive/マイドライブ/brain_moe_pinn` 下以 `.venv/bin/python -u -W error::RuntimeWarning` 与单线程 BLAS 环境执行。

## 1. 冻结协议

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  scripts/magi_hg_etgi_v2_real1_freeze_protocol.py
```

输出：`results/magi_hg/etgi_v2_real1_protocol.json`。若 smoke 阶段修复任何代码问题，必须在 `formal` 前重新执行本命令以保证代码与协议 SHA 严格一致。

## 2. Smoke 验证（单鼠 `DY_009`，单起点，不写入正式结果）

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_real1_runner smoke
```

确认：零 `RuntimeWarning`、`R1-R0` 全通过、预计全量 7 鼠运行时间 `< 25 min`。

## 3. 正式运行（7 鼠全量 546 次拟合）

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_real1_runner formal
```

输出：`results/magi_hg/etgi_v2_real1_results.json`（原子严格有限写入）。

## 4. 独立验证与评分

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_real1_validation

PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_real1_score
```

输出：`results/magi_hg/etgi_v2_real1_validation.json` 与 `results/magi_hg/etgi_v2_real1_score.json`。

## 5. 报告与卫生核查

- 撰写 `docs/MAGI_HG_ETGI_V2_REAL1_RESULTS.zh-CN.md`，所有数字严格取自已归档 JSON。
- 执行 `git diff --stat`（必须为空，零历史文件修改）与 `git status -s`（仅含新增 `etgi_v2_real1_*` 文件）。
- 审阅前不提交、不推送。
