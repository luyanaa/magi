# Toyoshima 连续 RIMR/RMED 模式转移密度 —— 执行轮

本目录执行已冻结的 metadata-only 设计（`experiments/toyoshima_mode_transition_design/`），检验：

> 在同一麻醉层、固定同一 record 的 `[RIMR, RMED]` 二通道 10 秒窗均值面板上，加入当前 prefix-background 偏差的二分量条件密度，是否在留出物理动物上改善对下一窗联合模式的条件密度预测，超出同一 source-only prefix 背景观察器与固定名义相位/时间上下文。

结论范围仅限该已暴露队列的回顾性 processed-observable 预测关联；不是因果、机制、在线预测或 Markov 证明。

## 当前状态（2026-11-03）

| 阶段 | 状态 |
|---|---|
| 冻结 manifest / protocol / 4 metadata pins 校验 | ✅ 12/12 + 4/4 |
| 20 个已处理 `.npy` 完整文件 SHA-256 + 20 个 label SHA | ✅ 全部匹配（只读） |
| 固定窗口几何、Z 提取、1176 个 target rows、19 units / 17 animals | ✅ 1290 states，row status 全 `observed`（输入可用，未评分） |
| `record 24` 缺 `RIMR` | ✅ `unsupported_joint_panel_missing_RIMR`，不建 Z、不评分；record 23 保留 |
| 永久 synthetic 测试 / 端到端数值 smoke | ✅ 实际 argv/输出/exit/代码 SHA/collected count 见 `receipts/phase_a_verification.json` |
| Gate 1（独立数值/管线审查：numeric core + pipeline smoke） | ✅ 已通过 |
| Gate 2（独立结果复算：结果/源边界/权重/解释） | ✅ 技术复算通过（见 review/phase_b_review.json） |
| 真实 full LOAO 与 `results.json` | ✅ 已完成（2026-11-03T10:17Z，exit 0，789.4 s）；Gate 2 技术复算通过 |

## 文件

- `data.py` — 冻结校验、full-file hash、几何复用、窗口提取、设计行、roster/权重、pool/job/cache 契约、固定支持聚合。
- `runner.py` — CLI（`design` / `inputs` / `extract` / `jobs` / `fit --gate1`），以及接入 `background.py` + `density.py` 的拟合/选择/评分编排。
- `test_pipeline.py` — 只针对真实风险的永久 synthetic 回归。
- `RUN_CARD.zh-CN.md` — 运行、验收、Gate、缓存与聚合规则。
- `receipts/` — 设计校验、输入 full-file hash、提取、fit plan 等 create-only 收据。
- `cache/features.npz` — float64 窗口均值与行索引（无模型输出）。
- `density.py` — K=2 weighted shrinkage-EM 与解析条件联合高斯混合（raw 坐标 log density、条件均值、marginal interval、JSON 序列化）。
- `background.py` — source-only G 矩与 prefix BLP 点观察器。
- `MODEL_API.md` — 上述两个模块的调用契约与数值语义。
- `../toyoshima_mode_transition_design/` — 冻结设计，只读。

## 复现 Stage A

```bash
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=.venv/bin/python
$PY -B experiments/toyoshima_mode_transition_round/runner.py design
$PY -B experiments/toyoshima_mode_transition_round/runner.py inputs
$PY -B experiments/toyoshima_mode_transition_round/runner.py extract
$PY -B experiments/toyoshima_mode_transition_round/runner.py jobs
$PY -B -m unittest experiments.toyoshima_mode_transition_round.test_pipeline
```

真值模型拟合（`fit --gate1`）在 Gate 1 通过且获得明确 release 前保持关闭。`--gate1` 只是调用方显式声明已获放行；不带该 flag 时命令以明确错误退出，不产生任何科学分数或占位结果。

## 本轮实际执行与使用

```bash
REPO="/Users/yanlu/Library/CloudStorage/GoogleDrive-arkw.hideki@gmail.com/マイドライブ/brain_moe_pinn"
"$REPO/.venv/bin/python" -B "$REPO/experiments/toyoshima_mode_transition_round/runner.py" fit --gate1
# cwd: $REPO; 1 process; PYTHONDONTWRITEBYTECODE=1; OMP/OPENBLAS/MKL/VECLIB/NUMEXPR=1
```

- 完成：83/83 inner pools、2,905/2,905 inner cells、19/19 outer pools、57 selected outer fits；1,176/1,176 rows 对 Mb/Mt/P 全部评分；0 failures。
- 产物：`results.json`、`receipts/fit_receipt.json`、`receipts/full_fit_execution.json`、`receipts/report_stats.json`、`receipts/fit_run.{stdout,stderr}.log`、`cache/fits/`。
- 结果草稿：[`REPORT.zh-CN.md`](REPORT.zh-CN.md)。真实数字只在上述 artifacts；技术复算通过不等于科学 PASS/统计显著性。
- 独立审查正式产物：[`review/PHASE_A_REVIEW.zh-CN.md`](review/PHASE_A_REVIEW.zh-CN.md)、[`review/phase_a_review.json`](review/phase_a_review.json)、[`review/PHASE_B_REVIEW.zh-CN.md`](review/PHASE_B_REVIEW.zh-CN.md)、[`review/phase_b_review.json`](review/phase_b_review.json)。`receipts/report_stats.json` 的 `gate2` 字段保留统计捕获时点的 pending 状态；最终 disposition 以 phase_b review 为准。
- 复算入口：`results.json` 的 `selected_models[].cache_key/cache_file`、`record_ledger`、`coverage`（含 by_animal/by_unit 计数）、`linked_receipts`；`cache/fits/**` 的模型 JSON 自带 eta/rho/source/input/code identity。

本轮变更：新增 data/feature/cache/aggregate 管线与 reporting 完整性字段（coverage 分组计数、20-slot ledger、selected model cache trace、逐 origin prefix/target 状态）；未改冻结设计、模型 family、网格、支持或旧 metadata flags。

## 边界

本目录是对已冻结设计的执行记录，不是新 cohort preregistration；未改动旧实验或旧 metadata 的 historical flags。已完成的只是 20 个已处理文件的 full-file hash 与窗口提取；尚无任何科学 density 评分。

- 不打开 raw movie / YFP / CFP，不做新采集，不联网、不安装。
- 不修改冻结目录、旧实验与原始 data；本目录 receipt 只新增实际 full-file hash 记录。
- 不加 filter / PCA / renormalize / impute / 响应排样；不做 p 值、CI、bootstrap、阈值或统一 PASS。
- 任一 registered row 技术缺失即主估计 `unavailable_full_support`，不重归一化、不见零填补。
