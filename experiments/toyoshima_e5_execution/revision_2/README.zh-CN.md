# Toyoshima E5 真实数据执行（revision_2）

**当前唯一活动 CLI：** `experiments/toyoshima_e5_execution/revision_2/e5_experiment.py`。本目录包含 revision_2 driver/helper、自己的 preflight/freeze、run artifacts 和报告；父目录中的 v1 driver、pure_core、freeze 与失败 smoke 只作为不可变历史证据，不是当前入口、shim 或 re-export。

## revision_2 修订范围

唯一实现修复是消费冻结 `targets[].aliases`，将逻辑键 `early/ell5` 严格映射到已存在的 `early/onset_bridge` 物理 cell。每条记录仍为 11 个物理 score cells；没有新 cell、重复拟合或科学规则变化。protocol、independent audit plan、数值容差、cohort、source β、normalization、windows、tau、support/selection 和 metrics 均维持冻结值。

revision_2 freeze 通过 ancestry 锚定原 v1 official freeze 与 v1 failed-smoke run-state；它诚实记录 sample9 的新拟合/预测/scores 曾在 RAM 中计算后因 alias KeyError 失败，且未持久化 per-record artifact 或 scientific score、未检查 scientific score。它只先于 revision_2 的 run，并不声称盲化或先于所有 E5 计算。见 `RESULTS.zh-CN.md`。

## 运行环境与入口

从 repository root 使用 literal `./.venv/bin/python`，并保持线程/bytecode 设置：

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  ./.venv/bin/python experiments/toyoshima_e5_execution/revision_2/e5_experiment.py preflight
```

可用子命令：`preflight`、一次性不可变 `freeze`、授权的 `smoke --go` / `run --go`、以及 `recompute <run-root> --go`。`recompute` 从已存储参数、source arrays 和输入 archive 内冻结的 processed-ratio snapshots 重建结果，不重新拟合 target calibrations；这些 snapshots 不是 raw imaging 或新采集的 causal data。已完成的 freeze 不可覆盖；本目录中的实际命令和运行 ID 见 `RUN_REPRODUCE.zh-CN.md`。

revision_2 从显式 `PROJECT_EXPERIMENTS` 根读取 `toyoshima_state_recency_design`、`toyoshima_gain_kernel_20261030` 与 `toyoshima_control_20261029` 的冻结资料；hash-bound evidence/input archives（包括已处理 ratio snapshots）、设计根、v1 文件与 `independent/audit_plan.json` 均只读。所有 revision_2 新输出均在本目录。未安装依赖、未使用网络/GPU、未写 host fingerprint。

## 结果与范围

- 原始 `runs/full_20261030T040730Z/` 在运行时曾完成 20/20、220/220；当前其 `records/` 已不完整（仅见 sample_19.json、sample_24.json、sample_24.npz），run manifest/rollup 保留，未恢复旧文件。
- 当前便携 full evidence 是同一冻结 revision_2 CLI 的验证重复 `runs/full_20261030T055838Z/`：20/20、220/220，101 new calibration blocks、180 new predictions。不是新生物重复或 blinded outcome。
- `runs/full_20261030T055838Z/portable_full_evidence.tar.gz` 含 20 JSON + 20 NPZ + run manifest/rollup/run state，SHA-256 `a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f`；`portable_evidence_receipt.json` 列出全部成员 digests。40/40 new record hashes 匹配旧 manifest 预期，primary rollup 2,718 数值字段完全相同。
- 当前 no-refit replay：`replay_02.json`，20/220、target fit calls=0、1,392,820 checks 全部通过。原始缺失 record bytes 未重建。
- Smoke 仅为 alias/aggregation/serialization/no-refit pipeline-boundary 证据，不作 cohort 结果。完整 primary numeric values 与 hash index 见 `RESULTS.zh-CN.md`。
- 研究结论限于供给的 processed-ratio cohort、same-time predictive utility 和 nominal row-clock；不代表真实生物 onset、物理 gain、神经机制或因果效应。E6 尚不 collection-ready；E7 未运行。

- 独立 machine audit：`../independent/audit_receipt.json`（SHA-256 `209fa95ebc03d8f1e724bd92d04306943b525b7d11889c91df9471d951a2c13d`）为 `PASS_NUMERICAL_AUDIT`，覆盖 20/220、6,286,748 checks、0 failures；仅为冻结数值复核，`scientific_acceptance=false`，不构成科学接受或 human approval。独立报告与数值回执：`../independent/INDEPENDENT.zh-CN.md`、`../independent/audit_receipt.json`；准确复现命令见 `RUN_REPRODUCE.zh-CN.md`，完整 maxima/tolerances 见 `RESULTS.zh-CN.md`。
本目录报告为本地 exploratory AI-assisted 记录，不声称 human approval、authorship 或 preregistration。