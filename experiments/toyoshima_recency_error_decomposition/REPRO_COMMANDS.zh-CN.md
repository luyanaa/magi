# Toyoshima E5 recency decomposition — reproducibility

仅在仓库根目录执行。这里的 `--go` 是对本地离线保存向量数值计算的明确操作确认，不是动物采集、机构审查或发表批准；本次正式执行已收到父任务 GO，固定离线复算不要求额外父级或外部科学审批。真实采集、部署、外部传输及相应 oversight 仍须独立处理。严格先 smoke、检查通过后再运行 full；不要重生成预测、重拟合、改源 Y 归一化或改变掩码/容差。

使用已冻结通过的预检与正式冻结：

- `experiments/toyoshima_recency_error_decomposition/preflight_report_latest.json` SHA-256 `dc92220b12a9a1070de4acf2a43e973199744299f4244af8aefd6fb18935e1cc`
- `experiments/toyoshima_recency_error_decomposition/freeze_manifest.json` SHA-256 `3701e59266fe3eb5f0ff19cc338eb4724354b2f6d55848fff8fc71b0afbc4485`
- 原 E5 便携证据归档 SHA-256 `a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f`，收据 SHA-256 `9d247141f97d69ec0d302e1e67ea42005cb1d1af484d23f9cbfc2ab39c460880`。

以下是实际成功执行的 smoke 命令（ID 9、1、23、24）：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_recency_error_decomposition/run_recency_decomposition.py run --go --phase smoke --preflight experiments/toyoshima_recency_error_decomposition/preflight_report_latest.json --freeze-sha256 3701e59266fe3eb5f0ff19cc338eb4724354b2f6d55848fff8fc71b0afbc4485
```

Smoke 输出 `experiments/toyoshima_recency_error_decomposition/smoke_results.json`，SHA-256 `d1b5d3eb62eab6cb738f4a02431885a8715600d4f0b26cbdd086d446fff5447f`。

只有 smoke 通过后，实际执行 full 队列命令：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_recency_error_decomposition/run_recency_decomposition.py run --go --phase full --preflight experiments/toyoshima_recency_error_decomposition/preflight_report_latest.json --freeze-sha256 3701e59266fe3eb5f0ff19cc338eb4724354b2f6d55848fff8fc71b0afbc4485
```

全队列输出 `experiments/toyoshima_recency_error_decomposition/results.json`，SHA-256 `6096f4cb831f4bf571a3791c7a57f135886eaa8094abb8844c2350b047297cc5`；状态 `COMPLETED_FULL_COHORT`，20 records / 60 primary record-arm cases / 20 gain E5-R bridge pairs。结果为紧凑 JSON，不复制原始数组。独立 archive-derived 数值审计已完成；实际独立 CLI、覆盖量及收据见下节。

可在不重跑实验的情况下核对输出字节：

```sh
shasum -a 256 experiments/toyoshima_recency_error_decomposition/smoke_results.json experiments/toyoshima_recency_error_decomposition/results.json
```

解释恒等式、实际结果、掩码覆盖、边界与 E6 决策见 `RESULTS.zh-CN.md`。

## 独立 archive-derived 数值审计（实际执行）

本次独立审计使用冻结的 plan/freeze/preflight 与完整 E5 portable archive，不导入 producer 的数学 decomposer/aggregator。Smoke 收据 `independent/independent_audit_smoke_schema_receipt.json` SHA-256 `761ad3afd039927888d856eced8bcaad55c758e4171caa52d5c72bd8b36b5016`：`SMOKE_NUMERICAL_AUDIT`，ID 9、1、23、24，12 cases + 4 bridge pairs、1,571 checks、0 failures。Full 收据 `independent/independent_audit_full_schema_receipt.json` SHA-256 `b49d0cb5124d8d2b30fac912e492ad5435b9afe846b6c1afbbba2f27f5851c13`：`PASS_NUMERICAL_AUDIT`，20 records、60 cases + 20 bridge pairs、17 animals / 19 animal-stratum rows、6,968 checks、0 failures；producer adapter 比较 20 records / 60 cases / 20 bridge pairs / 19 animal-stratum rows，3,251 checks、0 failures。此状态不是统一科学接受、独立生物重复或 E6 检验。

实际执行的 independent checker SHA-256 `7bc8400e999a28eb7d4fafab35793aa17840fc049d1eae7824b5a8b502e7147b`。以下命令在仓库根目录运行，bytecode 与 native thread 环境在启动前设置，输出选择新的独立收据路径：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_recency_error_decomposition/independent/recency_decomposition_audit.py \
  --go --mode smoke --sample-ids 9 1 23 24 \
  --archive experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_full_evidence.tar.gz \
  --receipt experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_evidence_receipt.json \
  --plan experiments/toyoshima_recency_error_decomposition/independent/audit_plan.json \
  --freeze-manifest experiments/toyoshima_recency_error_decomposition/freeze_manifest.json \
  --preflight experiments/toyoshima_recency_error_decomposition/preflight_report_latest.json \
  --producer-result experiments/toyoshima_recency_error_decomposition/smoke_results.json \
  --expected-plan-sha256 a2f57104fe1af67512816cb571988c05b3a19a4a506a8fe34ded1ad3780aabe6 \
  --expected-code-sha256 7bc8400e999a28eb7d4fafab35793aa17840fc049d1eae7824b5a8b502e7147b \
  --expected-freeze-sha256 3701e59266fe3eb5f0ff19cc338eb4724354b2f6d55848fff8fc71b0afbc4485 \
  --expected-preflight-sha256 dc92220b12a9a1070de4acf2a43e973199744299f4244af8aefd6fb18935e1cc \
  --output experiments/toyoshima_recency_error_decomposition/independent/independent_audit_smoke_schema_receipt.json
```

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_recency_error_decomposition/independent/recency_decomposition_audit.py \
  --go --mode full \
  --archive experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_full_evidence.tar.gz \
  --receipt experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_evidence_receipt.json \
  --plan experiments/toyoshima_recency_error_decomposition/independent/audit_plan.json \
  --freeze-manifest experiments/toyoshima_recency_error_decomposition/freeze_manifest.json \
  --preflight experiments/toyoshima_recency_error_decomposition/preflight_report_latest.json \
  --producer-result experiments/toyoshima_recency_error_decomposition/results.json \
  --expected-plan-sha256 a2f57104fe1af67512816cb571988c05b3a19a4a506a8fe34ded1ad3780aabe6 \
  --expected-code-sha256 7bc8400e999a28eb7d4fafab35793aa17840fc049d1eae7824b5a8b502e7147b \
  --expected-freeze-sha256 3701e59266fe3eb5f0ff19cc338eb4724354b2f6d55848fff8fc71b0afbc4485 \
  --expected-preflight-sha256 dc92220b12a9a1070de4acf2a43e973199744299f4244af8aefd6fb18935e1cc \
  --output experiments/toyoshima_recency_error_decomposition/independent/independent_audit_full_schema_receipt.json
```

Producer 的 `run` parser 支持 `--output`，写入使用 exclusive create，拒绝覆盖现有 JSON；当前默认 `smoke_results.json` 与 `results.json` 已存在。未来固定离线 producer 复算应通过 `--output` 指向该 workstream 下新的、尚不存在的路径。上面的实际执行是独立核算，不是 producer rerun；本工作没有声称重新运行过 producer。