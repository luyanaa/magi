# revision_2 执行与复核命令

以下为从 repository root 实际使用的命令环境。所有 Python 进程使用 literal `./.venv/bin/python`；先关闭 bytecode 写入，并固定单线程 BLAS：

```sh
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
```

## 本次完成的实际流程

```sh
./.venv/bin/python experiments/toyoshima_e5_execution/revision_2/e5_experiment.py preflight
./.venv/bin/python experiments/toyoshima_e5_execution/revision_2/e5_experiment.py freeze
./.venv/bin/python experiments/toyoshima_e5_execution/revision_2/e5_experiment.py smoke --go
./.venv/bin/python experiments/toyoshima_e5_execution/revision_2/e5_experiment.py run --go
./.venv/bin/python experiments/toyoshima_e5_execution/revision_2/e5_experiment.py recompute runs/full_20261030T055838Z --go
```

revision_2 `freeze` 在本输出目录是一次性、不可覆盖的操作；当前 manifest 为 `freeze_manifest.json`，SHA-256 `87549f38089e153ff0b0e4671ec90e8ac0d1418052505f545abaa12690302972`。不要在已冻结的目录重复执行 `freeze`，也不要覆盖 run/report/artifact。若需从头另行复现，应在保持同一 repository `experiments` 布局、v1 ancestry 与只读 archive 的干净工作副本中运行同一 driver；原始 v1 目录不可作为执行输出或修改目标。

## 冻结复核

CLI `smoke`、`run` 与 `recompute` 都调用 `verify_freeze()`。本次也直接执行了函数复核：

```sh
./.venv/bin/python -c "import sys; sys.dont_write_bytecode=True; sys.path.insert(0,'experiments/toyoshima_e5_execution/revision_2'); import e5_experiment as e5; f=e5.verify_freeze(); print({'state': f['state'], 'freeze_sha256': e5.sha256_file(e5.FREEZE_PATH)})"
```

`verify_freeze()` 逐项比对 revision_2 driver/helper/runtime/design/source index/status-rule hash、v1 freeze/source/helper 与 failed-smoke run-state ancestry、independent audit plan、已绑定 preflight digest 和 runtime descriptor。revision_2 freeze 绑定的 v1 freeze 为 `5abbec5ea7847b7f17e215bdef122d631a5c13872a2b40674735963637b2c41c`；v1 failed run-state 为 `28bfe568343ec3d7fd5d3c3658986b7ab82553a93dcafa7fa8003e09c8a580a7`。独立 audit plan 为 `8fc703c0e96b71abbd9482aea1db02419b8d14311efbdd61814bb389c17cf3a7`。

## 本次实际产物

- preflight：`preflight_01.json`，20 records 全面旧 bridge replay 验证，452,655 checks / 0 failures。
- smoke：`runs/smoke_20261030T040706Z/`，IDs `9,1,23,24`，4/4 records、44/44 cells；rollup 与 serialized no-refit roundtrip 通过。此为部分 pipeline boundary，不能用于 cohort 推断。
- original full：`runs/full_20261030T040730Z/` 当时 manifest 记录 20/20、220/220 COMPLETE；现在 `records/` 不完整，仅见 `sample_19.json`、`sample_24.json`、`sample_24.npz`。manifest/rollup 保留；没有 restore、re-run 或重建旧 records。
- original `replay_01.json` 是该原始 full 的历史 no-refit 报告，不替代已缺失的逐记录 bytes。
- verification full：`runs/full_20261030T055838Z/`，使用相同已冻结 CLI/协议/selection 完成 20/20、220/220；这是同一 cohort 的验证重复，不是独立生物重复或 blind run。新 run manifest SHA-256 `1684538834858da65dd909edc7678de79f5533dd4890274ead8af5f81df895b5`。
- verification no-refit replay：`replay_02.json`，新 run root `runs/full_20261030T055838Z`；20/220、target fit calls=0、1,392,820 checks / 0 failures、max absolute/scaled error 0。
- portable records archive：`runs/full_20261030T055838Z/portable_full_evidence.tar.gz`，43 members（20 JSON、20 NPZ、run manifest、animal rollup、run state），SHA-256 `a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f`。索引/成员 digest receipt：`runs/full_20261030T055838Z/portable_evidence_receipt.json`，SHA-256 `9d247141f97d69ec0d302e1e67ea42005cb1d1af484d23f9cbfc2ab39c460880`。43/43 archived members 与 source bytes/hash 核对一致；40/40 新记录 hash 也匹配旧 manifest 预期值；AN0/AN1 primary sensory rollup 的 2,718 numeric leaves 完全一致。
- 该 run state 保留原始字段；其 `status=COMPLETE`、20 records/220 cells，但 `outcome_exposure` 文本仍含 “Partial revision_2 E5 outcomes persisted”。将其与 run manifest、CLI replay receipt 一并审阅；未改写 run state。

## 独立数值审计

- reviewer-owned `../independent/audit_receipt.json`（SHA-256 `209fa95ebc03d8f1e724bd92d04306943b525b7d11889c91df9471d951a2c13d`）为 `PASS_NUMERICAL_AUDIT`：6,286,748 checks / 0 failures，additional failures omitted=0；20 records/220 unique cells，10 个 frozen literal cases 中 7 present、3 absent，225/225 次实际 row-level LS refits 成功。
- 冻结数值容差与实测最大 scaled 差：known/truth absolute tolerance $1e-12$，0.0004440892098500626；params/predictions $1e-8+1e-10\cdot\max(|actual|,|reference|)$，0.00021111522927194317；losses/rollups $1e-9+1e-12\cdot\max(|actual|,|reference|)$，0。scaled 规则为 $|actual-reference|/(atol+rtol\cdot\max(|actual|,|reference|))$。详细 finite-pair 数及 max absolute error 见 `RESULTS.zh-CN.md`。scientific_acceptance=false；没有 p-value、biological CI 或 unified scientific acceptance。
- receipt 绑定此处 portable archive/index、verification run manifest、freeze、protocol 与 independent audit plan。reviewer 已公布的实际审计命令（repository root）：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_e5_execution/independent/e5_artifact_audit.py --run-root experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z --freeze experiments/toyoshima_e5_execution/revision_2/freeze_manifest.json --record-archive experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_full_evidence.tar.gz --record-index experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_evidence_receipt.json --output experiments/toyoshima_e5_execution/independent/audit_receipt.json --go
```

审计报告与机器 receipt：`../independent/INDEPENDENT.zh-CN.md`、`../independent/audit_receipt.json`；此命令仅记录实际审计流程，不表示科学接受。

创建 portable archive 时从新 run root 执行（不会包含 archive 本身或覆盖 loose files）：

```sh
tar -czf portable_full_evidence.tar.gz run_manifest.json animal_rollups.json run_state.json records/sample_*.json records/sample_*.npz
```

旧 `040730` output 不要作为恢复/覆盖目标。新 verification rerun 并未改动冻结实现、protocol 或旧文件；完整 primary 数值、artifact hashes 与比较细节见 `RESULTS.zh-CN.md`。