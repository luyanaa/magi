# B1 合成校准：Review 2 生产启动 / provenance / live artifact gate

## 决定

**Startup ACCEPTED — production 已真实启动且在本次审阅观察时仍运行。** 这只确认获授权的完整生产任务队列已进入 normative native-fit 并留有可读 provenance、live progress 与完成任务 artifact；不是 2,400 个任务完成，不是 scientific acceptance，也不对 synthetic score 作生物学解释。服务未被停止或重启。

## 绑定身份与启动配置

- Run：`full_calibration_001`；manifest `status=running`，启动时间 `2026-11-13T15:29:31Z`；CLI create-only 创建新 run root。
- 已批准源码身份仍为 `calibration_core.py` SHA-256 `398003667c00da3bb0f4e41b5e65494d63edbee1a7caef9b36e725bfe7fa4b94`、`runner.py` SHA-256 `fbfc33720c16d3dbec60bfdb444baec93ae114af7acef3922c2992dfc732c8ae`；execution record 与批准版本一致。
- 真实 argv 使用 `runner.py run --execute`，显式绑定当前 execution authorization `667a4c0202a931652ace8d41348f5b5b48d69fae0042b4d22d49fcfbb36692af`、preflight `1cba4bb9f1d97f18f90bbb137394bfcd2acd9854e5ad2b5b313ad5648a74d94b`、Gate-1 verify receipt `86d2a6e3a2dd8ac59889a1be771889ab279f78ddcb8e1043eb74f9e4bc251e0a`，且 protocol SHA 为 `8f776874712f5b3ee112a1562bca879c11e2300a6251fd635bc369fe091275dd`。
- 完整计划未缩减：`2,400 = 800 CAL-1 → 1,600 CAL-2`，每 block/arm `R=100`、每数据集 6,000 帧；仅拟合 `state_h` 与 `state_direct_2h`；K=1/2、五个 eta、K2 seeds 0–7 / max 500 / tol `1e-8`、T81、128 forecast draws（8×16）。单 dataset worker、每 worker BLAS=1，所有显式线程覆盖均为 1；cards sequential；无失败 scientific task 重试。inherited environment 和完整资源快照未持久化，仅记录选择的 overrides。

## 直接观察到的 live / artifact 证据

- 在本次读取 `proc://b1_full_calibration_001` 时，服务为 ready/running，PID 28642，`persist=true`、`detached=false`；stdout stream 不是单纯 receipt 转述，而包含 `profile_label=normative_production` 的真实 `b1_native_fit` started/completed 事件。该读取流已到 `CAL1__record6_fold1__K_I__rep027`：`state_h` 完成、`state_direct_2h` 开始。
- 本次读取的最新 `progress.json` 快照为 `updated_utc=2026-11-13T15:38:31Z`：terminal/succeeded `27/27`，failed `0`，remaining `2,373`；当前任务 `CAL1__record6_fold1__K_I__rep027`，当前卡 CAL-1。这里以文件内时间为观测点，不追逐后续计数。`execution_record.json` 与根 RESULTS 中 `15:35:27Z` 的 `18/2,400`、以及 startup receipt 中 `15:30:58Z` 的 `5/2,400` 均为较早快照，并非与此冲突；CAL-2 仍 queued after CAL-1。
- 已检查一项实际已完成任务：`tasks/B1-CAL-1/record_6_fold_1/K_I/closed_K_I/replicate_000/`。`status.json` 为 `completed`、无 failure；diagnostics 标 `status=completed`、保留 fitted heads/charts/candidate diagnostics，并记录 inner support `1997/627/627`、final support `2682/627/627`、627 个 test origins、6,000 帧、normative fit-grid 元数据；score archive 文件存在，diagnostics 绑定 SHA-256 `3780eaee4d89f1381d0a0f3d3722f42aaa4538a62bcadc788b27d7289ac037b0`。该检查不读取/重算任何 score，也不解码 NPZ 数值。

## 数据边界与解释

`execution_record.data_boundary` 声明 `synthetic_only_calibration_protocol=true`、仅使用已 pin nominal stimulus、`neural_payload_decoded=false`。实际 native-fit event 的 `synthetic_only=false` 是冻结 legacy normative-profile 字段；execution record 明确其不是数据访问许可，且该 run 的合成 DGM 边界与 manifest 一致。task diagnostics 另标 `synthetic_y_persisted=false`、`raw_forecast_draws_persisted=false`。历史设计 flags 未改，旧 roots/readiness 未改；resource snapshot/full fingerprint 未持久化。

## 审阅边界

本 review 只接受授权 startup/provenance/live artifact gate。没有重跑训练、测试、replay 或 model score；没有等待全部 2,400 tasks；没有停止服务或改 source/runtime artifacts。剩余生产执行状态、后续失败和完成情况不在这个启动 gate 的结论内。**结论：已授权生产真实运行，当前观测仍运行；无 startup blocker。**