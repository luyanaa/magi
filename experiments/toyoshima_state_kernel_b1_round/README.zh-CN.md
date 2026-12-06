# Toyoshima B1 数值引擎与真实训练结果

## 当前状态与边界

本目录已完成真实数据的 normative production B1 训练和四个 outer-fold no-refit replay。记录 `6`、`4` 均为 `ok`，train CLI exit 0；四折 replay 的 score/MC/PIT 数组和 summaries 均复现匹配。结果见 [RESULTS.zh-CN.md](RESULTS.zh-CN.md)，机器身份与执行事实以 [training_summary.json](training_run_current_readiness/training_summary.json) 和 [execution_record.json](training_run_current_readiness/execution_record.json) 为准。

本次使用现有 `.venv`、单进程、BLAS threads=1，未安装依赖；已实际解码真实 payload、构造 PCA/targets 并按冻结完整生产 profile 拟合。metadata-only preflight 和 synthetic proof 是先前阶段证据，不描述本次训练状态。

`training_readiness.json` 是训练前生成并保持未改写的历史身份快照；其中 `training_authorized=false`、`training_started=false` 仍如实保留生成时的字段值，不表示当前运行未获授权或未训练。本次真实运行另有明确用户授权，并通过 CLI `--execute` 与全部 hash guards。

冻结的 `model_protocol.json` 仍保持原始 `execution_release=false`，该历史设计字段未被本次授权覆盖或修改。真实执行授权来自单独的用户明确授权，而非 readiness 文件或设计 release 字段。

## 当前通过的身份锁

| 身份 | SHA-256 |
|---|---|
| synthetic 验证回执 `synthetic_verification_v2.json` | `062da0c104f238f9b6151f09a4c4b7dde694d6b24c99319e3f5f3838a96fb984` |
| metadata-only 预检 `metadata_preflight.json` | `d83f4a1fd209c7b3d7b617d238c0863b50fdf565fdf68bf4ff189dd693c1e555` |
| readiness `training_readiness.json` | `c367ad775e133c59f4ce94fda65e1f869d4450479a08844d204c74dfa0feb4c0` |
| readiness 内部身份摘要 | `1349d4c726ddf5d015a921dbac796cca78c6fc5ba4de53334b3cf51cbbed7f81` |
| 两记录合并 source bundle | `5fa31aeff9e826e78ff329aaeaf3e86cbf7a3c4eeccfc16a1fe379ad1d7753ab` |
| 冻结 `model_protocol.json` | `dd89fc64329641f9b999d8694dc2d5d1c57db5ec49c5fc938bde159e57847620` |

Synthetic proof 的四个实现文件 SHA-256（preflight/readiness 亦绑定相同值）：

- `data.py`: `a581b57a01c9e2fe7074e14bd97444808ce90864cb352e87805d1559398c8b58`
- `kernel_core.py`: `8381b79f7f039d889ecc8a035833adef2cb16f92db7aa566801a3b6530046922`
- `pipeline.py`: `0e402b41f538dfc850578e7516384d2167dda5d77e0f6d3b87384299a18b3640`
- `runner.py`: `61194aec5dce36c2055e3f19efbc7a9115d0ae826cdae454ca3c346980129c77`

回执记录 CPython 3.11.17、NumPy 2.4.6、SciPy 1.17.1、1 个进程、`OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=VECLIB_MAXIMUM_THREADS=NUMEXPR_NUM_THREADS=1`。任何实现文件、协议、运行时、synthetic receipt 或数据文件身份变化，都应重新生成新的 synthetic proof/preflight/readiness；不可重写旧回执来迎合新代码。较早的 `synthetic_verification.json`（SHA `f304cc8ff09075e209366098ce750193ade6930e8d135cd164a0fe5e798fc1cb`）因一个错误的 K=2 诊断计数已保留为 superseded candidate，**不得用于 readiness/训练**；仅 `synthetic_verification_v2.json` 是当前通过回执。

## Metadata-only 真实源预检

实际命令已从仓库根目录执行并通过（exit 0）：

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv/bin/python experiments/toyoshima_state_kernel_b1_round/runner.py preflight \
  --synthetic-receipt experiments/toyoshima_state_kernel_b1_round/synthetic_verification_v2.json \
  --receipt experiments/toyoshima_state_kernel_b1_round/metadata_preflight.json
```

该命令对文件计算完整 SHA-256/字节数，只读 NPY 文件头，并读取 manifest、literal labels 与 trial metadata。信号 NPY 在预检中没有用 `np.load` 解码或建立 typed signal array；没有算 PCA/target/NLL，也没有拟合。预检标记 `real_neural_payload_decoded=false`、`real_pca_or_target_computed=false`、`scientific_efficacy_or_closure_proven=false`。训练入口在全部身份重检完成前拒绝打开 payload。

实际源路径为 `../data_ladder/c_elegans_salt/`。两个样本各自独立建模/坐标，不合并通道或跨记录 PCA。预检确认几何、labels/trials 与 NPY headers；逐 input 文件路径、SHA-256 和字节数以当前回执为准。

| record | sample / animal | signal header | rate | literal labels | analysis clock（rounded） | per-record bundle SHA |
|---|---|---|---:|---:|---:|---|
| `6` | `180711g` / `6` | float32 `(83, 6000)` | `5.708529939465131` Hz | 83 | first frame / half-period `171.256` | `515a98a3901940c5d7659462d9b16bb08871f3856f0c60f1f8f93edff7f21a50` |
| `4` | `180711d` / `4` | float32 `(58, 6000)` | `5.7136388215399005` Hz | 58 | first frame / half-period `171.409` | `e0892621bccdda8816b5febffc04aa0ebd6418976c69776b9c7349945c852b85` |

两记录 stored input/stimulus NPY header 都是 float32 `(1, 6000)`；预检没有重建 `u_nom`。逐输入文件路径、完整 SHA-256 与字节数以 [`metadata_preflight.json`](metadata_preflight.json) 中 `record_preflights.6.source_identity.inputs` 和 `record_preflights.4.source_identity.inputs` 为权威；这里不重复抄录，避免双份维护。


### 冻结 common-support counts

统一 common origins 由冻结 cycle edges 与 `t >= max(a,29), t+58 < b` 的 half-open 规则给出；两个 horizon 共用这些 origin。下表是 `model_protocol.json` 中按帧边界定义的支持数，未读取信号值：

| record / outer fold | inner fit / calibration / validation | final fit / calibration / test | test-cycle origins（按序） |
|---|---:|---:|---|
| `6` / 1 | `1997 / 627 / 627` | `2682 / 627 / 627` | `342, 285` |
| `6` / 2 | `2682 / 627 / 627` | `3367 / 627 / 1654` | `342, 343, 342, 343, 284` |
| `4` / 1 | `1999 / 627 / 628` | `2684 / 628 / 628` | `343, 285` |
| `4` / 2 | `2684 / 628 / 628` | `3370 / 628 / 1656` | `343, 342, 343, 343, 285` |

`h=29`、`2h=58` frame；每折都按其 frozen split 独立构造 stage chart/模型。common support 数不是数据质量或科学有效性证明。

### 实际 readiness prepare

实际 `prepare` 使用上述 v2 synthetic receipt 与预检回执并通过（exit 0），生成 `training_readiness.json`。它记录的是当时的身份/实现准备状态，不代表科学 efficacy、动物层胜出或 closure；`training_authorized=false`、`training_started=false` 是训练前快照字段，现仍原样保留，不是当前运行状态。Ready manifest 固定了 4 个源码 SHA、protocol SHA、combined/per-record source bundle、preflight SHA、synthetic receipt SHA 与 Python/NumPy/SciPy runtime。

## 模型、目标与报告

七个实际拟合 head：

1. 一步 native 3D：`state_h`、`clock_h`。
2. 直接两步 joint 6D：`state_direct_2h`、`fullY_GMM_direct_2h`、`state_plus_Y_GMM_direct_2h`、`fullY_Ridge_direct_2h`、`clock_direct_2h`。

`state_composed_2h` 与 `clock_product_2h` 是由相应的一步 3D head 派生的两步 forecast law，不是新增拟合头。一步头的 native NLL 是条件三维分布评分；组成法两步 NLL 为两个 native 3D 条件因子的 log score 之和，目标是同一六维 `(x2,x1)` 路径。直接两步头则一次拟合 joint six-dimensional target `(x2,x1)`。这两种表示不混作相同模型，也不训练 fake 6D composition head。

纯生成组合每个 sample 都先从一步条件律生成 `x1`，再以该 generated `x1` 和纯协议定义的 Dirac lag copy `S_(t+h)=(x1,x0)` 作为后一步条件输入；不把真实未来状态作为生成输入、不加入隐式记忆/周期 ID。该拷贝仅是转移结构，不是 pseudo-target。2h direct density/NLL 保持 native stored target order `(x2,x1)`；Rosenblatt PIT 对 law 与观察值同时变换至规范坐标顺序 `(x1,x2)`。Temperature 作用于 native conditional covariance；非空 PIT prefix 的 posterior 以 `TΣ` 重新计算。

训练管线先按冻结 outer fold 的 inner fit/calibration/validation 做候选选择和原生温度校准，再按选定配置在 final fit 重拟合并用 final calibration 选温度，最后只在对应 held-out test support 上报告。每 cycle equal weight；所有特征、scalers、PCA chart、GMM/Ridge 参数、选定超参数/温度和 sampling profile 持久化以供 replay。每个 record/fold 分开拟合；不对跨折 PCA 轴作统一坐标对齐。

每个可估 2h law 保存 native joint NLL 与 energy score（含 MCSE），temperature-calibrated 6D Rosenblatt PIT（10-bin 与 central 50/80/90% coverage/诊断），以及周期支持/边界 crossing 状态；composition 与 direct law 另保存 ED。8 个冻结 reference pairs 均报告 NLL 与 ES 的逐 test-cycle paired difference、支持数、有效 denominator 与缺失原因：

- `state_composed_2h` − `state_direct_2h`
- `state_plus_Y_GMM_direct_2h` − `fullY_GMM_direct_2h`
- `state_direct_2h` − `fullY_GMM_direct_2h`
- `state_composed_2h` − `fullY_GMM_direct_2h`
- `state_composed_2h` − `fullY_Ridge_direct_2h`
- `fullY_GMM_direct_2h` − `fullY_Ridge_direct_2h`
- `clock_product_2h` − `clock_direct_2h`
- `state_composed_2h` − `clock_product_2h`

这些是各 record/fold 内的描述性结果，不形成合并动物总体分数、population p-value/bootstrap、单一全局胜出家族或统一 pass。缺失数据、模型/采样/数值失败和无支持周期分别标记；不会把 technical failure 当 0 loss 或完整 7-cycle 分母。

## 产物与 replay

本次已完成的输出目录为 [`training_run_current_readiness/`](training_run_current_readiness/)；其中包含：

- `record_<id>_outer_<fold>_parameters.json`：该折 PCA chart、七 head 的拟合/失败状态、scalers/参数、选择/校准配置、profile、seed/call-order 与 source identity。
- `record_<id>_outer_<fold>_test_artifacts.npz`：held-out origins/states/inputs、逐 origin native NLL 与 2h NLL/ES、ES batches、ED batches、PIT；仅已计算数组存在。
- `record_<id>_outer_<fold>_summary.json`：逐 cycle forecast/native 3D NLL/支持/状态、paired reports、ED、PIT 与边界 crossing。
- `record_<id>_summary.json`：单 record 的折汇总与描述性 paired risk；无跨动物统一分数。
- `training_summary.json`：本次真实运行的 status 与模型/协议/数据/readiness/source/runtime identity。

四个实际 no-refit replay 均生成 `replay_result.json` 与 `replay_test_artifacts.npz`，并匹配存储 score/MC/PIT arrays 和 fold summary。早期 synthetic proof 的 replay 是独立的 reduced synthetic fixture；它不替代本次真实 production replay。逐折结果、路径和匹配状态见 [RESULTS.zh-CN.md](RESULTS.zh-CN.md)。
## 本次实际命令归档

以下是本次 exit 0 的真实 train 命令归档；执行身份、完整 argv、授权文字和 exit receipt 以 [execution_record.json](training_run_current_readiness/execution_record.json) 为权威。输出路径 [`training_run_current_readiness/`](training_run_current_readiness/) 已存在且为 create-only；**不要在该目录重跑或覆写**。如未来另行授权新运行，必须使用新的 output-dir。

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv/bin/python -u experiments/toyoshima_state_kernel_b1_round/runner.py train \
  --execute \
  --readiness experiments/toyoshima_state_kernel_b1_round/training_readiness.json \
  --readiness-sha256 c367ad775e133c59f4ce94fda65e1f869d4450479a08844d204c74dfa0feb4c0 \
  --metadata-preflight experiments/toyoshima_state_kernel_b1_round/metadata_preflight.json \
  --protocol-sha256 dd89fc64329641f9b999d8694dc2d5d1c57db5ec49c5fc938bde159e57847620 \
  --source-bundle-sha256 5fa31aeff9e826e78ff329aaeaf3e86cbf7a3c4eeccfc16a1fe379ad1d7753ab \
  --synthetic-receipt experiments/toyoshima_state_kernel_b1_round/synthetic_verification_v2.json \
  --synthetic-receipt-sha256 062da0c104f238f9b6151f09a4c4b7dde694d6b24c99319e3f5f3838a96fb984 \
  --output-dir experiments/toyoshima_state_kernel_b1_round/training_run_current_readiness
```

以下 replay CLI 调用已在 train 完成后各执行一次；四个 output-dir 也已存在且为 create-only。**不要重复执行到这些既有目录**；每个退出码与单次 CLI 输出已保存到相邻 `.execution.exit` / `.execution.log`。

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv/bin/python experiments/toyoshima_state_kernel_b1_round/runner.py replay \
  --parameters experiments/toyoshima_state_kernel_b1_round/training_run_current_readiness/record_6_outer_1_parameters.json \
  --arrays experiments/toyoshima_state_kernel_b1_round/training_run_current_readiness/record_6_outer_1_test_artifacts.npz \
  --expected-summary experiments/toyoshima_state_kernel_b1_round/training_run_current_readiness/record_6_outer_1_summary.json \
  --output-dir experiments/toyoshima_state_kernel_b1_round/training_run_current_readiness/replay_record_6_outer_1
```

其余三折使用相同参数格式，`record/fold` 为 `6/2`、`4/1`、`4/2`；完整调用与对应结果均记录在 execution record 和 [RESULTS.zh-CN.md](RESULTS.zh-CN.md)。训练前另有一次不带 `--execute` 的 guard 测试，exit 2 且未打开 payload、未创建 run 目录；这是先前的 guard 证据，不是当前训练结果。

## 不能从当前证据声称的事项

- metadata/header/hash/label/trial 预检本身不证明 calcium 数值质量、信号稳定性、拟合收敛、校准性、预测优势或科学假设。
- 本次真实 normative production full grid 已运行，完成真实 PCA/目标构造、嵌套拟合和 held-out 报告；这些数值结果不等于科学 efficacy、因果机制、Markov/物理 closure 或跨动物迁移证据。
- 输出不是 clinical/animal-level generalization claim；不支持 B2、长期稳定性、PSD/Lyapunov、闭环安全或统一 efficacy/closure 结论。
- 原设计 `execution_release=false` 是冻结历史事实；readiness 的训练前 flags 也按原样保留，本次授权和运行记录不覆盖或改写它们。