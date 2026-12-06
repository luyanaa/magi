# Gate 2 正式技术审查记录（最终判定）

**Gate 2 判定：PASS（仅真实源 metadata/readiness 身份、未来命令与执行边界）**。本判定不授权 real training：readiness 的 `training_authorized=false`、`training_started=false`；未来 preflight/train 操作仍须 Main 的明确授权。没有任何科研胜出、efficacy 或 closure 结论。

## 绑定身份

核对了现有 metadata/readiness/v2 synthetic receipts 与当前源码/协议/runtime。以下文件 SHA-256 与 readiness 内绑定值及 v2 synthetic receipt identity 一致：

- `metadata_preflight.json`: `d83f4a1fd209c7b3d7b617d238c0863b50fdf565fdf68bf4ff189dd693c1e555`
- `training_readiness.json`: `c367ad775e133c59f4ce94fda65e1f869d4450479a08844d204c74dfa0feb4c0`
- readiness 内部 identity digest: `1349d4c726ddf5d015a921dbac796cca78c6fc5ba4de53334b3cf51cbbed7f81`
- combined source bundle: `5fa31aeff9e826e78ff329aaeaf3e86cbf7a3c4eeccfc16a1fe379ad1d7753ab`
- 当前 synthetic v2 receipt: `062da0c104f238f9b6151f09a4c4b7dde694d6b24c99319e3f5f3838a96fb984`
- `kernel_core.py`: `8381b79f7f039d889ecc8a035833adef2cb16f92db7aa566801a3b6530046922`
- `data.py`: `a581b57a01c9e2fe7074e14bd97444808ce90864cb352e87805d1559398c8b58`
- `pipeline.py`: `0e402b41f538dfc850578e7516384d2167dda5d77e0f6d3b87384299a18b3640`
- `runner.py`: `61194aec5dce36c2055e3f19efbc7a9115d0ae826cdae454ca3c346980129c77`
- 冻结 `model_protocol.json`: `dd89fc64329641f9b999d8694dc2d5d1c57db5ec49c5fc938bde159e57847620`
- runtime：CPython 3.11.17、NumPy 2.4.6、SciPy 1.17.1；单进程，五项 BLAS/thread 环境变量为 `1`。

实际文件 SHA 与上述 receipt 值一致；有效 `_train_guard` 窄调用也验证了 readiness 内部 digest、四源码、协议、runtime、preflight、source bundle 与 synthetic receipt 的整条绑定关系。

## Metadata-only preflight / readiness

现有 `metadata_preflight.json` 记录 status `metadata_only_sources_verified_no_neural_payload_decode`，并明确 `real_neural_payload_decoded=false`、`real_pca_or_target_computed=false`、`real_fit_started=false`。header/manifest 中：record 6 signal 为 float32 `(83,6000)`、rate `5.708529939465131`；record 4 为 float32 `(58,6000)`、rate `5.7136388215399005`；两条 stored input 均为 float32 `(1,6000)`。receipt 包含 labels、trial metadata 与完整文件身份记录；Oracle 本轮仅读已有 receipt，**没有重算任何数据文件 hash，也没有读取 NPY 数值载荷**。

readiness 与 metadata preflight、合并 source bundle、v2 synthetic receipt、协议、四源码及 runtime 完全匹配；readiness 仍记录 `execution_release=false`、`explicit_execution_authorization_required=true`、`training_authorized=false`、`training_started=false`、`scientific_efficacy_proven=false`、`closure_proven=false`。

## Guard 与未来命令边界

静态阅读 `runner.py#3BA7`：`_train_guard`（882–928）先要求显式 `args.execute`，再核 readiness 文件 SHA/内部 digest、协议与 source-bundle 参数、四源码/runtime、synthetic receipt、metadata-preflight SHA 和 readiness/preflight 数据身份相等；该函数没有调用 `inspect_all_records` 或 `load_real_arrays`。`_cmd_train` 才在 guard 返回后先重检 metadata（934–940），随后在 record 循环中才调用 `load_real_arrays`（946）；`data.py#C055` 的 `np.load` 仅位于该 loader 中且前有当前 metadata 对比（294–315）。

按用户指定，仅直接调用了 `runner._train_guard(args)`（`args.execute=True`，使用下方实际 readiness/preflight/protocol/source-bundle/v2 receipt 路径与 SHA），然后立即结束。合法身份返回 guard-only 结果，状态仍为 `training_authorized=false`、`training_started=false`、`real_neural_payload_decoded=false`；故意错误的 readiness SHA 被拒绝，错误为 `readiness file SHA-256 does not match --readiness-sha256`。没有调用 `_cmd_train`、CLI `train`、`inspect_all_records` 或 `load_real_arrays`，没有创建输出目录。

README 的未来 train 命令包含 parser 所需全部参数及当前有效 SHA，显式写入 `--execute`，并说明只有未来另获明确授权后才可运行；replay 命令参数/文件名与 CLI parser 和训练输出命名一致。README/CHANGELOG 将 actual preflight/prepare、无 `--execute` 的 exit-2 安全拒绝记录为既有 Producer 证据；Oracle 未重跑这些真实路径命令。README 不再复制逐输入文件 hash 表，而以 `metadata_preflight.json` 为权威；当前 metadata 中 manifest SHA 为 `5dad5be8ed3c7f9137629a769221b1803d142d7d844220d060b19e864ab2f182`，未发现早先误抄值。

## 最终范围

Gate 2 **PASS** 仅表示 metadata-only preflight/readiness 身份链、copyable future command 与 payload 前 guard 达到本阶段门槛。Producer 记录的 preflight/prepare 均 exit 0；本 Oracle 仅核验其现有产物并执行上述 guard-only proof。没有复跑 real preflight/hash-all-data、synthetic/full grids、任何 real `train --execute`，也没有 real numeric decode/PCA/fit。Readiness 不是科学验证或训练授权；后续训练仍须 Main 明确授权。
