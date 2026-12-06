# 预提取复核修订记录（仅实现与元数据）

本记录只说明预提取实现修订与来源身份收据沿革；不改变冻结分析定义，不含任何神经样本值、U、方向符号、概率、分数或实验结果。

## 收据沿革

原始 `source_identity_receipt.json` 以字节不变的重命名保留为 [`source_identity_receipt.pre_review.json`](source_identity_receipt.pre_review.json)，SHA-256：`22bc2b786097f6cd8de85310eef424bbe300d5dbd96b35efbd1e9071dfab8ef7`。随后通过现有命令 `--phase freeze` 新建 canonical [`source_identity_receipt.json`](source_identity_receipt.json)，SHA-256：`ee5830611162022366c814e9a1d6fad0f4d2832f6610b5c1314e1104d8af69f0`。新收据的 `frozen_files` 绑定最终 producer 与测试文件，并继续绑定原样保留的 protocol、result schema、RUN_CARD 和历史设计卡。`.pre_review.json` 仅作原始收据存档，不是 producer 的选择器、别名或兼容路径。

| 文件 | 原始冻结 SHA-256 | 本次冻结 SHA-256 |
|---|---|---|
| `run_experiment.py` | `fc3529370e8fc10735dec57f49f78d219a941569a605b834b6c0f8fbcff2f1f8` | `780583eea7ee746ffe6dff91ac2803d2076479ebfa2464aa0713497bcf234f36` |
| `test_experiment.py` | `87a3db4a0a357bb1d984d10bcdd9898c3cffa2bd5d6d64346840509f034a7477` | `87ecb7899d37bd94613238797d3b9e9b236a89d18da9341039852d50598b5a1b` |
| `source_identity_receipt.json`（原始收据；现存档为 `.pre_review.json`） | `22bc2b786097f6cd8de85310eef424bbe300d5dbd96b35efbd1e9071dfab8ef7` | — |
| `source_identity_receipt.json`（新 canonical 收据） | — | `ee5830611162022366c814e9a1d6fad0f4d2832f6610b5c1314e1104d8af69f0` |

`protocol.json`、`result_schema.json`、`RUN_CARD.zh-CN.md` 与历史 `NEXT_CARD.zh-CN.md` 的哈希分别仍为 `402f6eea25c4766866c977ca714bc44a4b95b3416fdda377eda0a20531f9b868`、`45af35cce25aa4acac01134e2b37fc53ae964e13d5b5628abeb517fd0e748142`、`242b501dc4b70cedfa9ce5109f043e09a7be916087df2185ec5135a4c79267b3`、`8a7e99eb2eb74d6193bb040226f3b7510648f45e8f9f74c72241361f7ec669ea`；冻结的协议、schema 和数学定义未改动。

## 修订内容与证据

- 移除以独立 revision 记录接受旧 `frozen_files` 代码快照的路径。canonical 收据必须精确匹配当前 producer、测试、protocol、schema、RUN_CARD 和历史设计卡的哈希；原始收据保留为独立的 `.pre_review.json` 存档，不参与当前执行。
- 在来源身份检查中，将收据顶层 source-manifest/window-plan 路径与 SHA、每条记录的 signal/label 路径与 SHA，直接绑定到 protocol 固定并校验哈希的当前 source manifest；同时检查记录顺序、animal/AN、literal labels、NPY header、geometry 与固定分母。原问题是收据内部自洽并不足以证明其来源声明对应冻结输入。
- 增补收据来源/记录哈希错配与代码快照错配的合成回归测试。另用不等重复数的对抗 fixture：donor A 有 4 条重复，其中过去类 P=0 仅 1 条；donor B 有 2 条重复且两条均为 P=0。按冻结的 donor-record 权重 `1/(D*k)` 对受限联合质量条件化，P=0 下未来符号为 −1 的概率为 `1/5`，而不是在过去类内重等权动物所得的 `1/2`。
- 修复后运行了两项合成测试：`SourceReceiptBindingTests.test_receipt_source_and_record_hashes_must_match_manifest` 与 `FoldAndScoreTests.test_conditional_uses_restricted_weighted_joint_mass`，均通过。
- 随后运行现有 metadata-only `--phase freeze`：收据输出报告 20 条记录、40 行 geometry，且 `neural_sample_values_read` 为 `false`。该命令仅冻结源字节身份、literal ID、数组 header 和 metadata geometry；没有读取样本数值，也没有计算 U、sign、probability 或 score。

本记录只描述实现与 metadata freeze 阶段，不构成 smoke/full 授权。随后独立预提取 receipt 标记 `GO_READY_PRE_EXTRACTION_ONLY`，director 另行授权并完成 smoke/full；独立 full audit 状态为 `INDEPENDENT_FULL_AUDIT_PASSED`。完整执行记录见 [`README.md`](README.md) 与 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。
