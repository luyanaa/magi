> **当前执行入口：** [revision_2/README.md](revision_2/README.md)，含修复后的 producer、冻结收据、smoke/full 与独立审计证据。此根目录的源码、协议/schema、测试、收据、结果与 audit 均为原始历史冻结快照，保持不变。

# Toyoshima 条件历史增量探针

本目录实现一次本地缓存数据分析：预测固定晚期方向块 `S2`，比较 `P(S2 | S1,S0)` 与 `P(S2 | S1)`。它是固定晚期条件增量 probe；**不是**二阶齐次 Markov dynamics 的识别/验证，不检验时间顺序或因果 `F`。Pair 输入可能携带静态动物、背景或测量上下文。既有数据已暴露，local freeze 不是盲 preregistration 或外部 replication。

## 冻结和实现

- [`CARD.zh-CN.md`](CARD.zh-CN.md)：科学问题、解释边界和分析摘要。
- [`protocol.json`](protocol.json)、[`result_schema.json`](result_schema.json)：冻结协议和输出契约。
- [`run_experiment.py`](run_experiment.py)：复用缓存的 source folds / joint cells；无新方向特征、时间窗、平滑或 fallback。
- [`test_conditional_history.py`](test_conditional_history.py)：独立命名的合成测试模块，避免与旧实验的 `test_experiment.py` 模块名冲突。
- [`input_receipt.json`](input_receipt.json)：冻结输入和代码 bundle 的哈希绑定。
- [`smoke_results.json`](smoke_results.json)、[`results.json`](results.json)：smoke 与 full 实际产物；逐分层解释见 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。
- `audit/`：独立重建缓存 `J` 来源折并核对新结果的 pair 覆盖、记录/单位汇总及旧 current/prior parity；审计回执固定所核验的输入与结果哈希。

条件 pair 的零来源质量明确标为 `undefined_source_pair`，没有回退/平滑/合并；`S2` 的三类都保留。所有固定记录/单位槽及缺失原因都写入结果。模型分数按冻结的自身完整域与共同 paired 域分别汇总，不能跨不同 mask 对比。pair 匹配记录/动物数只供诊断，不作门槛；不等权重新归一 pair 内的动物。

## 运行

所有运行使用固定线程数和禁止 `.pyc` 写入的环境。下列命令是本次实际执行历史。producer 对收据与 smoke/full 结果采用 create-only 写入；不要为重跑而覆盖或删除现存 `input_receipt.json`、`smoke_results.json` 或 `results.json`。

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/run_experiment.py --freeze-input-receipt --reviewed --director-metadata-freeze
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/run_experiment.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_conditional_history/run_experiment.py --phase full --go
```

已执行的 smoke 仅以 `1, 15, 17, 23` 为 target；full 按 protocol 覆盖固定的 76 个 target unit slots。full 输出状态为 `FULL_COMPLETED`。运行状态和覆盖不是 Markov 假设检验或通过/失败阈值；不要为了改善分数改变 target、mask、特征、pair 支持或预测器。

SMOKE 与 FULL 的独立复核均已通过且无 mismatches；full receipt 在 [`audit/full_independent_receipt.json`](audit/full_independent_receipt.json)，独立重建了缓存 J 并核对 76 折、684 pair rows、80 record rows、76 unit rows、8 个分层汇总及 current/prior 旧结果 parity。覆盖结果不是性能 gate。详细结果与 receipt 哈希见 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。