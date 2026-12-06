# Phase A 独立 Oracle 审查

## 结论

**Gate 1 技术审查通过；未发现剩余 material blocker。** 已核对本轮稳定版本、两个已知问题的修复、完整永久测试回执、合成端到端 smoke、数值 oracle，以及新增的 coverage / record ledger / outer-cache 定位字段。

这只表示技术上可交给 Parent 决定是否释放完整科学 fit：**本报告不代替 Parent 的明确 release**。本审查没有启动真实 cohort 的 full LOAO fit 或 held-target score，没有读取真实拟合结果，也没有判断 scientific winner。

## 冻结与审查版本

- Protocol SHA-256：`68375a5cdb915399c7b609a0732fcd680a105783549a3ca76a7989ecd3a46c49`
- 更新后的 freeze manifest SHA-256：`16768eee31976a3b3024ba106908b21ab84698356d8078494b5f47ff56f0b625`
- manifest 回执：12 个 artifact pins 与 4 个 metadata pins 均核对通过；design SHA-256 为 `e3e4bcb9cabfcefa04f32a8bd64b5065d9e75d239e94d4b79fa1cc8ce1e3a5ff`。
- 最终审查源文件 SHA-256：`data.py` `f69988f42bbdfcd7b5d9b6cd1024acd383816e97c94bca9526189b5d4a33b10e`；`runner.py` `b8eacb63d0c1273921465a5552cfdde69c7139db90507def3fe0ad87760f69c8`；`density.py` `000807d2e705fa69031d9ecf6be071b47a923820cc0432c287f137e7ac1a01c4`；`background.py` `7cf640fc5ef6894a34a20277ddc1eebc2f984d40397e79ad43f6b9ad21a02d56`。
- `phase_a_verification.json` 中的 source/test hashes 与上述稳定版本一致。输入回执记录 20/20 signal 文件全文件 SHA-256 匹配、20/20 label 文件匹配；提取为 19 个受支持 record、record 24 因缺 RIMR 保持 unsupported、1,176 个 observed prediction rows。fit plan 仍为 planned-only，83 个 inner pools / 2,905 inner jobs、19 个 outer pools / 57 outer jobs；当前 fit plan 的 input identity 与 extraction 一致。

## 两项已知问题的关闭证据

### 1. Fit cache 身份包含精确有序 source-record tuple

`data.job_key` 将有序 `source_records` 连同 model、rho、eta、input identity 和 code identity 纳入键。fit-plan 与 runner job builder 均从同一冻结顺序的 `data.pool_records` 取得记录，并交给同一 `job_key`。永久回归测试反转 source-record 顺序后确认 cache key 改变、原 cache 不命中。另以当前 `runner._fit_cells` 做了实际合成 cache-consumer 探针：第一次写入临时 `FitCache`，第二次禁止重新 fit 并从 JSON cache 恢复；命中且 log scores 与首轮逐项相同。

### 2. `_block` 按 origin 隔离 prefix 与 target label

当前 `_block` 保留每个自身 prefix 有效的 origin，并将后续 prefix 无效行另存为 `invalid_rows`；不会因更晚的未来 label/prefix 反向删除早先 origin 的预测输入。source train 和 inner validation 仍要求完整 prefix 与完整 target support；外层 label 缺失不会抹除同 origin features，也不重归一化固定 support。

永久回归 fixture 保留 q6、q7 的输入特征，标记 q7 target label 不可用、q8/q9 prefix 无效；它检查 q6 NLL 有限、q7 NLL 缺失、全 support primary unavailable。我的独立合成 fit/score 探针得到 q6 NLL2 `1.8418804662590313`（有限）；q7 label 不可用，因此 NLL 保持 NA。使用同一拟合模型和保留的 q7 输入单独生成了真实条件预测：mean `[0.5728202302534413, -1.148714973632762]`，covariance `[[0.40374951836852274, -0.06873091674539718], [-0.06873091674539718, 0.659615867709508]]`。这是合成 source fit 的边界验证，不是 cohort 预测结果。

## 新增报告字段核对

- **Coverage**：输出 pooled fixed-weight value/status/support，且含 per-animal 与 per-unit 的 required、valid、covered、missing counts 与 missing reasons。永久测试覆盖 NaN/None 未知 coverage 和分组 counts；合成 smoke 输出包含 `by_animal`、`by_unit` 与 support。
- **20-slot record ledger**：`data.record_ledger` 按 cohort record 生成 slot，包括 record 24 的 unsupported / 零 prediction rows / 无权重状态，并暴露 record、unit、animal denominator terms；永久测试覆盖 unsupported slot 与真实 unit denominator。由于尚未获准执行 full fit，尚无真实 20-slot fit 结果可审。
- **Outer fitted JSON 定位**：`selected_models` 为每个 unit/model 提供 cache key/file、anesthesia、source animals/有序 source records、选中的 rho/eta；core JSON 通过 cache consumer 恢复。全量 outer fits 尚不存在，Gate 2 应核实真实路径、JSON 参数和 replay 的对应关系。
- **Full-fit 前 fresh verification**：`cmd_fit` 要求 `--gate1`，随后 `load_dataset` 会重新调用 `verify_frozen_design` 和 `verify_inputs`，再建 cohort tables / extract。审查没有调用该 fit 命令。

## 实际执行证据与独立数值 oracle

### 已捕获永久测试与合成 smoke

`receipts/phase_a_verification.json` 记录实际测试 argv：

```text
.venv/bin/python -B -m pytest -q -p no:cacheprovider test_pipeline.py test_background.py test_density.py
```

退出码 0，输出 `45 passed in 0.28s`。运行环境为 Python 3.11.17、NumPy 2.4.6、SciPy 1.17.1、Darwin arm64、native threads 1 / process 1。回执没有单独记录每个 subprocess 的 working directory；本 Oracle 没有重跑该 suite。

同一回执记录实际 synthetic smoke 命令 `.venv/bin/python -B /tmp/smoke_mode.py`，driver SHA-256 `d7d68fd2d96cf022677611169e2c4c7a2636b945f99745f5d6b3a38e64cdf989`，退出码 0，约 38.2 秒。30 个 synthetic pools / 72 行均走完 inner selection、outer fit、聚合与 JSON/cache reload；Mb/Mt/P 各评分 72/72 行，coverage groups 完整、无 failures、JSON safe，恢复 cache 的 scores 完全一致。临时 driver 已按要求删除；此 smoke 不是科学 fit。

### 本 Oracle 实际数值探针

以下探针在 Python evaluation 内存中执行，没有留下独立脚本或生产代码修改；均是可控的数学 fixture，不是 cohort evidence：

- 非对角 Gaussian conditional density 与 SciPy 直接条件分布/log-density 对照；2D、每维 100 点 Gauss–Legendre 积分为 `0.9999999999999895`，一个原始坐标 log density 为 `-3.2707748205244114`。
- 用户要求的同均值/异方差探针：两个手工构造的有效 K=2 条件 Gaussian family 对同一个 `Y=[1,-0.5]` 给出完全相同的条件均值 `[0,0]`、MSE2 均为 `0.625`；output covariance 分别为 `0.25 I` 与 `4 I`，NLL2 分别为 `1.4757913526447273` 与 `1.690210713764618`，与独立 SciPy density reference 一致。这实际证明均值 MSE 相同而分布 log score 能区分方差；不构成模型胜负判断。
- 极端 rare-component fixture 中 float64 posterior probability 下溢为 `0.0`，但保留 log weight 的 target log density 仍为有限值 `-801.8378770664093`。
- 向量化 64-step quantile endpoints 与独立 Brent roots 比较，50%/90% 两通道最大绝对误差 `7.105427357601002e-15`。
- 独立重算 prefix background moments 与 `B(B+W/n)^+` prefix；未消费的 NaN/Inf suffix 不改变已消费 prefix，JSON 恢复后的 prefix 与原值 array-identical。
- 合成拟合模型 JSON round trip 后，`ConditionalGMM.from_json_dict` 恢复的 log scores 与原模型 array-identical。

## 限制与 Gate 2

当前 review 目录之外没有真实 `results.json` 或真实 outer fitted cache；fit plan 仍是 planned-only。Gate 2 必须在真实 LOAO 结束后复核 actual 20-slot ledger、17-animal/19-record/19-animal×AN/1,176-row 注册支持与固定权重、per-animal/unit coverage/support，以及 `selected_models` 中每个真实 outer JSON cache path/参数和 score replay。synthetic smoke 和独立数值 fixture 均不能替代这些检查，也不能用于科学 winner 结论。

RUN_CARD/README 的 gate 状态由 Parent 在最终 disposition 时更新；本 Oracle 只交付独立 Gate 1 审查，不单独授权 full fit。
