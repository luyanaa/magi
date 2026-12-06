# Gate 1 正式技术审查记录（最终判定）

**Gate 1 判定：PASS（仅实现与合成验证门）**。本判定仅适用于下述 identity-bound synthetic candidate；不授权阶段 2 真实数据 preflight/real fit/train，不表示任何生物学结果、科研胜出或 closure。后续真实 metadata-only preflight 仍须 Main 明确授权 Producer。

## 审查范围与身份

对照冻结 `MODEL_SPEC.zh-CN.md`、`model_protocol.json` 数值契约，静态审查了 `kernel_core.py`、`pipeline.py`、`data.py`、`runner.py`：PCA/缩放、K=1/2 joint-GMM 与 Ridge、温度条件律及 PIT、stage/split/weights/selection/refit、直接与 composed law、评分/MC/重放、metadata header-only 边界和 train payload 前的显式身份 guard。数据模块仅做代码阅读；未调用真实数据检查或载荷读取。

此前独立窄合成数学 probe 的源码身份，仅用于记录该窄数学证据；它早于最终 pipeline/runner 修复，不替代下方最终候选身份：

- `kernel_core.py`: `8381b79f7f039d889ecc8a035833adef2cb16f92db7aa566801a3b6530046922`
- `pipeline.py`: `c77bc64061b862e95a1f0b6f26d66cd3c2dd13c7b8302730b9aeb0220cad555b`
- `data.py`: `a581b57a01c9e2fe7074e14bd97444808ce90864cb352e87805d1559398c8b58`
- `runner.py`: `d73d3dbcc9f9c13b5fc63fa1a493e9fa41e328a53de4355a0259972ba516ba06`
- 冻结 `model_protocol.json`: `dd89fc64329641f9b999d8694dc2d5d1c57db5ec49c5fc938bde159e57847620`
- 既有 `.venv` runtime：Python 3.11.17、NumPy 2.4.6、SciPy 1.17.1。

独立窄 probe 的实际观察：

1. 手工构造的非平凡 K=2 joint Gaussian，对温度 `T=0.4, 1.7`，以独立 NumPy/SciPy 条件高斯、log-density 与 target-prefix posterior/Rosenblatt 公式逐项核对；最大绝对差 `4.440892098500626e-16`。这是条件数学核对，不是 K=2 fit 或完整 pipeline 证明。
2. 非对称均值、非对角 full covariance 的 6D direct GMM 与 Ridge PIT，按 `[3,4,5,0,1,2]` 同步重排观测、均值、协方差，并对照独立 Cholesky-Phi 公式；最大绝对差 `1.1102230246251565e-16`。
3. 高公共 log-offset K=2 边界点（`x=sqrt(2000)`、三维 target 均为 `1000`）：当前 probe 观察到两个输入 log posterior 均为 `-0.6931471805599453`、线性 posterior 总质量精确为 `1.0`、PIT 为 `[1.0,1.0,1.0]`。

最终候选 receipt 与当前源码、冻结协议及 runtime 身份一致；旧 receipt `f304cc8f…` 已 superseded，本判定仅使用 v2：
- `experiments/toyoshima_state_kernel_b1_round/synthetic_verification_v2.json` SHA-256：`062da0c104f238f9b6151f09a4c4b7dde694d6b24c99319e3f5f3838a96fb984`，receipt status `passed`。
- `kernel_core.py`: `8381b79f7f039d889ecc8a035833adef2cb16f92db7aa566801a3b6530046922`
- `pipeline.py`: `0e402b41f538dfc850578e7516384d2167dda5d77e0f6d3b87384299a18b3640`
- `data.py`: `a581b57a01c9e2fe7074e14bd97444808ce90864cb352e87805d1559398c8b58`
- `runner.py`: `61194aec5dce36c2055e3f19efbc7a9115d0ae826cdae454ca3c346980129c77`
- 冻结 `model_protocol.json`: `dd89fc64329641f9b999d8694dc2d5d1c57db5ec49c5fc938bde159e57847620`
- Receipt runtime：CPython 3.11.17、NumPy 2.4.6、SciPy 1.17.1、单进程、五项 BLAS/thread 环境变量均为 `1`；当前 `.venv` 版本与之相同。
- Progress/receipt 记录 Producer 的 `verify-synthetic`、CLI help、实际 replay CLI 均 exit 0；Oracle 未重跑这些命令或 131072-sample fixture。receipt 的 E2E profile 明确为 reduced synthetic profile，production grid 未运行。

## 四项原始阻断复核（均关闭）

1. **Forecast-law paired status**：pipeline #DF2E 的 `_score_test_stage` 按每个 law 实际 NLL/ES 生成 `forecast_status`（754–767），`_paired_risks` 使用 law status（586–623），包含 composed/product law。v2 receipt 对 92 起点的 primary pair 从 per-origin arrays 独立重算并匹配：NLL delta `-0.01553052369535024`、ES delta `0.06264846483165609`，support 92；实际 replay CLI exit 0。
2. **合法零支持与非法 range**：runner #59BC 分开检查合法 `[0,58]` frame block 的空 common-origin 结果与非法 `(5,5)` range；v2 receipt 分别记 `unsupported_no_origins` 和 `support_failure`。pipeline #DF2E 的 `_build_stage` 在零 origin partition 上显式产生 `unsupported_no_origins`（169–172）。
3. **Native 3D NLL 逐周期**：pipeline #DF2E 生成 state_h/clock_h 每个 test cycle 的 mean NLL 与 support（827–841）；runner synthetic proof 将其与保存的 per-origin NLL 数组逐周期重算并比对（runner #59BC，656–674）。v2 receipt 两项均报告 support 92，并记下各自均值；replay 比较包含该字段且实际 CLI exit 0。
4. **ED 失败与无支持区分**：pipeline #DF2E `_energy_distance_report` 先检查 support，零支持才标 `unsupported_no_origins`，有支持则按依赖/采样/数值失败分类（626–666）；runner #59BC 有对应语义例（584–604）。v2 receipt 观察到 dependency=`model_failure`、sampling=`sampling_failure`、numerical=`numerical_failure`、真正无支持=`unsupported_no_origins`。

## K2 诊断计数修正

当前 runner #3BA7 的 `valid_start_count` 只计 `converged` 或 `finite_at_iteration_cap`（347），与 kernel_core #3F88 返回/保留的有效 start 状态相符（295–334、572–592）。v2 receipt 对实际 K2 fit 报 `valid_start_count=8`、`selected_seed=0`；旧 v1 中错误 `successful_start_count=0` 的 receipt 未用于本判定。

## 最终结论与边界

Gate 1 对最终候选判定 **PASS**：四项原始阻断已通过当前源码路径与 identity-bound synthetic receipt 证明关闭，K2 诊断计数也已修正并纳入新 receipt。这个门仅证明本轮实现和合成技术验证达到进入下一阶段的条件；没有执行真实数据 metadata-only preflight 或任何 real training，也没有运行完整 production grid，不作跨动物/跨指标科研胜出判断。
