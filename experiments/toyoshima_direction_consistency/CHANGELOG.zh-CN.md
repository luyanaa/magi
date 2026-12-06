# 变更记录

## 冻结的一致性实验定义与 producer

- 新增 `CARD.zh-CN.md`、`protocol.json`、`result_schema.json`、stdlib-only `run_experiment.py` 与 synthetic edge suite。定义 S0/S1/S2（每个相邻起点推进 4 周期，总推进 8），8 个 AN×literal-neuron strata 分别分析且不称统计独立；保持 `[-1,0,+1]`、同 animal 的跨 AN heldout、完整 donor/target repeats、精确分数与部分定义的核/路径。
- 固定三项 primary 对比、三项同目标 calibration anchors、mandatory source row-TV 与 target-query TV、constant-endpoint diagnostics、以及无源类别/正路径未定义状态规则。未增加 smoothing、回退、显著性/区间检验、pooled winner 或外部验证。
- 按 independent review 修复 `undefined_input_row`→`undefined_source_category` 的 status mapping；另有正质量路径进入未定义后继时保留 `undefined_path`。保留 undefined class-0 rows，不称完整三态 kernel 已识别。最终 producer input/code receipt 在 reviewed snapshot 下 metadata-only 生成，`input_receipt.json` SHA-256 `2dc685df3a8de56935821ebc71cceabf0ad046516313406c8ad169a562002876`。

## 授权的 smoke/full 执行与独立复核

- Smoke 在明确 `--phase smoke --go` 后运行：targets 1、15、17、23 的所有 AN/repeats，完整 donor pool；producer `SMOKE_COMPLETED`，80 fixed triples、76 unit slots、8 strata，requested 24 units 中 17 supported/7 unsupported，24 source folds computed。输出 `smoke_results.json` SHA-256 `e1289c2257c8fff0511a7d04e883c86e757e1463278ac791872855344add1321`。
- Independent smoke audit `INDEPENDENT_SMOKE_AUDIT_PASSED`：48/48 可比 old-pair rows 有相同 donor 与 target support，并复现 old K12/gap1 与 K02/gap5 的 exact kernel、direct probabilities、record Brier 与 unit loss。Audit JSON SHA-256 `d86f16fdc68ba4ba56dd2b034f000117608084a2e67f66c0511e85c2414b62af`；receipt SHA-256 `483d090a27b0b3360ad1168595ad49764386e519b28008d01405e9d4183baff2`。
- Director full GO 后运行 full：producer `FULL_COMPLETED`，65 supported/15 unsupported triples、62 supported/14 unsupported target units、76/76 computed source folds、8 separately analyzed strata。`results.json` SHA-256 `49a682cf6da42e1fef5b237f0ec64194d6064e6c85bb00037cb067929fc5072d`。
- Independent full audit `INDEPENDENT_FULL_AUDIT_PASSED`：152/152 old-pair parity rows donor+target support 完全相同，0 noncomparable/error；exact K12/gap1 与 K02/gap5、预测概率、record scores、unit losses 均一致，float tolerance abs/rel `1e-10`。Audit JSON SHA-256 `8689079e0ad47ecc6e1a3c93f5cca4eac1ce19317c7ba0eeebea16d58476431f`；receipt SHA-256 `4e1c4e75f65d060924f67787be2cb53a04d584bb7202a7ab519ed60943ee83e5`。这仅确认 computational parity/support，非独立科学复现。

## 结果记录与有界假设更新

- 新增 `RESULTS.zh-CN.md` 与本 `README.md`，记录 exact producer/audit output hashes、support/status、所有 primary paired Brier/target-TV 范围、calibration anchors、source row-TV 与 endpoint ceiling 域。
- Full strata 的 time-transport、stage-composition、late-square paired ΔBS 中位数方向不统一。AN0×BAGR early/late anchor median ΔBS（−0.2250/−0.1789）分别有 7/11、8/11 个配对单位为负，而非每个单位、也不能据此推断平均风险更低；自身阶段先验对比的较低分数不等于核可跨期搬运（h-time-transport ΔBS +0.7222、TV 0.5182）。较小 late-square TV/ΔBS（0.0640/−0.0245）不能取代早晚核间差异。AN1×BAGR h-ΔBS median 0 而 h-TV 0.6667，score tie 不等于行相同。AN1×ASEL 的 7/8 observed ceiling 上 K01K12 vs K02、K12² vs K02 均为零 TV/ΔBS，却有 h-TV 0.6667、h-ΔBS +0.8889，是 endpoint 退化的 homogeneity false positive。仅更新 finite-cohort estimated table/forecaster 的分层描述，不是形式的生理齐次拒绝；输入/测量、动物混合、有限估计仍为 rivals，受控系统也无需忽略输入后保持同一核。下一本地候选问题（未运行，需单独冻结 exploratory card）：仅用现有 processed triples，在 AN×neuron 与 whole-animal-heldout 下比较 `P(S2|S1,S0)` 对 `P(S2|S1)` 的共同 complete-support held-out Brier，询问固定最新 S1 后较早 S0 是否有增量预测价值；unseen S0,S1 pairs undefined，不 smoothing/fallback，额外条件估计风险需明示，不证明 intrinsic memory/causal F。无需新 Y/features/acquisition。带输入记录的独立受控数据仅是将来可选 external validation（如需 causal/control claims），不是本地下一步或前置条件。
- 沿用上游 processed-Y provenance 与旧审计收据；没有 fresh Y hash validation、raw Y/movie/image 读取、stationarity 检验、control-F identification、因果解释或全动力学充分性结论。`K02=K01K12` 在适当可观测 Markov 假设下仍只是必要非充分条件；homogeneity 与 stationarity 分开处理，`q0K01K12=q2=q0K02` 仍标为自动代数恒等式。