# 变更记录

## 冻结实验实现

- 在 `experiments/toyoshima_invariant_direction/` 建立独立 runnable CLI、protocol、result schema 与 synthetic tests，严格执行 historical `NEXT_CARD.zh-CN.md` 的 exact rational 三周期方向符号定义、literal neuron IDs、gaps 1/5、16 个 strata、animal-held-out folds、完整 repeats 与固定分母权重。
- 保持三周期均值的 exact rational `U`、精确零判定、`[-1,0,1]` 类别顺序、restricted source joint mass 条件化、逐 record 先评分后按 repeat 平均、同一完整 target-unit mask 的配对 delta。没有加入新模型、特征、平滑/回退、 pooled score、显著性检验或置信区间。

## 预提取来源身份修复

- 独立审阅指出原收据内部哈希自洽并不够：顶层 source-manifest/window-plan 声明与每条 record 的 signal/label 哈希必须对回当前 protocol-pinned source manifest。修复后的 receipt checks 也约束记录顺序、animal/AN、literal labels、NPY headers、geometry、固定分母，以及当前 code/test/protocol/schema/RUN_CARD/card 的准确 `frozen_files` 快照。
- 原始 `source_identity_receipt.json` 以字节不变的 SHA-256 `22bc2b786097f6cd8de85310eef424bbe300d5dbd96b35efbd1e9071dfab8ef7` 重命名保存在 `source_identity_receipt.pre_review.json`；随后通过既有 `--phase freeze` metadata-only 路径新建 canonical `source_identity_receipt.json`，SHA-256 `ee5830611162022366c814e9a1d6fad0f4d2832f6610b5c1314e1104d8af69f0`。不接受旧代码 hash 的兼容路径；protocol、schema、数学定义及历史设计卡保持原样。
- 新增 source receipt provenance/code snapshot mismatch 回归，以及不等重复数的 restricted joint-mass adversarial fixture（正确条件概率为 `1/5`，不是 past-class 内重等权动物所得 `1/2`）。两项针对性测试通过；全部本地 suite **9/9 通过**。

## 已授权执行与独立重建

- Director 授权的 smoke 输出 `smoke_results.json`，状态 `SMOKE_COMPLETED`；范围是 animals 1、15、17、23 的全部 AN units/repeats 和完整 donor pool。这是 partial smoke，不按分数提前停止。
- Director 后续授权的 full 输出 `results.json`，状态 `FULL_COMPLETED`；覆盖冻结 cohort 全部 17 animals、19 animal×AN units、16 strata。固定分母 AN0 `n=11`、AN1 `n=8`；160 feature rows 中 130 `ok`、30 `missing_label`；152 source folds、160 target record-score rows（130 supported/non-null U-sign cases，30 missing-label null-status rows）、152 animal-stratum rows，其中 124 scored、28 unsupported expected repeats。
- 综合审计收据 `audit/independent_audit_receipt.json` 状态 `INDEPENDENT_SMOKE_AND_FULL_AUDITS_PASSED`，SHA-256 `3e9770ebf9c4758b28266775f541e3675ace226260f1e54286ea0058892219da`；exact rational/integer/status/sign 比较通过，浮点字段按绝对/相对容差 `1e-10`。160 行 exact U/sign comparisons 中 30 行是 null missing-label status，不是非空 U 计算；130 个 supported feature cases 才有实际非空 U/sign。
- Auditor 的 smoke 命令使用 `audit/independent_audit.py --phase smoke --go`，full 命令使用 `--phase full --full-go`；producer CLI full 命令仍为 `run_experiment.py --phase full --go`。独立审计分别为 smoke/full `PASSED`，并绑定最终 canonical receipt。

## 明确未做

未读取新 acquisition/raw movies，未物化或触碰旧 E5 数据，未改变 code/schema/protocol/tests 以适配结果，未把新 Brier 与历史 mean-MSE 作比较。也未做 triple counts、时间转移拟合或 `K8` 与 `K4²` closure test；这些不是本次 frozen predictor 的结果。
