# Toyoshima current quadratic (BQ) — README

**当前状态：真实 smoke 与 full 已执行；独立 Fraction/QR 重算对 full/smoke 均为 `PASS`、`0 mismatch`；只读复现已实际执行一次。** 这是数值/技术核对，不是统一科学验收，也没有 p/CI/global winner、自动 accept/reject 或第三方人工审计。科学合同 CARD/protocol/input_plan 保持冻结，不因 runtime 状态追改；claim review receipt 路径为 `audit/claim_review_receipt.json`，将绑定最终 docs。

## 研究范围

在继承的 `B0/B1/BH` 基础上，只新增一个固定 current-only 二次模型：

`BQ = onehot(s_C) + ψ_C + ψ_C²`

`ψ_C²` 是冻结 block-row `ψ_C` 的一次 binary64 自乘，是 `ψ_C` 的确定性函数；因此 `sigma(s_C, ψ_C, ψ_C²) = sigma(s_C, ψ_C)`，不引入新的观测信息。两者均为 full-rank、unregularized WLS 且 p=4，因此 training hat-matrix trace/rank 各为 4；相同 p 只匹配参数维数，不保证相同 source-design geometry、leverage/extrapolation 风险或 held-out estimator variance。本轮不读原始 `.npy`、YFP/CFP movies、pixels 或 calcium label 值；所有状态来自冻结 snapshot 的 block rows/canonical episode metadata/`block_refs`。

## 文件与冻结 pins

| 角色 | 路径 | SHA-256 |
|---|---|---|
| 科学合同 CARD | `CARD.zh-CN.md` | `3e9f7d075d25d45ef50ddead6eef1f0d897ac2c325edd2318c7c20af31cb1136` |
| 输入合同 | `input_plan.json` | `54dd07426b86a31b7cbaf826bfff8ee2f9c8159373a14bb4657ab588983e85e1` |
| 科学 protocol | `protocol.json` | `6eaf0f19b9c99af301f329d967100bdc8782d1497cfcab357bfb130bb85c69c1` |
| Full results | `results.json` | `354ac5d9562314dfa7f29e1f2a9be3877b3a65b8bf635eeb9b8f71dd026d5762` |
| Full receipt | `run_receipt.json` | `55bec2cfc3a305d2a6f6a9bc4a7f3c9fd1624069b4feae5d5ba7ad284d719556` |
| Smoke results | `smoke_results.json` | `3cdbc35188b576795d210a68a884b5d09f67e2f2aad320ddc245fe17b5bb0553` |
| Smoke receipt | `smoke_receipt.json` | `64f8a3505553cdaf39fe911d024e022ab8f30ca19f3e82e8729fa90ec97895f0` |
| 独立数值 receipt | `audit/numerical_run_receipt.json` | `4d0043654788fe2b4c10576edefa85e08f3b2264b1b90e0d0804a745e91bbe39` |
| Full 独立重算 | `audit/full_reconciliation.json` | `3cd5953728d028687bbe5efcb0f708e22acd5c3649b5c5cb7c52022f95934cdb` |
| Smoke 独立重算 | `audit/smoke_reconciliation.json` | `3ffb5cce4556435893ae82ec538105ac78e124d5c2276f8a893568a87d9834d7` |
| 执行时 code pins | `execution_code_pins.json` | `3235a9f8fab246b9e040e173b32780c6d83fc757b540bfded59833d01cc4bcd3` |
| 当前 active code pins | `code_pins.json` | `23f17e296d6756bf7124a5f0879a53a08271181d46b57aa11562bb73c5e821e3` |

当前 producer core/runner/schema 与真实 receipt 绑定的执行 pins 一致：core `b747c8f3cf400aded509113a1d1efec90d56f6f6bb21c3f484aecc134b8f724a`；runner `04d949481b03beff2a7bc2adc3b424e3ca264b07a5ea56eed09ae1a53a85fe8f`；schema `66485a7c8b548e02acfd125966542145bf636b4f0dd7e12d8b20698b9c4ecafa`。真实执行后仅 synthetic fixture/test 与 active pins 更新；科学合同、core、runner、schema、真实 outputs/receipts 均未改动。

## 实际执行记录

真实 full：860 block / 260 episode / 76 fold / 80 record / 76 unit / 8 stratum；76 requested，**62 scored + 14 unsupported_target_unit**；folds 76/76 `fits_estimable`；BQ 76/76 `full_rank`、rank 4、p 4、K 2；计分 episodes 207/260，records 64/80；common domain 62/76 且旧/新 scored ID 集合逐 ID 相同；canonical-vs-helper prediction discrepancy 0。Full BQ 实际列序为 `onehot_s_C=-1, onehot_s_C=+1, psi_C, psi_C_squared`。

真实 smoke：24 requested（17 scored + 7 unsupported）、52 `not_requested_smoke`；folds 24 `fits_estimable` + 52 `not_requested_smoke`。

独立 QR 重算由 `BQIndependentReview` 完成；只读 replay 由 Fast execution session 执行，`BQIndependentReview` 复核了 replay 证据。durable 输出为 `audit/full_reconciliation.json`；saved report 为 `PASS`、`0 mismatch`。

命令（create-only；**不要**重跑覆盖已存在输出）：

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m experiments.toyoshima_current_quadratic.runner --phase smoke
```

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m experiments.toyoshima_current_quadratic.runner --phase full
```

只读复现（实际执行一次，未覆盖任何 artifact）：

```bash
/usr/bin/time -p env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv/bin/python -B -m experiments.toyoshima_current_quadratic.audit.bq_reconcile \
  --manifest experiments/toyoshima_current_quadratic/input_plan.json \
  --results experiments/toyoshima_current_quadratic/results.json
```

实际：exit 0，`PASS`，`0 mismatch`，real 0.37s / user 0.21s / sys 0.04s；checked `document=14, identity=67, snapshot=30980, unit=1218, fold=16605, fit=6992, episode=11132, record=1184, stratum=440`；domain 62 old = 62 new。命令只写 stdout，不写文件；`results.json`/`run_receipt.json` 在运行前后显式哈希相同。其余五个 producer/audit artifact 的当前 SHA 与 Gate2/audit 记录逐一相同，命令未写任何文件：

| Artifact | SHA-256（运行前后一致） |
|---|---|
| `results.json` | `354ac5d9562314dfa7f29e1f2a9be3877b3a65b8bf635eeb9b8f71dd026d5762` |
| `run_receipt.json` | `55bec2cfc3a305d2a6f6a9bc4a7f3c9fd1624069b4feae5d5ba7ad284d719556` |
| `smoke_results.json` | `3cdbc35188b576795d210a68a884b5d09f67e2f2aad320ddc245fe17b5bb0553` |
| `smoke_receipt.json` | `64f8a3505553cdaf39fe911d024e022ab8f30ca19f3e82e8729fa90ec97895f0` |
| `audit/numerical_run_receipt.json` | `4d0043654788fe2b4c10576edefa85e08f3b2264b1b90e0d0804a745e91bbe39` |
| `audit/full_reconciliation.json` | `3cd5953728d028687bbe5efcb0f708e22acd5c3649b5c5cb7c52022f95934cdb` |
| `audit/smoke_reconciliation.json` | `3ffb5cce4556435893ae82ec538105ac78e124d5c2276f8a893568a87d9834d7` |

Synthetic 回归（不读真实 snapshot 数值、不拟合真实 BQ）：

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m unittest -v experiments.toyoshima_current_quadratic.test_current_quadratic_snapshot_e2e
```

最近一次为 5 tests OK。Controlled fixture 的继承 B0/B1/BH 事实由 `state_core` generic WLS 在精确 source rows/weights 上生成；BQ 手算 oracle 与 rank-3/BH-rank-4 反例保留。真实执行后的 fixture 修复不改变任何真实输出或科学合同。

## 变更记录

1. **Gate1 合同冻结**：CARD `3e9f…`、input_plan `54dd…`、protocol `6eaf…`；旧 experiments 全部只读。
2. **Gate2 实现 + synthetic**：core/runner/schema/fixture/test/code pins；synthetic smoke/full 通过后才允许真实执行。
3. **真实 smoke + full（pre-HOLD GO）**：create-only 写出真实 outputs/receipts；随后 Parent 发 HOLD，真实数据不再重跑/覆盖/删除。
4. **Post-run synthetic 修复**：初始运行前的 synthetic fixture 中，继承 B0/B1/BH facts 是硬编码且不满足 coherent source eligibility 的，**不能**作为有效 legacy-fact 证据；真实执行后才把 fixture/test 改为用 generic WLS + nested aggregation 生成继承事实。repaired coherent proof 并非先于真实执行存在。core/runner/schema/science/real outputs 不变；执行 pins 与 active pins 分离保存。
5. **Gate3 docs + 只读复现**：本文与 `RESULTS.zh-CN.md`；只读 audit CLI 运行一次并记录；claim review receipt 路径为 `audit/claim_review_receipt.json`，将绑定最终 docs。

## 边界

- 本 cohort、`ψ` 特征与旧 BH 结果均已暴露；不是 blind preregistration，也无新 replication。
- 所有方向均为指定 common domain 上的 finite-OLS held-out MSE 描述；不识别 memory、Markov closure、Bayes conditional information、latent state、控制律、因果或 online forecast。
- `ψ_C²` 不增加观测信息。相同 p 只匹配参数维数；source design geometry、leverage/extrapolation risk 与 held-out estimator variance 不保证相同；full-rank unregularized WLS 的 training trace/rank 在两者均为 4（见“研究范围”）。未知 input/clock/filter/fill/QC 与 float32 quantization 仍限制辨识。
- 全 8 stratum 必须一起报告；无 pooled score、global winner、p/CI/equivalence/non-inferiority 或统一科学验收。
- `audit/` 由 `BQIndependentReview` 独占；本 worker 不写 audit。没有第三方人工审计。
- 下一候选只保留固定四模型的 per-animal / per-stratum / source-support / extrapolation 风险解释；不在本轮建议新的 cohort replication 或新增 basis。
