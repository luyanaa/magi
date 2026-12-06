# Toyoshima 状态充分性与上下文竞争

*状态：Gate 2 full execution、独立 numerical audit 与 stdout-only read-only replay 均已完成；结果及核验凭据见本目录报告/receipt。NEXT_CARD 所述 BH 仍未执行。*

---

## 研究范围

本 study 只用已配置的 processed float32 `Y[channel,frame]` 与对应 literal calcium ID 行，对预定义的 P/H/C/F 三周期 block map 做 retrospective held-out-animal 连续目标预测。它不读取 TB 级 YFP/CFP movies，不替代旧研究，也不裁定 latent-state 充分性、因果、online forecast 或“无 memory”。阅读顺序建议为 [`CARD.zh-CN.md`](CARD.zh-CN.md)（冻结研究卡）→ [`protocol.json`](protocol.json)/[`source_plan.json`](source_plan.json)（契约与 metadata geometry）→ [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)（已观察结果）→ [`NEXT_CARD.zh-CN.md`](NEXT_CARD.zh-CN.md)（未执行的竞争解释设计）。

`protocol.json.status` 是提取前写入的历史快照，不代表当前状态；当前执行证据以本目录的 run receipts、phase results 与 independent audit receipts 为准。冻结的 CARD/protocol/source plan 和科学代码不得随结果报告修改。

## 关键文件

| 文件 | 用途 |
|---|---|
| `CARD.zh-CN.md` | Gate 1 闭合的科学问题、固定模型/支持/解释边界 |
| `protocol.json` | 数值、分层权重、拟合/评分和输出契约 |
| `source_plan.json` | 20 条真实 configured record 的 literal 行、预期重复、cycle/frame 支持与输入 hash |
| `runner.py`, `state_core.py` | package-mode producer 与纯数学核心 |
| `result_schema.json` | 固定结果 schema |
| `test_state_sufficiency.py` | synthetic-only 单元与 API 消费路径回归 |
| `run_receipt_revision_2.json` | 当前 producer code-bound metadata receipt；40 项输入身份 |
| `smoke_results.json`, `results.json` | create-only smoke/full 输出 |
| `audit/` | 独立 adapter、参考重建及 create-only audit receipts/失败证据 |
| `RESULTS.zh-CN.md` | 实际全队列结果、数值核对与 claim ceiling |
| `NEXT_CARD.zh-CN.md` | 面向后续工作的未执行 2×2 H/P ablation 卡 |

## 当前 pins 与 create-only 记录

| Artifact | SHA-256 | 说明 |
|---|---|---|
| `run_receipt_revision_2.json` | `726bd6b2f1f86b4fe5cb405cff70d6baeb398e5097d4a882bf6500f486b20448` | 当前 code-bound metadata freeze：20 个 processed signal + 20 个 literal label identities |
| `results.json` | `3b26f37b2339d2a61b649b100314f009266b3a8489d174deb0f2bdbe0d092253` | 全 17 target animals 的 full-phase result |
| `audit/full_independent_receipt.json` | `2f1c4146b3d9c7eee9f31e246eb79d7e282e56fcc6f5ab996fc4275b70d4f90c` | `INDEPENDENT_NUMERICAL_MATCH`；0 mismatches；860/260/80/76/76/8 固定 rows；float64 abs/rel `1e−10` |
| `smoke_results.json` | `808352e5aa3a3799c3398637c6aad5a3bc007025566bd6cc0fe428b3fdc2f863` | 获单独授权的 smoke output |
| `audit/smoke_independent_receipt.json` | `ef9547587de07a0b405657230ced90d13ffa02bd0baa677bbffa1b12f3d3b325` | smoke 独立核验通过；membership/status/numeric 差异 0 |
| `smoke_failure_evidence.json` | `ea6bedbe75ca1ae3ab7a5a71018090e10da654c55d1a8ae396aca36f20019416` | 首次 smoke 的 `KeyError: 'record_id'`；保留原失败命令/trace |
| `audit/smoke_independent_failure.json` | `91a5884d8d9f8d8457381e7518ff5a336e26599a39f05170539914df4bfdda56` | 首次独立 smoke audit 的 8 项 whole-unit-range mismatch；保留原失败证据 |
| `run_receipt.json` | `a15fed10ebab599bcff92fa55db606893d98cf6a1b715c9b98c772673fe47fbd` | 首版 receipt；为失败记录保留，不覆盖 |

与运行相关的最终 pins：`runner.py` `7f6dd9254c283ca840445116bf08124d77fb56fbb4b3210165c234c7ef868a3a`；`state_core.py` `892274332729801a439d23d368ec9eff921a8f0d3724db855bcdecdd685ddb4a`；`result_schema.json` `1b0eb2b06053756051c43cb566c745b4b3761aa71d1429ab4f5125c2b23370f3`；`test_state_sufficiency.py` `a15a08289bde567d27d14ed1943c925b6445fb023dba3087a651199d261d183f`；CARD `f7b96d1ba6f21eae412f81ed171f2beca493e02e02df951b2ccf2b7f10ba9a6d`；protocol `d026ab4f8ebd4936ff1031d59c8661d62811d7b75dc4af3c5d3db32c548f8917`；source plan `9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe`。

首个 producer 错误来自 target weighting 误从 feature-only episode dict 读取 record metadata；修复仅改为 canonical slot metadata，另将 code-bound receipt 指向 revision 2。首个 range audit mismatch 来自独立 reference 对不完整 target unit 的 range 定义；审计侧现仅在全部 expected target data 完整时报告 whole-unit range。该范围规则不是 model-estimability gate，不抹除 partial/unsupported blocks；此澄清只修改 independent reference，不修改 producer、输入或科学 score/mask。两个失败 artifact 都仍保留。

## Package CLI 与单线程环境

以下命令应从仓库根目录通过 package module `-m` 运行，并使用这些 bytecode/thread 环境；已记录的 Python/NumPy 为 `3.11.17` / `2.4.6`：

```sh
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
```

CLI 入口形式如下：

```sh
.venv/bin/python -B -m experiments.toyoshima_state_sufficiency.runner --freeze-inputs --reviewed
.venv/bin/python -B -m experiments.toyoshima_state_sufficiency.runner --phase smoke --go
.venv/bin/python -B -m experiments.toyoshima_state_sufficiency.runner --phase full --go
.venv/bin/python -B -m unittest experiments.toyoshima_state_sufficiency.test_state_sufficiency -v
```

这些 phase/freeze 写入均为 **create-only**；当前同名 receipt 与 smoke/full 结果已经存在，不能删除或覆盖，也不能在本工作目录重跑来替代复现。上面的命令记录当前 package interface 与当时经 Main 分别授权的执行入口，不构成新的读取/运行授权。曾记录的 synthetic suite 10 tests 在删除一条只固定内部 dict shape 的 incidental assertion 之前；最终 test pin 是上表中的 SHA，本轮没有为这项文档工作重跑测试。

如在得到相应复核授权后要独立审计已存在 full artifact，推荐不带 `--receipt` 的 stdout-only 命令：

```sh
.venv/bin/python -B -m experiments.toyoshima_state_sufficiency.audit.audit_cli \
  --phase full --go \
  --result experiments/toyoshima_state_sufficiency/results.json \
  --expected-input-sha 726bd6b2f1f86b4fe5cb405cff70d6baeb398e5097d4a882bf6500f486b20448
```

该命令已由 Audit 从仓库根目录按上述五个环境变量均为 `1`、使用 `.venv/bin/python -B` 执行，且未传 `--receipt`。stdout 报告 `INDEPENDENT_NUMERICAL_MATCH`（phase `full`，0 mismatches，numeric abs/rel `1e−10`）；检查 block/episode/record/source-fold/unit/stratum rows 为 `860/260/80/76/76/8`，49 个依赖文件均 hash 匹配且无 missing/mismatch，producer result SHA 为 `3b26f37b2339d2a61b649b100314f009266b3a8489d174deb0f2bdbe0d092253`。本次只读 audit 没有写入或覆盖 audit receipt。此为获准的独立 audit replay，不是 producer 重跑；不应删除或覆盖任何 create-only artifact。

## 结果与后续状态

全队列状态分母、八个 stratum 的 primary/secondary 表、一次性 unit-loss 代数核对、审计与解释限制详见 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。Full independent receipt 与 stdout-only replay 均通过；[`NEXT_CARD.zh-CN.md`](NEXT_CARD.zh-CN.md) 是明确未执行、非盲法预注册的后续设计，不授予新模型/新 feature 运行许可。

## 实施与文档变更记录

1. Runner 最小修复：target weight 的 `record_id` 改从 canonical episode metadata 读取，并改用 code-bound receipt revision 2；不改变模型、窗口、score 或 mask。
2. Range 审计定义澄清：independent reference 仅在全部 expected target data 完整时报告 whole-unit ranges；它不是 model-estimability gate，partial/unsupported blocks 保留；不修改 producer 或科学契约。
3. Stage 3 结果/复现文档完成；existing unit losses 的 `L_B3−L_B1=Δ_P+Δ_H` 代数已核对。`NEXT_CARD` 仅提出 current+H/no-P 的 BH 2×2 ablation，明确尚未实现或执行。
