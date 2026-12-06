# Toyoshima support-stability — study README

_固定 B0/B1/BH/BQ 结果上的 post-hoc 支持稳定性诊断；status、运行 surface、证据绑定与修订记录。_

---

## 📋 状态

| 项 | 状态 |
|---|---|
| Phase 1 | metadata/字段/输入 SHA 核查完成 |
| Phase 2 | producer 实现 + controlled proof 完成；15/15 producer tests 实际通过 |
| Real full | 一次 `--write` 实际执行，exit 0，create-only |
| Independent audit | Good 完成独立数值/定义审阅，实际 audit exit 0 MATCHED；7/7 audit tests |
| Gate3 | 默认 readonly 一次 exit 0 `VERIFIED`，前后 13 个文件 hash 不变；最终措辞/复现 review 由 Parent 承担 |
| Docs | 本 README 与 `RESULTS.zh-CN.md` |
| Claim review | Parent 实际 read review 后，执行会话机械写入 `audit/claim_review_receipt.json`；Good 仅完成独立数值/定义审阅 |

技术核对与 MATCHED 不是科学验收；本轮不产生 p-value、CI、bootstrap、pooled score、global winner、threshold 或自动 pattern flag。

## 🔐 输入与固定 hash

| 角色 | 路径 | SHA-256 |
|---|---|---|
| 源结果（唯一 runtime） | `experiments/toyoshima_current_quadratic/results.json` | `354ac5d9562314dfa7f29e1f2a9be3877b3a65b8bf635eeb9b8f71dd026d5762` |
| 源 producer receipt | `experiments/toyoshima_current_quadratic/run_receipt.json` | `55bec2cfc3a305d2a6f6a9bc4a7f3c9fd1624069b4feae5d5ba7ad284d719556` |
| 源 numeric audit | `experiments/toyoshima_current_quadratic/audit/numerical_run_receipt.json` | `4d0043654788fe2b4c10576edefa85e08f3b2264b1b90e0d0804a745e91bbe39` |
| 源 claim review | `experiments/toyoshima_current_quadratic/audit/claim_review_receipt.json` | `4bb00ffbe4c4e173bd9be5788a6abca1b7e70528bb87d0e39f52262edde2fade` |
| 科学 Card | `CARD.zh-CN.md` | `02ea264cd3ee1c49d6939b2a94c124f5b9f0801a2057a482e2ab75657640c778` |
| 科学 protocol | `protocol.json` | `669fa4f46189fc4df00201e5d36e0c2b8ea4e1565ef245f1b463b4f27b3f1f74` |
| runtime manifest | `input_plan.json` | `47576e1c89efb79390509297800ace5e72d7c935c1f5f0f973293ec5346b0bd4` |

`input_plan.json` 由冻结 protocol 反向 pin；本 README 不重写这些 hash。

## ⚙️ 运行 surface

真实 full 只执行一次：

```bash
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m experiments.toyoshima_support_stability.support_stability --write
```

默认模式（无 flags）只读复现既有结果，不写文件：

```bash
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m experiments.toyoshima_support_stability.support_stability
```

CLI 在写前检查输出冲突并 create-only；不存在 `--phase smoke|full`。完整 invocation、环境、时间与实际 stdout/stderr 由外部 evidence 记录，不由 module receipt 冒充。

## 📦 输出与证据

| 文件 | SHA-256 | 说明 |
|---|---|---|
| `results.json` | `4f9ce9932ff74f619c33334ff8cefa3ab3242d85d3ba713ae40cc7847bbac736` | producer 真实结果，392,516 bytes |
| `run_receipt.json` | `e8320165e07db787a9e72faae825f855422680e7777658b8720f97d5aba66a48` | producer receipt，pins + code hash + output hash |
| `evidence/real_full_run_evidence.json` | — | 完整 command/env/cwd/exit/time/stdout/stderr/byte hashes |
| `evidence/readonly_reproduction.json` | — | Gate3 默认只读复现与前/后 hash 不变证据 |
| `evidence/controlled_cli_evidence.json` | — | pre-correction controlled 历史，已 superseded |
| `evidence/controlled_cli_evidence_v2.json` | — | 修正后 controlled proof |
| `audit/real_independent_reference.json` | `a26cad0787aa13fb3f15c63fe518be6c629679ffdf3c97104ec9d53ec84cfe26` | 独立 reference 输出 |
| `audit/real_reconciliation_receipt.json` | `7eb6c428b451e103f37fd1d7e30600cdee4914cbb5fd04f2e74d168e47e35352` | 独立 audit receipt |
| `audit/support_stability_reference.py` | `3f9c8feaa6d310c158f301fe9b259eea4e8165583f899d60c74bf3225610da72` | 独立实现 |
| `audit/test_support_stability_reference.py` | `113b188afc74f28ccaf224d1c5c3a62458f6017b78b16424e872a6559f5798a9` | 独立 tests，7/7 |

结果定位：完整 76 unit 与 8 stratum 数值在 [`results.json`](results.json)；逐 unit 四模型 loss、contrasts、风险与 `episode_risk_rows`/`source_interval_rows` 也在其中。摘要与解释边界见 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。输入结构盘点见 [`metadata_inventory.json`](metadata_inventory.json)。独立技术核对见 [`audit/real_reconciliation_receipt.json`](audit/real_reconciliation_receipt.json)，最终 claim review 见 [`audit/claim_review_receipt.json`](audit/claim_review_receipt.json)。

## 🧾 过程与修订记录

| 阶段 | 实际发生 |
|---|---|
| Controlled v1 | 小 fixture 发现 AN/C 标注与 source donor 权重不 coherent；在真实运行前修复，v1 保留为历史 |
| Controlled v2 | 修正 AN、C=0.5、完整 per-donor source 权重、去除未消费 model null 字段；实际 CLI proof 通过 |
| Producer correction | `unit_risks` 行补回 `losses`（unsupported 为 null）；receipt 将 module argv 与完整 invocation 区分 |
| Tests | 删除 tautology、length-only、receipt forwarding、stdout 字面断言；加入 tamper 与真实 null-risk association 边界。15/15 producer 实际通过，Gate3 未重跑 |
| Real full | pins 全匹配且 outputs 不存在后执行一次 `--write`，exit 0 |
| Audit | Good 完成独立算法与 receipt；入口 binding bug 在 real audit 前以小型 whole-consumer 控件修复；actual audit exit 0 MATCHED。最终 docs/复现 review 改由 Parent 承担；这不是新的独立 replication |
| Gate3 | 默认只读一次，exit 0 `VERIFIED`；13 个 tracked hash 前后一致；Parent review 通过，执行会话仅按 Parent 实际 read 的证据写绑定 receipt |

本轮独立 reference 核对 pinned source 的 nested weights 及整动物/同 AN-neuron source membership；producer 本身不是通用完整 validator。source/Card/protocol 未改。

## ⚠️ 边界与限制

- 本分析条件于既有 scored/common domain 与 eligible source；此前 eligibility/预处理使用 P/H/C/F 完整支持，因此不是原始 cohort 的 outcome-blind 样本选择。
- `E_out` 是一维、同 sign 的经验 source 区间越界质量；`E_out=0` 不等于 sufficient density 或 no shift。
- 存储 leverage 是设计几何诊断，不是 prediction variance、误差概率或 CI。
- fixed-fit LOO 只省略 held-out 评分贡献；其他 target 的 fit 仍可把该动物用作 source，它不是 source-deletion 参数稳定性，也不是新 CV。
- 未测 physical clock/input；filter/fill/QC、temporal support、edge handling 与 float32 quantization 未在本轮重新核验。
- 仅是 conditioned processed-observation 的 retrospective 诊断；本轮关联不提供 memory、Markov、control、causal 或 online 识别。
- 无新数据 replication；旧 cohort 与 raw MSE 已暴露，本文件不重复旧 BQ raw MSE。
- `evidence/real_full_run_evidence.json` 的 `output_mtime` 由未指定 TZ 的 `stat -t` 加字面 `Z` 生成，不是 authoritative UTC，不用于 UTC 时序或物理 clock 推断；readonly 新证据使用明确 UTC。
- 技术 PASS/MATCHED 不构成科学验收或模型选择。

## 🧪 测试

- Producer：`python -B -m unittest -v experiments.toyoshima_support_stability.test_support_stability_behavior`，15/15 实际执行通过（本次未重跑）。
- Independent audit：7/7 实际执行通过（本次未重跑）。
- Code：`support_stability.py` `1b8a26604b6490553834cc86d5946bdcbd0a76a5801f9a7ceb42e6a2f3f04223`；producer tests `7fd08c49acce80f5dc76a4794c4577ac35dd324c2520b0bfbe2e12c05463dae7`。
