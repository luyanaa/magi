# Toyoshima 独立复现：执行摘要

_冻结 protocol 的 record 4 / animal 4 单次 Card A 重分析。_

---

## ✅ 结论

Card A 技术执行完成：`record4_cardA_20261112` 状态 `complete`、`target_evaluation=true`、wrapper exit `0`。history ARX 相对 phase-only 在 7/7 留出周期的 NLL 与 energy 均较好，但相对更强的 current+phase 在 7/7 周期两项均较差；current+phase 的 90% 联合覆盖仅 `65.74% / 62.43%`。自由滚动结果折间混合且每折只有 2/5 个匹配起点。技术 release 与独立数值重放均不构成统一科学 PASS。

## 🔧 实际命令

以下为已执行命令；run-id 与输出目录 exclusive，**不要重新运行**。

```bash
./.venv/bin/python experiments/toyoshima_independent_replication_round/independent_replication.py run-card-a --run-id record4_cardA_20261112 --preflight experiments/toyoshima_independent_replication_round/preflight_record4.json --gate-protocol-sha dc68ad31d080115ed2f8dba9ac6e33ca237d00559411cb01213e25b262b2fdf9 --gate-source-sha 84f8bf21ea2cf81a02a74dee10dc5a0b3a719eea8a2c49685ba2155116fd1b42 --gate-preflight-sha c0015ce0b3b716245a77ec8105410a0189ec43b75131493072063c51a47707c7
```

## 📦 不可变产物

- 详尽内部结果、单位、边界、有限独立重放范围与 SHA：[`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)
- Card A 收据：[`runs/record4_cardA_20261112/card_A.json`](runs/record4_cardA_20261112/card_A.json)，SHA-256 `a19e945ba226b4fdaaea8098d89d8397ced3ce76cb6449fc881af54db4eab3b7`
- 冻结模型：[`frozen_models.json`](runs/record4_cardA_20261112/frozen_models.json)、[`frozen_models.npz`](runs/record4_cardA_20261112/frozen_models.npz)
- 执行 argv、UTC 时间、runtime、stdout/stderr、exit：[`execution_logs/record4_cardA_20261112/`](execution_logs/record4_cardA_20261112/)
- 父级 exact-triple 技术 release：[`parent_release.json`](parent_release.json)
- 独立数值重放范围：[`review/INDEPENDENT_REPLAY_REVIEW.zh-CN.md`](review/INDEPENDENT_REPLAY_REVIEW.zh-CN.md)。独立核验覆盖一步 NLL/energy/joint coverage/周期配对；CRPS/PIT、free-rollout 数值、q₂ 数值与 stability 未独立复算。

## ⚠️ 范围

本轮 n=1 物理动物；周期不是独立复制。先前 exposure 未知，上游 whole-trace 处理时间支持未知；结论仅为 retrospective processed-signal 比较。唯一未运行的 `H_long` 提案见结果报告；本轮没有执行后续模型。
