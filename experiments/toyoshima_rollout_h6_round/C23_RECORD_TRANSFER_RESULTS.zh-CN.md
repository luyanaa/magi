# C23 记录级迁移探索结果

_正式 C23 回顾性跨记录可行性运行；结果限于记录级描述，不构成跨动物确认。_

---

## 📋 结论与执行范围

C23 正式运行完成，状态为 `complete_retrospective_cross_recording_feasibility`。主比较为 `SourceSharedIso − ScalarPulse`；W24 的记录等权平均 `ΔES` 为 `−0.017484`，但该结果不能称为未见动物迁移：`record_id` 不等于动物身份，26 条 C22 固定名单中只有 22 条通过前缀元数据门，且前缀来自事后事件日志、并非已验证的无光记录。

- 预检 roster 固定为 C22 的 26 个 `record_id`；短于 `4H` 的 4 条记录 `0, 7, 37, 41` 按既定规则排除。其余 22 条均完成计分。可用日志前缀为 `40–120` 帧，中位数 `51.5` 帧。
- 每折严格使用另外 21 条记录作来源；外层目标记录从来源 AR、脉冲头、嵌套验证拟合及来源校准协方差中排除。目标前缀只用于该记录自己的 chart，不作为目标 AR/协方差重拟合预算。
- 事件时表是事后日志，没有计划签发时间；没有实际发光/硬件触发与 calcium 帧时钟溯源。因此记录级日志前缀不等同于真正无刺激前缀，也不能据此作刺激因果或生理传播结论。
- 估计单位是记录而非独立动物；下列统计均为每条记录先在事件内等权汇总，再在记录间配对汇总。未计算 `p` 值或置信区间，不作动物层面的确认或等效性声明。

## 📊 主比较与概率次要结果

`Δ` 均定义为 `SourceSharedIso − ScalarPulse`；负的 ES、NLL 或 9D SSE 差有利于 `SourceSharedIso`。覆盖率按 `ScalarPulse → SourceSharedIso` 列出，边际与九维联合覆盖分开报告。

| 窗口 | 支持 | ΔES：均值 / 中位数；胜数 | ΔNLL | Δ9D SSE | 边际 90% 覆盖 | 联合 90% 覆盖 |
|---|---:|---:|---:|---:|---:|---:|
| W24 | 22 条记录 / 657 事件 | `−0.017484 / −0.015434`; 14/22 | `−0.060846`; 16/22 | `−0.180367`; 14/22 | `0.927026 → 0.930822` | `0.849718 → 0.850190` |
| W46 | 22 条记录 / 657 事件 | `−0.005955 / −0.000371`; 11/22 | `−0.033154` | `−0.076234` | `0.955650 → 0.955444` | `0.889205 → 0.889205` |

W24 每记录相对 ES 差的均值 / 中位数分别为 `−0.85577%` / `−1.52830%`。W24 每记录 `|joint90 − 0.90|` 差的均值为 `−0.005705`；W46 两臂的联合覆盖相同。以上均为描述性配对汇总，不能将 657 个事件当作独立样本。

## 🔍 匹配、标签预算与 NoSelf 对照

以下比较同样先作事件等权记录汇总；matched 支持使用正式结果中的 `.matched_common_support`，每个窗口均为 22 条记录、493 个共同事件。

| 对照 | 窗口与共同支持 | ΔES 均值 / 中位数 | 记录方向摘要 |
|---|---|---:|---:|
| `SourceSharedIso − TargetDirectionMatchedShuffle` | W24，22 / 493 | `−0.024158 / −0.011423` | 15/22 有利于 `SourceSharedIso` |
| `SourceSharedIso − TargetDirectionMatchedShuffle` | W46，22 / 493 | `−0.018349` | 16/22 有利于 `SourceSharedIso` |
| `TargetDirectionMatchedShuffle − ScalarPulse` | W24，22 / 493 | `+0.002578` | 描述性匹配负对照 |

等预算 `+8` 副臂使用每窗 22 条记录、657 个事件。W24 `SourceShared+8 − ScalarPulse+8` 为 `−0.018736`（中位数 `−0.010584`，13/22）；`SourceShared+8 − SourceSharedIso` 为 `+0.007720`（中位数 `−0.017985`）。W46 两个差值依次为 `−0.006945` 和 `+0.012343`。这些记录级差异方向不一致，不支持“加 8 个标签可稳定提升”的结论。

`TargetTrained` 仅作为早期标签预算背景比较，每条记录使用 12–22 个标签；相对 `SourceSharedIso` 的 ES 差在 W24 为 `+0.017475`（中位数 `−0.013085`，12/22），W46 为 `+0.027783`（10/22）。它不是零样本迁移证据；报告不把留出标签预算解释成目标 AR/协方差重建。

W24 NoSelf 同支持为 22 条记录、657 个事件。未删除目标通道的同支持 component MSE 差为 `−0.020041`（中位数 `−0.013756`，14/22）；经 C22 固定 decoder 删除目标后的差为 `+0.003389`（中位数 `−0.000646`，13/22）。排靶后没有稳定保留收益。该算子是 C22 的固定最小范数 decoder，不是独立机制识别；结果不证明网络传播。

## ⚙️ 结构诊断与解释边界

来源 Gram 的报告秩为 `ScalarPulse 12/24`、`SourceSharedIso 6/12`；相应条件数为 `null`，反映秩亏，不能读作无结果，也不能宣称完整滞后核可识别。各折 `ρ` 诊断范围为 `0.3369–0.3853`。`λ_Iso=0.01` 在全部 22 折均落于搜索网格下界；本报告记录该边界，不追加调参或扩网格扫描。

没有经过验证的动物/会话联结、预签发刺激时表、实际 trigger/frame 时钟映射、sham 或光学伪影读数。故正式结论限于**回顾性跨记录可行性**；C22 旧结果与冻结设计未改，C24、C0.3、C0.4 继续保持 `HOLD`。

## 🔗 产物与复现信息

- 冻结设计：[C23 等变迁移设计](../../C23_EQUIVARIANT_TRANSFER_DESIGN.zh-CN.md)
- C23 资格预检：[C23 eligibility preflight](c23_transfer_results/c23_eligibility_preflight.json)
- 正式结果：[C23 record-transfer JSON](c23_transfer_results/c23_record_transfer_results.json)
- C22 既有审计：[C22 目标验证审计结果](C22_TARGET_VALIDATION_AUDIT_RESULTS.zh-CN.md)
- 执行脚本：[h6_c23_equivariant_transfer_card.py](h6_c23_equivariant_transfer_card.py)
- 正式协议：[c23_record_transfer_protocol.json](c23_transfer_results/c23_record_transfer_protocol.json)

复现命令（建议将五个线程环境变量均设为 `1`）：

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python experiments/toyoshima_rollout_h6_round/h6_c23_equivariant_transfer_card.py
```

此前两次未计分工程故障（loader 首次错误、秩亏条件数序列化未落盘）未改变协议；修复仅增加了窄回归覆盖。

正式结果锁 SHA-256：`49e8ecb4838eb7d01b400a57e55adb3e4d72b3cf87c1a5a7f6e069cbe8160e85`。CLI 真运行耗时 `70.98 s`，22/22 个合格记录完成；六项聚焦测试通过。此处仅使用已完成运行的正式产物与执行记录，没有重跑 CLI 或测试。