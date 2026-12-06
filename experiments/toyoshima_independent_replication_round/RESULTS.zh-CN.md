# Card A 结果：record 4 / animal 4

_冻结协议的单次回顾性 processed-signal 重分析；不是统一科学 PASS 或生理机制结论。_

---

## ✅ 合约与执行

父级技术 release 仅批准本次精确三元组：protocol `dc68ad31d080115ed2f8dba9ac6e33ca237d00559411cb01213e25b262b2fdf9`、source bundle `84f8bf21ea2cf81a02a74dee10dc5a0b3a719eea8a2c49685ba2155116fd1b42`、preflight `c0015ce0b3b716245a77ec8105410a0189ec43b75131493072063c51a47707c7`；runner SHA `12c879a8a3812904e32f30cd97986a6d7c686daa40a1a27c630e914d725cebaf`。父级 release 不构成科学通过。

Card A 以命名服务执行恰好一次：状态 `complete`，`target_evaluation=true`，wrapper exit `0`；UTC `2026-11-11T23:29:16Z`–`23:29:18Z`。运行时 `.venv/bin/python` 3.11.17、NumPy 2.4.6、SciPy 1.17.1，单进程/单线程、seed `20261112`。确切 argv 与 stdout/stderr 见 [`execution_logs/record4_cardA_20261112/`](execution_logs/record4_cardA_20261112/)；未重跑 preflight、旧测试、模型或动物。

| 产物 | SHA-256 |
|---|---|
| [`card_A.json`](runs/record4_cardA_20261112/card_A.json) | `a19e945ba226b4fdaaea8098d89d8397ced3ce76cb6449fc881af54db4eab3b7` |
| [`frozen_models.json`](runs/record4_cardA_20261112/frozen_models.json) | `0d508e8637fe4c4cd220b63622b583867341b4ef350a298e52815452e0fe8bce` |
| [`frozen_models.npz`](runs/record4_cardA_20261112/frozen_models.npz) | `5c78c0cef57bf5f99781aa6f40dc65a0327cc83734eabdf165e3f6cb6953e33d` |

## 📊 一步留出评分

NLL 为每坐标均值；joint NLL 是每帧 58D 新向量的 nats/vector，energy 是整个 58D 向量分数。未按通道平均 energy。`N=686` (outer 1) / `1714` (outer 2)。

| 外层 | 模型 | NLL/坐标 | joint NLL/58D frame | energy/58D vector |
|---|---|---:|---:|---:|
| 1 | phase-only | 1.400905 | 81.252490 | 5.324798 |
| 1 | current+phase | 0.722534 | 41.906990 | 2.756807 |
| 1 | history ARX | 1.055248 | 61.204362 | 3.680192 |
| 2 | phase-only | 1.405113 | 81.496532 | 4.656425 |
| 2 | current+phase | 0.714583 | 41.445841 | 2.709868 |
| 2 | history ARX | 0.961615 | 55.773676 | 3.315747 |

history ARX 在 7/7 留出周期的 joint NLL 与 energy 均优于 phase-only，但在 7/7 周期两项均输给 current+phase。每周期差为 `history − comparator`；joint NLL 是周期内逐帧平均（nats/58D frame），每坐标差为 joint 差除以 58，energy 是整向量逐帧分数的周期均值。正值表示 history 较差。

| 周期 | ΔNLL vs phase | ΔNLL/坐标 | Δenergy vs phase | ΔNLL vs current | ΔNLL/坐标 | Δenergy vs current |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | -22.022381 | -0.379696 | -1.947776 | +19.514572 | +0.336458 | +0.986114 |
| 11 | -18.073875 | -0.311619 | -1.341435 | +19.080172 | +0.328968 | +0.860656 |
| 12 | -24.014543 | -0.414044 | -1.541408 | +15.482877 | +0.266946 | +0.692022 |
| 13 | -20.120386 | -0.346903 | -1.492263 | +13.499449 | +0.232749 | +0.591221 |
| 14 | -25.517743 | -0.439961 | -1.207365 | +12.350826 | +0.212945 | +0.485047 |
| 15 | -26.951791 | -0.464686 | -1.108905 | +13.661131 | +0.235537 | +0.524898 |
| 16 | -31.993481 | -0.551612 | -1.353895 | +16.642477 | +0.286939 | +0.736160 |

中位数 joint NLL / energy 差：vs phase `-24.014543 / -1.353895`；vs current `+15.482877 / +0.692022`。周期为同一动物内的依赖重复观测，不作 iid-frame 推断。

## 🎯 联合覆盖与 q₂

一步 Gaussian joint 50/80/90% 椭球覆盖（%）：

| 外层 / 模型 | 50 / 80 / 90% |
|---|---:|
| 1 / current+phase | 31.49 / 55.10 / 65.74 |
| 1 / history ARX | 3.06 / 12.68 / 22.16 |
| 2 / current+phase | 32.79 / 52.28 / 62.43 |
| 2 / history ARX | 13.59 / 32.15 / 43.35 |

因此 current+phase 的 90% 覆盖为 `0.657434 / 0.624271`，低于名义 90%；较强一步分数不证明状态充分或已校准。phase-only 覆盖及全部 phase-bin、CRPS/PIT 细节保存在结果 JSON。

runner 报告 direct q₂ 两折均为 `complete_full_joint_law`、输出维度 116、与组成 q₁ 匹配的起点数 `685 / 1713`。direct/composed NLL/坐标为 `0.91631/1.05516`、`0.86730/0.96171`；energy（整条 116D 向量）为 `5.55941/5.46721`、`4.94649/4.94977`；平均对称 KL 为 `16.21763/16.70365` nats。有限高斯参数化之间的差异不证明真实过程不闭合。独立 reviewer 只确认 116D 起点几何与支持，未复算 q₂ 数值或组成。

## 🔄 自由滚动与稳定性

冻结 horizons `[1,6,29,58,171,343]` 的留出起点数在 outer 1/2 分别为 `2/5`，各模型支持匹配；history 的 16-path 状态诊断均保存为 complete。history energy 偶尔低于 current+phase：outer 1 在 29/58 帧，outer 2 在 6/171/343 帧；没有一个固定 horizon 两折都显示优势。支持过小、fold/horizon 结果混合，不支持长程闭合或稳健增益。自由滚动分数和路径未被独立数值重放。

两折 19,952 维稳定性求解器均为 `not_estimable_solver_nonconvergence`，不是不稳定证据，也不是 Lyapunov 指数；未由独立 reviewer 重跑。

## 🔍 独立重放与结论边界

独立 reviewer 在解码前核验输入哈希，独立重算 2,400 行一步预测的 Gaussian NLL、32-draw energy、50/80/90% joint coverage 与周期配对差；这些摘要/配对结果匹配，报告的摘要绝对差为 0。未独立复算 CRPS/PIT、phase-bin coverage、自由滚动数值/rank coverage、q₂ 数值/组成或稳定性。见 [`review/INDEPENDENT_REPLAY_REVIEW.zh-CN.md`](review/INDEPENDENT_REPLAY_REVIEW.zh-CN.md) 与 [`review/independent_replay_record4_cardA.json`](review/independent_replay_record4_cardA.json)；不是所有 Card A 指标都独立复算。

本轮仅一只物理动物（n=1）；旧 record 6 只能作为 n=2 上下文，周期不能替代动物，跨动物 raw energy 不合并（d=83 与 d=58）。record 4 的 legacy prior exposure 未知。上游 whole-trace 归一化、滤波/填补与 detrending 的时间支持未知；仅为 retrospective processed-signal 比较，不是严格 online、物理真实 `f`、因果控制、唯一机制或 attractor 证据。旧 record 6 A wrapper exit 为 `1`，Python exit 未知；不改写旧记录。此前系统 Python NumPy 导入失败和 metadata `KeyError: fps` 均为无目标评估的技术失败；本次是首个实际 target run。

**[INFERENCE — 未测试]** 一项待审议假设是：有用历史可能存在于慢变/模式依赖的条件分布或紧凑 filtered state，而非全向量下一帧条件均值。可证伪的单一下一比较：在训练前缀固定一种低维 population-pattern 窗口摘要、预先指定 phase-stratified origins 与 Monte Carlo 规则，以 matched current+phase 为对照，在预先指定的新独立 record/holdout 上评估 joint distribution score。若未来该设计没有相对强基线的 joint-score 增益，则 `H_long` 在该设计下不获支持。当前偶发 horizon 优势不是该假设证据；此提案未运行，不声称物理闭合。
