# Record 4 Card A：独立数值重放

_仅作冻结 Card A 的窄范围技术数值复核；不是统一科学 PASS 或论文批准。完整机器可读证据见 [`independent_replay_record4_cardA.json`](independent_replay_record4_cardA.json)。_

---

## 📋 重放范围与身份

在明确的 Parent release 与执行完成交接后，先验证协议、source bundle、preflight、引擎/runner/serializer 和五个完整输入文件的 SHA-256 与字节数，再解码 record 4 calcium。独立代码只用已保存的 `beta/x_mean/x_scale/lags/covariance`、record 4 的 Y 与原样 stored `u_nom`；没有导入生产 runner/scorer、没有拟合或选择重跑、没有读 record 6 payload/model。

| 项目 | 绑定值 |
|---|---|
| run | `record4_cardA_20261112` |
| panel / 预测向量 | 58 通道；每一步为 58 个新坐标 |
| analysis phase clock | `fps=5.7136388215399005`；`first_frame=half_period_frames=171.409` |
| cycles / edges | 17 个完整周期；与 protocol 冻结边界一致 |
| outer support | cycles `[10,12)`：686 行；`[12,17)`：1,714 行 |
| score replay | 全部 2,400 个 held-out 一步预测行；3 个概率模型 |
| frozen protocol / source / preflight | `dc68ad31…2fdf9` / `84f8bf21…fd1b42` / `c0015ce0…7707c7` |
| Card A / model JSON / model NPZ | `a19e945b…eab3b7` / `0d508e86…fe8bce` / `5c78c0ce…e33d` |
**实际执行：** `.venv/bin/python experiments/toyoshima_independent_replication_round/review/independent_card_a_replay.py`  
**Observed exit code:** `0`；这是既有 bash 调用的成功结果（stdout 状态 `technical_replay_complete`，receipt `review/independent_replay_record4_cardA.json`），没有为捕获 exit code 重跑。

独立全向量 log density 使用 Cholesky-whitened residual quadratic 与 log determinant；energy score 使用固定 32 个 `default_rng(seed)` Gaussian draws、自写欧氏距离与上三角无偏 U 项。种子为 `20261112 + 10000 + fold_index*100 + model_index`（`phase_only`, `current_phase`, `history_arx` 顺序），无额外 helper offset。独立摘要、逐周期值与生产摘要在 `1e-8` 绝对 / `1e-10` 相对容差内完全相符，记录的这些摘要绝对差均为 0；所有 held-out features、means、targets、joint scores、energy scores 均有限。

## 📊 一步评分与周期配对

NLL/坐标为 58 个新坐标的均值；joint NLL 与 energy 均保留整个 58D 向量单位。Energy 未按通道或样本维度归一化。

### Outer 1（cycles 10–11）

| 模型 | 行数 | NLL/坐标 | Joint NLL nats/vector | Energy / 58D vector |
|---|---:|---:|---:|---:|
| phase-only | 686 | 1.400905 | 81.252490 | 5.324798 |
| current+phase | 686 | 0.722534 | 41.906990 | 2.756807 |
| history ARX | 686 | 1.055248 | 61.204362 | 3.680192 |

### Outer 2（cycles 12–16）

| 模型 | 行数 | NLL/坐标 | Joint NLL nats/vector | Energy / 58D vector |
|---|---:|---:|---:|---:|
| phase-only | 1,714 | 1.405113 | 81.496532 | 4.656425 |
| current+phase | 1,714 | 0.714583 | 41.445841 | 2.709868 |
| history ARX | 1,714 | 0.961615 | 55.773676 | 3.315747 |

逐周期 paired contrast 是 `history ARX − comparator`；NLL 差以 nats/完整 58D forecast 表示，正值表示 history 较差。没有 iid-frame 检验。

| 周期 | Δ NLL vs phase-only | Δ energy vs phase-only | Δ NLL vs current+phase | Δ energy vs current+phase |
|---:|---:|---:|---:|---:|
| 10 | -22.022381 | -1.947776 | +19.514572 | +0.986114 |
| 11 | -18.073875 | -1.341435 | +19.080172 | +0.860656 |
| 12 | -24.014543 | -1.541408 | +15.482877 | +0.692022 |
| 13 | -20.120386 | -1.492263 | +13.499449 | +0.591221 |
| 14 | -25.517743 | -1.207365 | +12.350826 | +0.485047 |
| 15 | -26.951791 | -1.108905 | +13.661131 | +0.524898 |
| 16 | -31.993481 | -1.353895 | +16.642477 | +0.736160 |
| Median | -24.014543 | -1.353895 | +15.482877 | +0.692022 |

History beats phase-only on both metrics in 7/7 held-out cycles, but loses to the stronger current+phase baseline on both in 7/7. Thus this frozen linear-Gaussian ARX comparison shows no incremental history gain over current+phase in this animal; it does not falsify broader biological history dependence.

## 🔍 Coverage、支持与边界

独立重算的 58D Gaussian Mahalanobis ellipsoid coverage 低于各自名义水平；这限制了概率分布的校准解释，不改变逐行 NLL/energy 的重放核对。

| Fold / 模型 | 50% coverage | 80% coverage | 90% coverage |
|---|---:|---:|---:|
| Outer 1 / phase-only | 0.0000 | 0.0029 | 0.0190 |
| Outer 1 / current+phase | 0.3149 | 0.5510 | 0.6574 |
| Outer 1 / history ARX | 0.0306 | 0.1268 | 0.2216 |
| Outer 2 / phase-only | 0.0035 | 0.0251 | 0.0455 |
| Outer 2 / current+phase | 0.3279 | 0.5228 | 0.6243 |
| Outer 2 / history ARX | 0.1359 | 0.3215 | 0.4335 |

Saved free-run support was checked mechanically, without regenerating any paths or replaying their scores: horizons `[1,6,29,58,171,343]` had matched model support at all six horizons (outer 1: 2/2 origins each; outer 2: 5/5 each), and history path diagnostics reported complete for 2/2 and 5/5 origins. The saved 116D direct/composed q2 common-origin counts also match frame geometry (685 and 1,713), but q2 means, scores, and composition were not independently recalculated.

This replay does **not** independently reproduce CRPS/PIT, phase-bin coverage, randomized-rank coverage, free-run stochastic metrics, q2 numeric composition, or the stability solver. The run is one new physical animal (n=1 for this replication; n=2 when described alongside the earlier record-6 pilot), with dependent cycles/frames, not population evidence. Models were refit within record 4, not transferred from record 6; raw energy scores were not pooled across animals with different `d`. Upstream whole-trace processing support remains unknown. No strict-online, physical true-`f`, causal, unique-mechanism, attractor, or broad population claim follows. Record 4's prior legacy-cohort exposure remains unknown, not blind/fresh.
