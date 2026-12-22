# MAGI-HG PI3-Support｜IBL 六鼠无神经扩展窗口行为支持度筛查

[预冻结协议](../results/magi_hg/pi3_support_v1_protocol.json) · [运行器](../experiments/magi_hg_round/pi3_support.py) · [Purged 5 折选择](../experiments/magi_hg_round/pi3_support_cv.py) · [单测](../tests/test_magi_hg_pi3_support_cv.py) · [结果归档](../results/magi_hg/pi3_support_v1_results.json) · [父报告 PI3](MAGI_HG_PI3_IBL_BEHAVIOR.zh-CN.md)

## 结论

**`status = support_insufficient`、`shortest_supported_s = None`（主时域 5 s 仍不足以支持 6/6 鼠重开神经授权）。**

本轮严格仅读取本机已验证的 36 个行为与同步侧车（`sidecars_verified = 36`、`neural_authorized = false`、`neural_bytes = 0`、`scored = false`、`promotion = none`），不接触任何尖峰字节或新动物。结果表明：

1. **延长训练后缀确实能打通全部 6 鼠的拟合下限**：当 `T ≥ 300 s` 时 `task_state` 拟合有效行达到 `124–232` 行（6/6 达 `min_fit=112`）；当 `T ≥ 600 s` 时，全部 4 个行为终点（`net`、`intensity`、`onset`、`task_state`）的拟合有效行均超过 `112`（`236–532` 行）。
2. **真正卡死 6/6 达标的是固定 360 s 新评价段本身（`eval` 阶段硬短板）**：
   - `UCLA034` 在 `[2130, 2490)` 评价段仅完成 **11 个完整试次**（低于门槛 `min_trials_per_phase = 20`，触发 `phase_coverage`），且有效轮位移评价行仅 **89 行**（`onset` 78 行，低于 `min_eval = 100`）；
   - `ZFM-02373` 虽在 `[2160, 2520)` 评价段完成 48 个试次且 `task_state` 有效评价行达 `134` 行，但轮位移与强度 `eval` 有效行仅 **89 行**（`onset` 74 行，低于 `min_eval = 100`，触发 `row_floor`）。
3. 因此，在主时域 `5 秒` 下没有任何候选训练时长（`180 / 300 / 600 / 1200 s`）能让 `net`（最多 4/6）、`intensity`（4/6）、`onset`（4/6）或 `task_state`（5/6）满足 **6/6 鼠全员合格**。按预冻结规则，不支持开启新一轮神经字节范围授权。

---

## 一、预算与终点合格率总表（主时域 `h=5 s`）

门槛：`min_fit = 112`、`min_eval = 100`、`min_trials_per_phase = 20`，二分类终点额外要求少数类在拟合/评价中至少 `10 / 5`。只要不是 6/6 全员合格，协议禁止对幸存鼠子集求均值（`equal_mouse_loss = null`）。

| 训练预算 | `net` 合格 | `intensity` 合格 | `onset` 合格 | `task_state` 合格 | 拟合有效行范围（`net`） | 评价有效行（6 鼠固定不变） |
|---:|---:|---:|---:|---:|---|---|
| 180 s | 1/6 | 1/6 | 0/6 | 0/6 | `[61, 112]` | `[331, 89, 89, 228, 200, 225]` |
| 300 s | 4/6 | 4/6 | 4/6 | 5/6 | `[98, 232]` | 同上 |
| 600 s | 4/6 | 4/6 | 4/6 | 5/6 | `[256, 532]` | 同上 |
| 1200 s | 4/6 | 4/6 | 4/6 | 5/6 | `[767, 1132]` | 同上 |

（次时域 `h=1/15/30 s` 均未达到 6/6 合格：`h=1 s` 下与 `5 s` 完全一致，`h=15 s` 与 `30 s` 在 `T=600/1200 s` 时 `net`/`intensity`/`task_state` 最多 `5/6`、`UCLA034` 始终不通过。）

---

## 二、逐鼠诊断与阻塞原因（`T=1200 s`，`h=5 s`）

| 受试鼠 | 新评价段 `[start, stop)` | 评价试次数 | `net` 拟合/评价 | `onset` 拟合/评价（少数类） | `task_state` 拟合/评价（少数类） | 阻塞项 |
|---|---|---:|---|---|---|----|
| `ZM_2240` | `[2130, 2490)` | 74 | 1132 / 331 | 1132 / 331 (79 / 27) | 1132 / 331 (103 / 26) | 无（全部通过） |
| `ZFM-02373` | `[2160, 2520)` | 48 | 767 / **89** | 733 / **74** (115 / 15) | 839 / 134 (276 / 58) | `net/intensity/onset`：`row_floor`（`task_state` 通过） |
| `UCLA034` | `[2130, 2490)` | **11** | 1010 / **89** | 992 / **78** (117 / 9) | 1034 / 104 (161 / 22) | 全终点：`phase_coverage`（试次 11 < 20）；轮相关加 `row_floor` |
| `ZM_2241` | `[2130, 2490)` | 78 | 903 / 228 | 868 / 217 (97 / 24) | 943 / 240 (54 / 21) | 无（全部通过） |
| `CSH_ZAD_029` | `[2190, 2550)` | 94 | 838 / 200 | 797 / 192 (152 / 36) | 887 / 213 (127 / 26) | 无（全部通过） |
| `KS094` | `[2280, 2640)` | 35 | 1030 / 225 | 1019 / 214 (86 / 20) | 1055 / 247 (192 / 87) | 无（全部通过） |

- 6/6 鼠的 Bpod 对齐与 AP 同步锚点均与父记录精确吻合（`bpod_match=true`、`sync_anchor_match=true`）。
- 4 只全部通过的小鼠（`ZM_2240`、`ZM_2241`、`CSH_ZAD_029`、`KS094`）及 `ZFM-02373` 的 `task_state` 在 purged 5 折时间扩展交叉验证中，行为基线均正常完成（训练段与验证段间保留完整 `margin_s >= h` 的隔离间隔）；其中在 4 只合格鼠的 `net` 预测上，随着拟合预算从 300 s 扩至 1200 s，行为模型倾向于选出 `wheel_ar` 或 `wheel_task`，但在不完整队列上不作组均值或跨鼠结论。

---

## 三、对 PI3 路线的决策意义

1. **不再申请基于“当前原评价锚点顺延 360 s”的新一轮 IBL 神经字节访问**：本筛查已在不消耗任何神经下载或访问的前提下证明，即便把训练窗口拉长到 1200 s，原会话的后续 360 s 评价段在 `UCLA034`（低试次密度：11 次 / 360 s）和 `ZFM-02373`（静止期稀疏采样导致 1 秒窗有效行仅 89/331）上仍无法满足预设配对支持度。
2. **与父结果一致收官**：结合 [PI3 父报告](MAGI_HG_PI3_IBL_BEHAVIOR.zh-CN.md)（`support_insufficient`，5 s 有效行为基线接近拟合均值），继续在现有 6 只短时开发鼠的该套固定窗口内调窗或降门槛收益极低，应当客观保留 `support_insufficient`，不在该队列上为 `PI3` 增补神经授权；若未来需要重新检验神经对行为的增量预测，需更换更高试次密度与连续高覆盖轮记录的独立会话或改以 trial-aligned 设计另立新协议。

---

## 四、复现与摘要校验

- 协议 SHA-256：`63fcd8aac50e4e87d65c23753964d3d7c05157f8a83c2f1e26ee197e6df1d03e`
- 结果 SHA-256：`eab23194cc3983215b00c4cd0cbd99e7c35d0b96570b9cbafb38e923a44e81d5`
- 单测与离线校验：

```sh
uv run --offline --no-project --python 3.12.16 \
  --with numpy==2.4.6 --with scipy==1.17.1 --with pyarrow==26.0.1 --with pytest --with torch \
  python -m pytest -q --import-mode=importlib tests/test_magi_hg_pi3_support_cv.py
```
