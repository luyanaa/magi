# PI2 校正跨段稳定性审计（诊断-only，不晋级）

## 结论

1. 验证段不稳定是真实且广泛的：10 个 fish×horizon 单元中 **8 个 fallback**；**4 个 ratio 三元组符号翻转**（同时含正、负）；只有 **2 个**单元全正且严格单调衰减（`f0/h1`、`f1/h4`），正权重也仅这 2 个。
2. 单位增量校正在 score spans 上全面有害：**10/10** 单元的 4 个 span gap 全负，合计 **40/40 < 0**；对应的 4 个 leave-one-out delta 同样 **10/10** 单元全负，合计 **40/40 < 0**。
3. 正验证 ratio 不能可靠迁移到 score spans：2 个正权重单元中，仅 `f0/h1` 的 gated gain 为正（**+0.098135%**，4 个 leave_out 全正）；`f1/h4` 的 gated gain 为 **−0.195061%**，4 个 leave_out 全负。
4. 主终点 **h=4 失败**：`f0/h4` 为 fallback（weight 0、gain 0、leave_out 全 0）；`f1/h4` 为正权重但 gain 负且 4 个 leave_out 全负。归档 `passed=false`，重算一致。
5. 因此 correction 仍为 **diagnostic-only**，`promotion=none`；不晋级、不打榜、不重跑 NL3。

## 输入与派生规则

仅读取两份已归档 JSON；未访问原始数据、HDF5/cache、Blind-6，也未运行实验主程序。

| 输入 | 路径 | sha256 | bytes |
|---|---|---|---:|
| fixed-Y | `results/magi_hg/pi2_fixed_y_dev_v1_results.json` | `e3930448cac0638c1f5ebab9bacf982107b544627a8b09ce5b67697f8334e815` | 91555 |
| gate | `results/magi_hg/pi2_gate_dev_v1_results.json` | `9db4e3aea1a35255ca34a08f124e05e22c925e48e5996f4c3fd6eee4adfac08c` | 7303 |

- `ratios[3]` 是 **3 个验证块**的斜率；`span_mse[4]` / gate `spans[4]` 是 **4 个独立 score span**（每个 135 origins）的均值。两类分段不逐索引对齐。
- `unit_increment_span_gaps[i] = span_mse.y8[i] − span_mse.plus_x[i]`；`increment.delta = risk.y8 − risk.plus_x`（归档中逐单元精确成立）。
- `leave_one_out_delta[4]` 直接取 fixed-Y `increment` 对比的归档值，只做符号稳定性分类。
- `weight = clip(min(ratios), 0, 1)`；`fallback := weight == 0`。10/10 单元满足该关系，最大绝对误差 **0.0**。
- `all_positive_monotone_decay := 三个 ratio 全正且 r1 > r2 > r3`（严格）。
- 正权重迁移分类：gain 正且 4 个 leave_out 全正为 `positive_gain_all_spans_positive`；gain 负且 4 个 leave_out 全负为 `negative_gain_all_spans_negative`；其余为 partial/zero。

## h=4 主终点

| fish | ratios（3 个验证块） | weight | fallback | gain % | leave_out（4 个 score span） | unit gaps（4 个 score span） | increment Δ |
|---|---|---:|---|---:|---|---|---:|
| `5112020_f0_ok` | 0.313788 / −0.261392 / −0.161357 | 0.000000 | 是 | 0.000000 | 0 / 0 / 0 / 0 | −0.033082 / −0.026578 / −0.047509 / −0.030700 | −0.034467 |
| `5112020_f1_ok` | 0.127117 / 0.067773 / 0.027735 | 0.027735 | 否 | −0.195061 | −0.000351 / −0.000329 / −0.000181 / −0.000198 | −0.029377 / −0.018974 / −0.055164 / −0.051126 | −0.038660 |

- `f0/h4`：ratio 首块为正、后两块为负，weight 归零；gate spans 与 fixed-Y `y8` spans 完全相同，leave_out 全零。其 `vs_unit=0.034467` 只是 `plus_x risk − y8 risk`，与 `increment Δ` 反号，**不是**门控增益证据。
- `f1/h4`：ratio 全正且严格衰减（0.127117 → 0.067773 → 0.027735），weight 取最小值 0.027735；但 gated gain 为负，4 个 leave_out 全负，单位增量 4 个 gap 也全负。
- 主终点规则 `min(leave_out) > 0 且 vs_unit > 0`：`f0` 因 `min=0` 失败，`f1` 因 `min<0` 失败；重算 `passed=false`。

## 跨视界摘要

| horizon | f0 ratio 符号 | f0 weight / 迁移 | f1 ratio 符号 | f1 weight / 迁移 |
|---|---|---|---|---|
| 1 | +,+,+（0.172479→0.069294→0.017326） | 0.017326 / gain +0.098135%，4 个 leave_out 全正 | +,+,− | 0 / fallback |
| 4 | +,−,− | 0 / fallback | +,+,+（0.127117→0.067773→0.027735） | 0.027735 / gain −0.195061%，4 个 leave_out 全负 |
| 16 | +,−,− | 0 / fallback | −,−,− | 0 / fallback |
| 55 | −,−,− | 0 / fallback | +,−,− | 0 / fallback |
| 180 | −,−,− | 0 / fallback | −,−,− | 0 / fallback |

- **fallback：8/10**；ratio 符号翻转：**4/10**（`f0/h4`、`f0/h16`、`f1/h1`、`f1/h55`）；全正严格单调衰减：**2/10**（`f0/h1`、`f1/h4`）。
- 正权重：**2/10**；其中 score gain 为负：**1/2**（`f1/h4`）。`f0/h1` 的 +0.098135% 是唯一的正迁移，但量级很小（leave_out 约 1.3×10⁻⁴–1.6×10⁻⁴），且主终点 h=4 失败。
- 单位增量 gap 全局范围 **−2.367445 ～ −0.005259**，increment Δ 全局范围 **−1.519012 ～ −0.008425**。视界依赖严重：h=1 的 |Δ| 为 0.008–0.013，h=4 为 0.034–0.039，h=16 为 0.177–0.222，h=55 为 0.431–0.726，h=180 为 0.704–1.519。
- 4 个 score span 中，`f0/h1` 全正迁移；`f1/h4` 全负迁移；其余 8 个单元 weight=0，不存在可评估的 score-span 迁移。

## 边界

- 归档仅暴露 **3 个验证块 ratio** 和 **4 个 score span 均值**；没有逐 origin 或逐通道值，不能推断 segment 内分布、逐 origin 分段稳定性或通道贡献。
- 验证块与 score span 是不同划分，未做、也不能做逐索引对齐。
- 仅 2 条鱼 × 5 个视界，属开发集诊断；不能外推到更广队列。
- 正 `vs_unit` 在 fallback 单元中恒等于 `plus_x risk − y8 risk`，是单位增量更差的另一种表述，不能当作独立增益证据。
- 本审计不触碰 Blind-6，不做 promotion、leaderboard 或 NL3 重跑。

## 复现

```bash
PYTHONPATH=. /tmp/magi_pi01_env/bin/python -m experiments.magi_hg_round.pi2_segment_stability_audit
```

输出：`results/magi_hg/pi2_segment_stability_audit_v1.json`。单元测试（合成数据、离线）：

```bash
.venv/bin/python -m pytest tests/test_magi_hg_pi2_segment_stability_audit.py -q
```
