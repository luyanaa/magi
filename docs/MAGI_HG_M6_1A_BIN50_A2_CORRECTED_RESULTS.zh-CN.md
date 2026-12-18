# MAGI-HG M6-1A bin50 A2 纠正重跑结果：GLM-truth 幻影消失、PASS、与 bin250 同型

| 项目 | 值 |
|---|---|
| 冻结协议 | `results/magi_hg/m6_1a_bin50_a2_corrected_protocol.json` SHA-256 `1d60d997c34b823a686df7f60377824c9f6d8a966ccdde32511b95475f417974`（冻结脚本 `scripts/magi_hg_m6_1a_bin50_a2_corrected_freeze_protocol.py`；执行前由 `load_protocol()` 逐字节复核，执行后未改） |
| 执行机器 | 新 sibling `experiments/magi_hg_round/m6_1a_bin50_a2_corrected.py` SHA-256 `1f7c178188dae4f3237bb0359febc3333a83110603e7076350921123d2c021b7` |
| 冻结文件（未修改） | `m6_1a_gate_a2_v3.py` `dfe1155c8876b246e5d199c4a4563866bd27ae9506dc1b2ea54ade15d33b5803`；`m6_1a_machinery_v3.py` `952479c7b605539dfb7658484cd8219ae4521d2cbbe247178513c970ab25c261`；`m6_count_lds_v3.py` `8c3681d6f685a7a7d902b0007bb85b0e70987bb9ad61c1b6d24af980880045df`；`m6_plds.py` `4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e` |
| 历史对照 | 冻结 v3 bin50 门 `results/magi_hg/m6_1a_horizon_v3_gate_a2.json` SHA-256 `199d5d5997df59d6ba6ebebf1a183f2255a32487c145e45f2c419d1a99f05900`；bin250 已裁决门 `results/magi_hg/m6_1a_bin250_a2_gate.json` SHA-256 `20a669074c5ba4c0bfdf922c56dffbc5a28fcae183b5f78172620649d1227b4b` |
| 几何（逐位同 v3） | `dt=0.05 s`，`T_FIT=2200`，`T_EVAL=1400`，`lags=20`，`horizon_bins=40`（2 s），`k=4`，`n=20`，`n_origins=24`，`origin_spacing=40` 箱（2.0 s），`mc_draws=256`，`n_grid=200`，`ceiling=2e-4` |
| 重跑范围 | 仅 GLM-truth 3 种子（101/202/303）；PLDS-truth 不重跑（生成器不受 bug 影响）；bin250 不重跑；真实数据不重跑 |
| 原始输出 | `results/magi_hg/m6_1a_bin50_a2_corrected_cells/a2_glm_s{101,202,303}.json` |
| 门结果 | `results/magi_hg/m6_1a_bin50_a2_corrected_gate.json` SHA-256 `9da074f8e6d015f0bdf41269afd0ce4935b6455bd1abaa1d5a18e8b6f75a0758` |
| 晋升状态 | `scored=false`，`promotion="none"` |

## §1 一句话结论与裁决

纠正生成器后，bin50 GLM-truth **由 FAIL 翻转为 PASS**：

- 逐种子 `H3−H4`：seed 101 = **+0.038517424413596624**，seed 202 = **+0.057736885454732656**，seed 303 = **+0.021021279582201347**；
- 中位 `median_seeds(H3−H4)` = **+0.038517424413596624 ≥ −2e-4**（3/3 种子均为正，即正确指定的历史臂 H4 反而优于错指定潜态臂 H3）；
- 按 v3 冻结判据（`median_seeds(H3−H4) ≥ −CEILING`，ceiling = `2e-4`）判定 **PASS**。
- 与归档 v3 bin50（被破坏面板）中位 `−0.022810183262952366`（FAIL）方向翻转，差 **+0.06132760767654899**；
- 与 bin250（正确生成器、不同几何）中位 `+0.042005067183935374`（PASS）**同型（均 PASS）**。

## §2 冻结协议与机器复用证据（唯一再参数化为生成器）

### 2.1 协议 SHA 与范围

| 核验项 | 结果 |
|---|---|
| 协议文件 SHA-256 重算 | `1d60d997c34b823a686df7f60377824c9f6d8a966ccdde32511b95475f417974`，与模块 `PROTOCOL_SHA256` 逐位一致 |
| 执行前核验 | 3 个 cell 与 aggregate 均调用 `load_protocol()`，SHA 不符即 `ValueError` |
| 几何对照代码常量 | `bin_ms=50, dt=0.05, t_fit_bins=2200, t_eval_bins=1400, history_lags=20, horizon_bins=40, latent_k=4, n_units=20, n_origins=24, origin_spacing_bins=40, mc_draws=256, n_grid=200, ceiling=0.0002` 与 v3 逐位一致 |
| 重跑范围冻结 | 协议明确 `plds_truth_rerun=false, bin250_rerun=false, real_data_rerun=false`；`worker_main` 硬性要求 `truth_kind=="glm"` 且 `seed in (101,202,303)` |
| 执行偏差 | 无；`execution_revisions=[]` |

### 2.2 评分机器逐字复用证据（sibling 导入/调用行）

`experiments/magi_hg_round/m6_1a_bin50_a2_corrected.py` 仅替换生成器，其余全部来自冻结模块：

```python
from . import m6_plds
from . import m6_1a_gate_a2_v3 as v3gate
from . import m6_1a_bin250_a2 as bin250
...
simulate_glm_panel = bin250.simulate_glm_panel          # 唯一的生成器替换
...
truth = v3gate._glm_truth(rng)                          # 逐字冻结 v3（LAGS=20, DT=0.05）
...
scored = v3gate.gate_score_panel_v3(Yfit, Yev, params, seedbase=seed * 1000 + 17)
...
verdicts = v3gate._verdicts_from_cells(rows)            # 逐字冻结 v3 判据
```

- 模块顶层 `_GEOMETRY_EQUAL_V3` 在导入时断言 13 个几何/判据常量与 `v3gate` 逐一相等，不等即抛 `ValueError`。
- `v3gate.gate_score_panel_v3` 内部调用的 EWMA/H1、direct-multistep/H4、H5N、PLDS 滤波与 MC 预测 PMF 分别来自冻结 `m6_1a_machinery_v3.py`、`m6_plds.py`、`m6_count_lds_v3.py`，未复制、未改写、未再参数化。
- `simulate_glm_panel` 仅使用其参数 `(truth, T, dt, rng)` 与常量 `N_UNITS=20`（bin250 与 bin50 相同），对 bin50 几何原样适用；`_glm_truth` 由 v3 生成，`W` 形状为 `(20, 20)`，与 v3 冻结布局一致。

## §3 bug 机制精确描述（为何归档 bin50 GLM-truth 被破坏）

冻结 v3 `simulate_glm_panel`：

```python
Y = np.zeros((T, N_UNITS))
Xhist = np.zeros((N_UNITS, truth["W"].shape[1]))        # (20, 20)
for t in range(T):
    eta = truth["a"] + np.einsum('nl,nl->n', np.log1p(Xhist), truth["W"])
    mu = dt * np.exp(np.clip(eta, -30, 30))
    Y[t] = rng.poisson(mu)
    Xhist = np.vstack([Y[t][None, :], Xhist[:-1]])      # 沿第 0 轴（单元轴）整体下移
```

- 语义设计（`_glm_truth` 文档化模型）为 per-unit 自身历史核：`eta_i(t) = a_i + Σ_l W[i,l]·log1p(y_i(t−1−l))`，即 `Xhist[i,l]` 应存单元 i 的第 l 个自身滞后。
- 实际代码中 `Xhist` 被分配为 `(N_UNITS, LAGS)`，却用 `np.vstack` 沿行（第 0 轴）把整行 `Y[t]`（长度 20 的跨单元计数向量）插入并丢弃末行。递推后 `Xhist[n,l] = Y[t−1−n, l]`（初值 0）：第 0 轴变成了"时间延迟 −n"，而求和索引 `l` 变成了"单元轴"。
- 于是 `eta_n(t) = a_n + Σ_l W[n,l]·log1p(Y[t−1−n, l])`：单元 n 的速率不是由它自己的 20 个滞后驱动，而是由**单个过去时刻 t−1−n 的全 20 单元计数向量**经权重行 n 混合驱动；各单元实际看到的历史深度还随单元编号 n 递增（单元 0 用 t−1，单元 19 用 t−20，且前 20 步多为零历史）。
- 该实现仅在 `N_UNITS == LAGS == 20` 的方阵几何下不报错（bin250 下 `np.vstack` 维数不匹配直接 `ValueError`），因此 bin50 归档在无人察觉的情况下生成了"无自身历史、跨单元伪造耦合"的伪面板：
  - 真实历史臂 H4（对 per-unit 自身 history 的直接多步回归）在伪面板上学不到真实信号，H4−H1 中位数仅 `−0.0007776092138902513`（被压平）；
  - 跨单元潜态臂 H3 可吸收伪面板中的跨单元耦合，从而制造出 `H3−H4` 中位 `−0.022810183262952366` 的"幻影优势"。
- bin250 正确实现沿滞后轴移位：`Xhist[:, 1:] = Xhist[:, :-1]; Xhist[:, 0] = Y[t]`，恢复 `Xhist[i,l] = y_i(t−1−l)`。本纠正重跑原样导入该实现。

## §4 纠正后 bin50 逐 cell 精确结果

### 4.1 端点（1 s 端点 = 前 20 箱，全精度）

| truth | seed | H3−H1 | H3−H4 | H4−H1 | H5N−H3 | EM iters | 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLM-truth | 101 | −0.019531535713394277 | **+0.038517424413596624** | −0.0580489601269909 | −0.03516668845552573 | 50 | 30.9 |
| GLM-truth | 202 | −0.07636819472055567 | **+0.057736885454732656** | −0.13410508017528833 | −0.048669125335816465 | 12 | 21.5 |
| GLM-truth | 303 | −0.008210058142357868 | **+0.021021279582201347** | −0.029231337724559214 | −0.020712318190932333 | 25 | 25.8 |
| 中位 | — | **−0.019531535713394277** | **+0.038517424413596624** | **−0.0580489601269909** | **−0.03516668845552573** | — | — |

### 4.2 逐 cell 1 s 平均 NLL（纠正后 bin50）

| truth | seed | H0 | H1 | H3 | H4 | H5N |
|---|---:|---:|---:|---:|---:|---:|
| GLM-truth | 101 | 1.766791780490308 | 1.7699703711309147 | 1.7504388354175204 | 1.7119214110039238 | 1.7152721469619947 |
| GLM-truth | 202 | 2.1021819944743383 | 2.105114982940967 | 2.0287467882204115 | 1.971009902765679 | 1.980077662884595 |
| GLM-truth | 303 | 1.7901896258461363 | 1.794416101255956 | 1.7862060431135982 | 1.7651847635313969 | 1.7654937249226659 |

- 全部 3 cell 的 `per_lag`（5 臂 × 40 箱）与 `mean_nll_1s` 均为有限值（已断言无 NaN/Inf）。
- 运行期间冻结 `m6_1a_machinery_v3.py:110`（H1 `ewma_predict_nll`）出现 `RuntimeWarning: overflow encountered in power/exp` 与 `invalid value encountered in divide`（`np.where` 同时求值两支），与 bin250 报告披露的同类数值告警一致；结果均有限。

### 4.3 子门判定（ceiling = 0.0002）

| 子门 | 判据（逐字同 v3） | 实测中位 | 判定 |
|---|---|---|---|
| bin50 GLM-truth（纠正后） | `median_seeds(H3−H4) ≥ −CEILING` | **+0.038517424413596624** | **PASS** |

## §5 三分支对比：纠正后 bin50 vs 归档 bin50（buggy）vs bin250

### 5.1 逐种子端点（H3−H4 / H4−H1 / H3−H1）

| seed | 来源 | H3−H4 | H4−H1 | H3−H1 |
|---:|---|---:|---:|---:|
| 101 | bin50 纠正后 | +0.038517424413596624 | −0.0580489601269909 | −0.019531535713394277 |
| 101 | bin50 归档 v3（bug） | −0.022810183262952366 | −0.0019313449049127573 | −0.024741528167865123 |
| 101 | bin250（正确生成器） | +0.042005067183935374 | −0.0512030231880054 | −0.00919795600407003 |
| 202 | bin50 纠正后 | +0.057736885454732656 | −0.13410508017528833 | −0.07636819472055567 |
| 202 | bin50 归档 v3（bug） | −0.03520595237425228 | +2.325205454400958e−05 | −0.03518270031970827 |
| 202 | bin250（正确生成器） | +0.0505151340022727 | −0.12685517170632532 | −0.07634003770405262 |
| 303 | bin50 纠正后 | +0.021021279582201347 | −0.029231337724559214 | −0.008210058142357868 |
| 303 | bin50 归档 v3（bug） | −0.013706212874222468 | −0.0007776092138902513 | −0.014483822088112719 |
| 303 | bin250（正确生成器） | +0.02686007875210228 | −0.02916671522475678 | −0.0023066364726544997 |

### 5.2 中位数对照（全精度）

| 端点 | bin50 纠正后 | bin50 归档 v3（bug） | bin250 正确生成器 | 纠正−归档 |
|---|---:|---:|---:|---:|
| H3−H4 | **+0.038517424413596624** | −0.022810183262952366 | +0.042005067183935374 | +0.06132760767654899 |
| H4−H1 | **−0.0580489601269909** | −0.0007776092138902513 | −0.0512030231880054 | −0.05727135091310065 |
| H3−H1 | −0.019531535713394277 | −0.024741528167865123 | −0.00919795600407003 | +0.005209992454470846 |
| H5N−H3 | −0.03516668845552573 | +0.0020049995906603613 | −0.023055417166558234 | −0.03717168804618609 |

- 机制核验：纠正后 H4−H1 由 `−0.00078` 恢复为 `−0.05805`（真历史臂显著优于 EWMA，与 bin250 的 `−0.05120` 同量级），H3−H4 由负转正（3/3 种子）；这直接印证归档中"真历史臂被压平、错指定潜态臂获幻影优势"是单元/滞后轴混叠伪影。
- 三分支裁决：**归档 bin50 GLM-truth = FAIL；纠正后 bin50 GLM-truth = PASS；bin250 GLM-truth = PASS**。
- 跨几何一致性：bin50-corrected PASS 与 bin250 PASS **同型**（正确生成器下两几何均未出现 GLM-truth 幻影；错指定 H3 均劣于真历史臂 H4），仅幅度随分辨率略异（中位 H3−H4：bin50 +0.0385 vs bin250 +0.0420）。

## §6 对 v3 报告 §4 校准框架失效范围的界定

### 6.1 不再成立的结论（仅限依赖被破坏 GLM-truth 面板的论证）

1. **v3 报告 §4 表中 GLM-truth 行**（`H3−H1 ≈ −0.025`、`H3−H4 ≈ −0.023`，"错指定潜态模型仍优于正确历史臂：共享潜态作为平滑器吸收历史结构"）**不再成立**：标题数值来自轴混叠伪面板，纠正后（同几何、同判据、同评分机器）为 `H3−H1 = −0.019531535713394277`、`H3−H4 = +0.038517424413596624`，方向相反。
2. **"幻影锚"论证（§4 事实 1 / §6 结论 4 中相应段落）不再成立**：v3 报告以 GLM-truth `H3−H4 ≈ −0.023` 作为"J2 符号不诊断冗余"的混淆区间锚，并据此称真实数据 50ms 的 J2 中位 `−0.0040` "落在该混淆区间内，不能作为潜态价值的证据"。纠正在正确生成器下该混淆区间不存在（真实历史臂 H4 反而以 +0.0385 中位优势优于 H3），因此"因 GLM-truth 幻影而否定 50ms 真实 J2"的论证链失效。
3. **基于 GLM-truth 的 H5N−H3 符号陈述不再成立**：v3 §4 事实 3 引用的 GLM-truth `H5−H3` 正值来自伪面板；纠正后 bin50 中位 `H5N−H3 = −0.03516668845552573`（3/3 种子为负，H5N 优于 H3，与 bin250 `−0.023055` 同向）。任何以该旧值作为"无对应混淆"佐证的幅度论述需撤回。

### 6.2 不受影响的结论与测量

1. **真实数据全部测量值本身不受影响**：J1–J6 逐动物 NLL、中位数、Wilcoxon p、per-lag 剖面均为真实队列确定性评分的产物，与仿真生成器无关。具体地：50ms J2 中位 `−0.0040`（4/7 负向，p=0.531）、250ms J2 中位 `−0.1081` 等数值逐位保持有效；"主分析 50ms 下共享潜态独立预测价值未获统计支持"的负向结论仍立足于真实数据自身统计，不依赖被破坏的模拟器。
2. **PLDS-truth 分支不受影响**：PLDS 路径（`simulate_plds`）未使用 `simulate_glm_panel`，归档 v3 PLDS-truth 结果（`median(H3−H1) = −0.004940225561867462`、`median(H3−H4) = −0.0045555114251631945`，PASS）保持原样且未重跑；基于 PLDS-truth 的"幅度上限锚 ~0.005 nats/箱"及生成式/判别式积分不对称论述仍以该独立真值族为依据，未被本次纠正推翻。
3. **bin250 已裁决结论不受影响**：bin250 门（正确生成器）此前已独立给出 GLM-truth PASS（`+0.042005067183935374`）与三分支 `plds_pass_and_glm_pass`；本纠正重跑与之同型，不修改 bin250 任何文件或结论。
4. **v3 归档工件本身保持不变**：冻结 v3 协议、代码、归档 cell、门 JSON 均未修改；本报告只界定其 §4 中 GLM-truth 解读的失效范围。纠正后 bin50 无幻影并不能反向证明真实数据 50ms 潜态有价值——真实 J2 的显著性结论仍由其自身统计（p=0.531）决定；同样，bin50-corrected 与 bin250 的 PASS 属仿真归因证据，不构成为 `scored=true` 或晋升。

## §7 复现命令与产物 SHA-256

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python scripts/magi_hg_m6_1a_bin50_a2_corrected_freeze_protocol.py
printf '%s\n' "101 glm" "202 glm" "303 glm" \
  | xargs -P 3 -n 2 sh -c '.venv/bin/python -u -m experiments.magi_hg_round.m6_1a_bin50_a2_corrected cell "$0" "$1"'
.venv/bin/python -u -m experiments.magi_hg_round.m6_1a_bin50_a2_corrected aggregate
```

- 协议：`results/magi_hg/m6_1a_bin50_a2_corrected_protocol.json` — `1d60d997c34b823a686df7f60377824c9f6d8a966ccdde32511b95475f417974`
- 门结果：`results/magi_hg/m6_1a_bin50_a2_corrected_gate.json` — `9da074f8e6d015f0bdf41269afd0ce4935b6455bd1abaa1d5a18e8b6f75a0758`
- 纠正后 cell：
  - `a2_glm_s101.json` `6bcc933779fd5a915a6a288669fca9915795a66ee7017c19ebfbfee56fadd558`
  - `a2_glm_s202.json` `6374b65a84355d8475cc425f27b45900b01f5f68bc23c86e579d55986de68c66`
  - `a2_glm_s303.json` `97ccfb4fcf2f509baa12b55c4c358fb41735becd44b203fb183e5c141f14b92d`
- 边界：`scored=false`、`promotion="none"`；仅仿真归因纠正重跑，不改真实数据、不改冻结工件、不做 co-smoothing。
