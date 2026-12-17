# MAGI-HG M6-1A bin250 A2 仿真归因门结果：GLM-truth 无幻影、两子门均 PASS

| 项目 | 值 |
|---|---|
| 设计文档 | `docs/MAGI_HG_M6_1A_BIN250_A2_DESIGN.zh-CN.md` |
| 冻结协议 | `results/magi_hg/m6_1a_bin250_a2_protocol.json` SHA-256 `ca0fcb3420187dd7b92d2f927ada512d3a8d65072e54f8e76dd9660f9a44691f`（执行前复核逐位一致，执行后未改） |
| 执行机器 | 新 sibling `experiments/magi_hg_round/m6_1a_bin250_a2.py`（SHA-256 `8dee112d5a1a102c31b677444d37e69565cc208e778822f6e694c891084c6f60`）；冻结 `m6_1a_gate_a2_v3.py` / `m6_1a_machinery_v3.py` / `m6_count_lds_v3.py` / `m6_plds.py` 未修改，仅纯函数导入 |
| 几何 | `dt=0.25 s`，`T_FIT=440`（110 s），`T_EVAL=280`（70 s），`lags=4`，`horizon_bins=8`（2 s），`k=4`，`n=20`，种子 101/202/303 × {PLDS-truth, GLM-truth} 6 cell |
| 原始输出 | `results/magi_hg/m6_1a_bin250_a2_cells/a2_{plds,glm}_s{101,202,303}.json` |
| 门结果 | `results/magi_hg/m6_1a_bin250_a2_gate.json` SHA-256 `20a669074c5ba4c0bfdf922c56dffbc5a28fcae183b5f78172620649d1227b4b` |
| 交叉核验 | **PASS**（bitwise exact）：重聚合 v3 bin50 归档 6 cell 与 `results/magi_hg/m6_1a_horizon_v3_gate_a2.json`（SHA-256 `199d5d5997df59d6ba6ebebf1a183f2255a32487c145e45f2c419d1a99f05900`）全部比较字段逐位一致 |
| 裁决分支 | **`plds_pass_and_glm_pass`**：PLDS-truth PASS 且 GLM-truth PASS |
| 晋升状态 | `scored=false`，`promotion="none"` |

## §1 一句话结论与判定

在 250 ms 镜像几何下（ceiling = `2e-4 nats/bin`；风险为 NLL，越低越好，负差 = H3 更优）：

- **PLDS-truth PASS**：`median(H3−H1) = −0.01347821438737351 ≤ +2e-4` 且 `median(H3−H4) = −0.009350687354189757 ≤ +2e-4`（3/3 种子 H3−H1 与 H3−H4 均为负）。
- **GLM-truth PASS**：`median(H3−H4) = +0.042005067183935374 ≥ −2e-4`（3/3 种子 H3−H4 均为正，即正确指定的历史 GLM 臂 H4 反而优于错指定潜态臂 H3）。
- 按预冻结三分支逻辑落于 **`plds_pass_and_glm_pass`**：250 ms 下仪器未出现 GLM-truth 幻影；真实数据 250 ms 的 `J2 = H3−H4 = −0.1081 nats/bin` 按冻结协议可采信为跨单元慢潜态窗口的证据。本链仅仿真归因，不重跑/不改动真实数据结果。

## §2 协议、几何与机器复用复核

### 2.1 协议 SHA 与冻结字段

| 核验项 | 结果 |
|---|---|
| 协议文件 SHA-256 重算 | `ca0fcb3420187dd7b92d2f927ada512d3a8d65072e54f8e76dd9660f9a44691f`，与冻结值逐位一致 |
| `geometry` 对照代码常量 | `bin_ms=250, dt=0.25, t_fit_bins=440, t_eval_bins=280, history_lags=4, horizon_bins=8, horizon_max_s=2.0, latent_k=4` 全部一致 |
| `grid` 对照代码常量 | `n_units=20`，PLDS/GLM 种子均为 `101,202,303`，ceiling=`0.0002` 全部一致 |
| 冻结协议改动 | 无（`execution_revisions=[]` 保持原样；执行偏差仅披露在 §5） |

### 2.2 v3 源码参数化审计与 bin250 硬编码重写（逐项）

`m6_1a_machinery_v3.py` 的 H1 EWMA（半衰期网格按 `dt` 换算）、H4 `fit_direct_multistep`、H5N `fit_h5n_direct` / `h5n_predictive_pmf`、`m6_plds._filter_history` / `predictive_count_pmf`、`m6_count_lds_v3.simulate_plds` 均已以 `dt/lags/horizon` 为显式参数，原样导入未改。`m6_1a_gate_a2_v3.py` 中硬编码 50 ms 几何的组件在 sibling 内重写如下：

| 组件 | v3 冻结值/行为（50 ms） | bin250 sibling 参数化 | 理由 |
|---|---|---|---|
| 模块常量 | `DT=0.05, T_FIT=2200, T_EVAL=1400, LAGS=20, H=40` | `DT=0.25, T_FIT=440, T_EVAL=280, LAGS=4, H=8` | 协议冻结几何（同秒数：110 s fit / 70 s eval） |
| 1 s 端点 | `h1s = round(1/dt) = 20` | `h1s = round(1/dt) = 4` | 等式参数化，1 s = 4 × 0.25 s |
| 原点网格 | `N_ORIGINS=24, ORIGIN_SPACING=40` 箱（2.0 s） | `N_ORIGINS=24, ORIGIN_SPACING=8` 箱（2.0 s） | 协议未列该字段；按秒数镜像保持 0–48 s 覆盖 70 s eval 窗口（24 原点 × 2 s） |
| `simulate_glm_panel` | `Xhist` 分配 `(N_UNITS, LAGS)` 却用 `np.vstack([Y[t][None,:], Xhist[:-1]])` 沿行移位；仅因 v3 中 `N_UNITS == LAGS == 20`（方阵耦合）才能运行，且行（时间滞后）与列（单元）索引语义错位 | `Xhist` 保持 `(N_UNITS, LAGS)` 并沿滞后轴移位：`Xhist[:,0]=Y[t]`，`eta_i = a_i + Σ_l W[i,l]·log1p(y_i(t−1−l))` | 恢复 `_glm_truth` 文档化的 per-unit 历史核模型；bin250 下 `N_UNITS=20 ≠ LAGS=4` 时 v3 字面代码直接 `ValueError`（见 §5） |
| `MC_DRAWS=256`、`N_GRID=200` | v3 冻结 | 保持不变 | 属于父协议 MC/计数格点定义，非时间分辨率几何 |
| 评分主体 `gate_score_panel_v3` | 逐字复制 | 仅模块常量随 bin250 取值变化 | 臂（H0/H1/H3/H4/H5N）拟合、seed 流（`seedbase + oi*7919`）、cap 语义不变 |
| 判据 `_verdicts_from_cells` | 逐字复制 | ceiling 与两子门判据不变 | 协议 `criteria` 逐字实现 |

## §3 v3 bin50 归档交叉核验（机器不变性）

用 sibling 的 `crosscheck_v3_bin50()` 读取 `artifacts/magi_hg/m6_1a_v3/a2/` 6 个原始 v3 bin50 cell，以冻结 `m6_1a_gate_a2_v3._verdicts_from_cells` 重聚合，并与 `results/magi_hg/m6_1a_horizon_v3_gate_a2.json` 做 IEEE-754 位级比较（浮点按 `struct.pack(">d")` 位模式，字符串/布尔/整数严格类型与值）：

| 比较字段 | bitwise equal |
|---|---|
| `schema` | true |
| `protocol_sha256` | true |
| `n_seeds` | true |
| `verdicts_v3_fresh` | true |
| `crosscheck_archived_v2` | true |
| `fresh_vs_archived_crosscheck` | true |
| `gate_pass` | true |
| `crosscheck_gate_pass` | true |
| `crosscheck_verdicts_agree` | true |

- 重算归档 v3 bin50：PLDS-truth `median(H3−H1) = −0.004940225561867462`、`median(H3−H4) = −0.0045555114251631945`，PASS；GLM-truth `median(H3−H4) = −0.022810183262952366`，FAIL；`gate_pass=false`。与归档 JSON 逐位一致（`bitwise_exact=true`，`diffs=[]`）。
- v3 bin50 6 个原始 cell SHA-256：
  - `a2_plds_s101.json` `610d29e4791305333b71b98f133908345f53f323d293c3184e98152b356c8dee`
  - `a2_plds_s202.json` `40069e7f58c357f1df1d95cbfb43915d912b984289900497f8a46965ee92256a`
  - `a2_plds_s303.json` `dd27e3c3a9e70f043d3e2078b2925a413cf95229bb2f2c7ce0508ad8ea73e612`
  - `a2_glm_s101.json` `fbb3e1d804c02fab878587b9b01e10f86942c0ededc9ca41606b518ba5524d2f`
  - `a2_glm_s202.json` `6112ad7d950c4aeb72c4219ea0a793f67bd701109cb4faeb45e3d6013aca9f86`
  - `a2_glm_s303.json` `c3d45cb007022570fc6d421e39c3d41c7ae37c0eb24ef38ecfa87439f9fde72a`
- 同时复核冻结 v3 协议 SHA-256 `17729a89e50fea64da3525f46687ae2b88ad95d7e01fcb0dce6fee6f332071ed`，一致。

## §4 bin250 A2 逐 cell 精确结果

### 4.1 逐 cell 端点（1 s 端点 = 前 4 箱，全精度）

| truth | seed | H3−H1 | H3−H4 | H4−H1 | H5N−H3 | EM iters | 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PLDS-truth | 101 | −0.01347821438737351 | −0.009350687354189757 | −0.004127527033183753 | +0.004109887781127863 | 29 | 5.4 |
| PLDS-truth | 202 | −0.015111866859755851 | −0.019612290407961863 | +0.004500423548206012 | +0.003549674223219723 | 50 | 7.3 |
| PLDS-truth | 303 | −0.006072750952504702 | −0.006009492248688186 | −6.325870381651555e−05 | +0.0009839870075036838 | 27 | 5.6 |
| GLM-truth | 101 | −0.00919795600407003 | +0.042005067183935374 | −0.0512030231880054 | −0.023055417166558234 | 44 | 6.8 |
| GLM-truth | 202 | −0.07634003770405262 | +0.0505151340022727 | −0.12685517170632532 | −0.02856663170959628 | 30 | 4.9 |
| GLM-truth | 303 | −0.0023066364726544997 | +0.02686007875210228 | −0.02916671522475678 | −0.017846376356054794 | 47 | 5.4 |

### 4.2 逐 cell 1 s 平均 NLL

| truth | seed | H0 | H1 | H3 | H4 | H5N |
|---|---:|---:|---:|---:|---:|---:|
| PLDS-truth | 101 | 1.2544338629590426 | 1.2493103282035518 | 1.2358321138161783 | 1.245182801170368 | 1.2399420015973062 |
| PLDS-truth | 202 | 1.614063477347204 | 1.58458794777627 | 1.5694760809165142 | 1.5890883713244761 | 1.573025755139734 |
| PLDS-truth | 303 | 1.3307883501075892 | 1.3210365626509482 | 1.3149638116984435 | 1.3209733039471316 | 1.3159477987059471 |
| GLM-truth | 101 | 1.7427170734784658 | 1.7508551949381672 | 1.7416572389340972 | 1.6996521717501618 | 1.718601821767539 |
| GLM-truth | 202 | 2.061581128581374 | 2.0666451414759037 | 1.990305103771851 | 1.9397899697695784 | 1.9617384720622548 |
| GLM-truth | 303 | 1.784047062493053 | 1.786070739578203 | 1.7837641031055484 | 1.7569040243534462 | 1.7659177267494937 |

### 4.3 子门判定（ceiling = 0.0002）

| 子门 | 判据 | 实测中位 | 判定 |
|---|---|---|---|
| PLDS-truth | `median(H3−H1) ≤ +ceiling` 且 `median(H3−H4) ≤ +ceiling` | H3−H1 = **−0.01347821438737351**；H3−H4 = **−0.009350687354189757** | **PASS** |
| GLM-truth | `median(H3−H4) ≥ −ceiling` | H3−H4 = **+0.042005067183935374** | **PASS** |
| 总裁决 | 预冻结三分支 | `plds_pass_and_glm_pass` | **两子门皆 PASS** |

## §5 执行偏差、异常与边界

1. **v3 `simulate_glm_panel` 方阵耦合必须在 bin250 重写（唯一实质性实现偏差）**：v3 冻结代码 `Xhist = np.zeros((N_UNITS, LAGS))` 后用 `np.vstack([Y[t][None,:], Xhist[:-1]])` 沿第 0 轴移位，仅因 v3 中 `N_UNITS=20` 与 `LAGS=20` 相等才未报错，但行（滞后）与列（单元）语义错位。bin250 首次运行 GLM cell 即在 `vstack` 处 `ValueError: ... size 20 ... size 4` 失败（未产生任何归档 cell）。sibling 重写为 `(N_UNITS, LAGS)` 沿滞后轴移位，实现 `_glm_truth` 文档化的 per-unit 核模型；随后全部 6 cell 用最终源码重新运行。因此本门 GLM-truth 使用的是修正后的 per-unit 生成器，与 v3 bin50 的 GLM-truth 面板生成细节并非逐字节同构；v3 bin50 交叉核验只验证归档重聚合不变性，不重跑生成器。
2. **原点网格未在协议 JSON 中显式冻结**：按秒数等效取 `N_ORIGINS=24`、spacing `= 2.0 s = 8 bins`（v3 为 40 bins @ 50 ms）。已记录在 gate JSON 的 `reparameterizations` 字段。
3. **`_glm_truth` 基线参数化保持 v3 字面公式**：`a = log(rates) − log(dt)`，使零历史基线每箱计数均为 `rates ∈ [0.5, 30]`，跨分辨率不变（未改为 Hz 解释），与 v3 代码逐字一致。
4. **数值告警**：GLM-truth cell 运行期间冻结 `m6_1a_machinery_v3.py:110`（`ewma_predict_nll`）产生 `RuntimeWarning: overflow encountered in power/exp` 与 `invalid value encountered in divide`（`np.where` 同时求值两支所致）。已审计全部 6 cell 的 `per_lag`、`mean_nll_1s`、`endpoints_1s` 均为有限值（无 NaN/Inf）；seed 303 单元 14 观测最大值 334（GLM 正历史反馈，N_GRID=200 尾部 cap 语义处理）。
5. **CLI 序列化小修**：首次独立 `crosscheck` 打印时 `archived_gate_path` 为 `Path` 对象导致 JSON 序列化报错（计算本身已通过），改为 `str()` 后重跑 PASS；不影响任何数值与文件。
6. **边界**：纯仿真门，不重跑真实数据、不改 v3 冻结工件、不做 co-smoothing。`scored=false`、`promotion="none"`。

## §6 复现命令与产物

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
printf '%s\n' "101 plds" "202 plds" "303 plds" "101 glm" "202 glm" "303 glm" \
  | xargs -P 4 -n 2 sh -c '.venv/bin/python -u -m experiments.magi_hg_round.m6_1a_bin250_a2 cell "$0" "$1"'
.venv/bin/python -u -m experiments.magi_hg_round.m6_1a_bin250_a2 aggregate
```

- bin250 cell 文件 SHA-256：
  - `a2_plds_s101.json` `9e7fae7b5bcdf8cf0746d6b5cebc64e0a1701014cd0b2e0f81863f0a89e9c362`
  - `a2_plds_s202.json` `025968132c767277331fa6ced4536970ea7bb3bf08e330931d95c93f0221a8eb`
  - `a2_plds_s303.json` `59573479ae9e5ee7ede462ff66878377e16460ff93400a1093cd531dc56b5e7e`
  - `a2_glm_s101.json` `cb109500f9fcf217bb8641dc37003f07aec6b97950446bc42273ac1f8bcd010c`
  - `a2_glm_s202.json` `0ae15774cd6638e13cdb99f6f58b598abc635b1a4f953fb227c11730bdd3cad4`
  - `a2_glm_s303.json` `db608ba7b3c485dbc9c9588c15351482fb50ec36fce0f1d16fa5463cbde1f1bc`
