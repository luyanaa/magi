# MAGI-HG Wave-1 链 B 结果:匹配分辨率(Matched-Resolution)

状态:已执行完成;`scored=false`,`promotion="none"`;未修改任何冻结协议/模块。  
协议:`results/magi_hg/wave1_protocol.json`,SHA-256 执行前重算并核验一致:  
`93afee99ddee88ff2e61b477e72e03e3212fb7db29dc8c4f658985a56369917c`。  
P2 参照协议 `results/magi_hg/p2_cosmoothing_protocol.json` 复核一致:  
`70c6081d7cb09dbc3e874a616d22b3fbd0861220471c4a7775d72807b9ad2828`。

## 1. 结论摘要(evidence-first)

- **预冻结三分支判读:`bin250_native_better`**(主读数与中位次读数一致)。
- 端点为逐动物 `E_MR = risk(bin250 native C4) − risk(B_Aggregate_full)`(risk 为 1 s NLL,越低越好;按冻结公式的“字面 E_MR”):
  - 队列主读数(逐动物对 12 个留出单元取均值,再对 7 动物取汇总):均值 `−4.180e−2`,中位 `−2.595e−2` nats/bin。
  - 对应“原生 250ms 优势” `native_advantage = risk(B_Aggregate_full) − risk(bin250 native C4) = −E_MR_literal`:均值 `+4.180e−2`,中位 `+2.595e−2` nats/bin,远超 `+2e−4` 阈值。
  - 队列敏感性读数(逐动物对 12 个留出单元取中位,再汇总):字面 E_MR 均值 `−2.156e−2`,中位 `−1.135e−2`;原生优势均值 `+2.156e−2`,中位 `+1.135e−2`,同样落在 `bin250_native_better`。
- **异质性如实记录**:逐动物字面 E_MR 均值为正(B-Aggregate 更优)的动物 3/7(DY_009、DY_016、KS043),为负(原生 250ms 更优)的 4/7(CSH_ZAD_025、PL033、PL050、UCLA048);队列原生优势单侧精确 Wilcoxon `p=0.1094`(主读数,未达 0.05)、`p=0.0547`(中位次读数)。因此“原生 250ms 更优”是队列汇总/中位与幅度结论,并非 7/7 一致方向。
- **B-Aggregate 是否优于 C0**:队列主读数 `risk(C0) − risk(B_Aggregate_full)` 均值为 `+1.219e−1`,中位 `+1.155e−1` nats/bin(5/7 动物为正,单侧 Wilcoxon `p=0.0391`);两个动物为负(CSH_ZAD_025 `−6.258e−2`,UCLA048 `−6.512e−2`)。因此不触发 `no_coarse_info` 分支:总体上 bin50 潜态在 250 ms 尺度仍优于静态 C0,但不及原生 bin250 拟合。
- **仿真校准聚合损失地板**:在重生成的 P2 `S_PLDS` 面板(种子 101/202/303,面板 SHA 与归档逐位一致)上:
  - `p2_panel_split50` 构造的聚合损失地板(逐种子 `native_advantage` 均值的中位):`+9.083e−3` nats/bin(绝对幅度中位 `9.083e−3`);
  - `time_consistent_refinement` 敏感性构造:`+5.806e−3` nats/bin(绝对幅度中位 `5.806e−3`);
  - 真实数据的队列中位原生优势 `+2.595e−2` 大于两个仿真地板(分别超出 `+1.687e−2` 与 `+2.014e−2`),且超过阈值 `2e−4`;故纯聚合损失不足以解释真实差距,判读为“250ms 拟合捕获了 50ms 拟合遗漏的结构”为主,同时保留聚合损失的次要贡献。
- 留出掩蔽次读数与全数据主读数方向一致:逐动物 `E_MR_masked = risk(C3) − risk(B_Aggregate_masked)` 的队列幅度仍以负值为主(CSH/PL033/PL050/UCLA 为负,DY_009/DY_016/KS043 为正),整体与主读数一致。

### 符号约定(冻结文本中的方向冲突说明)

P2 中 `risk_*_per_heldout_unit` 是 1 s 平均负对数预测概率(NLL,越低越好)。按冻结协议字面公式
`E_MR_literal = risk(bin250 native C4) − risk(B_Aggregate_full)`,
若原生 250ms 更优,则其 risk 更低,故 `E_MR_literal` 应为**负**。然而冻结协议解释文本将 “E_MR ≥ +2e−4” 写作 “bin250_native_better”。为不丢失信息,本报告与结果 JSON 同时给出两种符号:

- `E_MR_literal = risk(C4) − risk(B_Aggregate)`;
- `native_advantage = risk(B_Aggregate) − risk(C4) = −E_MR_literal`(正值 = 原生 250ms 更优)。

分支判读按冻结分支的语义方向使用 `native_advantage ≥ +2e−4 → bin250_native_better`,`|E_MR_literal| ≤ 2e−4 → information_equivalent`,`risk(C0) ≤ risk(B_Aggregate)(即 C0−Bagg ≤ 0) → no_coarse_info`,并在结果 JSON 的 `interpretation.sign_note` 中记录该符号说明。

## 2. 数据与方法

### 2.1 零重拟合资产

- bin50 归档 PLDS 参数:`artifacts/magi_hg/m6_1a/bin50/<animal>_m61a_fitmeta.json` → `plds_fit_path`(每个动物均重算 SHA-256 并与 fitmeta 一致);模型几何 `dt=0.05 s`,`lags=20`,`K=4`。
- bin50 与 bin250 计数面板均来自 v3 数据族;逐动物核验 `bin250(720×n) == bin50(3600×n).reshape(720,5,n).sum(axis=1)` 严格整数相等(7/7 为 `True`)。
- bin250 参照臂 C0/C1/C2/C3/C4 从 `results/magi_hg/p2_cosmoothing_real_cells/<animal>_bin250_cell.json` 逐位读取,不重跑;逐臂与归档 NPZ 的 `risk1_*` 逐位比对全部一致(7/7 动物 × 5 臂),`nll→risk` 的浮点归约差异仅 ≤`5.33e−15`。
- 评分面与 P2 bin250 完全同网格:48 个原点(绝对 bin 480,484,…,668;即 120–167 s 每秒一个原点),8 个 250 ms 视野箱,1 s 端点取前 4 箱。

### 2.2 B-Aggregate 构造

- 全数据主臂:bin50 因果滤波推进到每个 250 ms 箱边界:边界时间 `origin_s` 对应 bin50 边界下标 `20·origin_s = 5·r0_250`(最大 3340 个 50 ms 步;每个 250 ms 箱恰为 5 个 50 ms 步);取边界前一步的滤波后验 `(m, P)`。
- MC 复合 Poisson 预测 pmf:从边界后验抽 `S=256` 条潜态轨迹 `z0 ~ N(m,P)`;按 bin50 动力学 `(A,Q)` 以 50 ms 步长前滚 `5×8=40` 步(`z ← A z + chol(Q)ε`,每步 256×k 正态);每个 250 ms 箱内 5 个 50 ms 的 Poisson 速率求和(条件于轨迹,Poisson 叠加),再对 256 条轨迹取混合,用 `m6_plds._mixture_pmf` 在 `0..200` 格点上计算,末格 `200` 为尾事件 `{N ≥ 200}`。每原点单一 RNG,种子流为 `90601 + oi·7919`(与 P2 v3 种子流模式一致),抽样次序在结果 JSON 中逐步记录。
- 留出掩蔽次臂:与 P2 C3 同构,对每个留出单元 `j` 用 `p2.filter_history_masked`(bin50 几何,`dt=0.05`,掩蔽 `j` 的发射项)滤波到边界,再对 `j` 做同构 MC 单单元 250 ms 聚合预测。
- 端点:
  - 主:`E_MR = risk(bin250 native C4) − risk(B_Aggregate_full)`;同时报告 `risk(C0) − risk(B_Aggregate_full)`;逐动物均值和逐单元中位双读数。
  - 次:`risk(C3) − risk(B_Aggregate_masked)`、`risk(C0) − risk(B_Aggregate_masked)`、`risk(C4) − risk(B_Aggregate_masked)`。

### 2.3 仿真校准

- P2 `S_PLDS` 面板未持久化为 npy;按 P2 完全相同种子/生成器(`p2._sim_generate("S_PLDS", seed)=m6_1a_bin250_a2._plds_truth(default_rng(seed)) + m6_count_lds_v3.simulate_plds(seed+7)`)重生成 250 ms 面板(720×20),三颗种子 101/202/303 重算面板 SHA-256 与归档 `sim_S_PLDS_s*.json` 的 `panel_sha256` 逐位一致;并重跑 P2 原生 bin250 五臂(相同 `fit_plds` 种子与 MC 种子流),与归档 sim cell 的 `risk_1s_per_heldout_unit`、`risk_1s_mean/median` 逐位一致(3/3)。
- 因 B-Aggregate 需要 50 ms 拟合与 50 ms 计数,使用两个同源构造量化聚合损失地板:
  1. **主构造 `p2_panel_split50`**:对归档 S_PLDS 250 ms 面板的每个计数按等概率 `1/5` 做多项稀疏拆分到 5 个 50 ms 箱(拆分种子 `seed+211`,拆分面板 SHA 记录;5 箱和与原面板严格相等),在 50 ms 面板前 2200 箱上拟合 bin50 PLDS(`K=4, dt=0.05`,与 P2 同 EM 配置),再在归档 250 ms 面板同一 24×8 原点网格上跑同构 B-Aggregate,与归档原生 C4/C0 风险比较。
  2. **敏感性构造 `time_consistent_refinement`**:从同一 S_PLDS 真值参数构造时间一致的 50 ms 细化(`A50=A250^(1/5)`,`Q50` 满足五步协方差和 = `Q250`,残差 ≤`1.44e−15`/`6.94e−18`),模拟 3600×20 的 50 ms 计数并 5→1 汇总为 250 ms;分别原生拟合 bin50 与 bin250 PLDS 后同网格评分。两种构造均给出同量级的小地板(见下表)。

## 3. 门禁结果

| 门 | 结果 | 证据 |
|---|---|---|
| G-DATA | 7/7 PASS | wave1 协议 SHA 重算一致;P2 协议 SHA 复核;bin50 fitmeta/PLDS fit SHA 逐动物复核(7/7);`bin250 == sum5(bin50)` 严格整数相等(7/7);参考 JSON/NPZ 文件 SHA 记录;sim 面板重生成 SHA 与归档一致(3/3) |
| G-CAUSAL | 7/7 PASS | 选定原点 `[0,23,47]` 之后计数扰动:全数据状态/预测 NLL 与掩蔽单元状态/预测 NLL 逐位不变,最大绝对差全为 `0.0`;留出单元全时段扰动:12×7 掩蔽状态序列与派生预测逐位不变;非掩蔽对照全数据滤波确实改变;`G-MASK` 合成的掩蔽滤波单测 7/7 PASS |
| G-FIN | 7/7 PASS | 全部新臂 NLL、滤波序列、PLDS 参数有限;PMF 行和偏差最大 `1.55e−15` |
| G-CROSSCHECK | 7/7 PASS | 参照 C0–C4:JSON 与归档 NPZ 逐臂逐位一致(`risk1` 与均值/中位),`nll→risk1` 归约最大差 ≤`5.33e−15`;sim 侧 P2 原生五臂重算逐位一致(3/3) |

## 4. 逐动物 E_MR 表

风险为 1 s NLL(越低越好),数值单位 nats/bin。`E_MR_lit = risk(C4) − risk(B-Agg full)`;`native_adv = risk(B-Agg full) − risk(C4) = −E_MR_lit`(正=原生 250ms 更优);`C0−Bagg` 正=B-Aggregate 优于 C0;最后一组为留出掩蔽次读数 `risk(C3) − risk(B-Agg masked)`。

| 动物 | C0 risk | C4 risk | B-Agg full risk(mean/med) | E_MR_lit mean | E_MR_lit med | native_adv mean | native_adv med | C0−Bagg mean | C0−Bagg med | masked E_MR(C3−Bagg) mean | masked med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSH_ZAD_025 | 1.8466 | 1.7813 | 1.9092 / 1.8354 | −1.279439e−01 | −6.966137e−02 | +1.279439e−01 | +6.966137e−02 | −6.258293e−02 | −6.918332e−02 | −1.241866e−01 | −6.832125e−02 |
| DY_009 | 1.3896 | 1.1914 | 1.1780 / 1.2709 | +1.340422e−02 | +2.247597e−03 | −1.340422e−02 | −2.247597e−03 | +2.115875e−01 | +2.079537e−01 | +2.061334e−02 | +2.704609e−03 |
| DY_016 | 2.0564 | 1.9490 | 1.9409 / 2.2505 | +8.189686e−03 | −1.134804e−02 | −8.189686e−03 | +1.134804e−02 | +1.155497e−01 | +9.828870e−02 | +7.842121e−03 | −1.157899e−02 |
| KS043 | 1.1397 | 0.9826 | 0.9823 / 0.7288 | +2.768725e−04 | +7.554458e−03 | −2.768725e−04 | −7.554458e−03 | +1.573971e−01 | +8.088554e−03 | +8.814312e−03 | +9.604749e−03 |
| PL033 | 1.7706 | 1.6542 | 1.6801 / 1.5963 | −2.594711e−02 | −3.159830e−03 | +2.594711e−02 | +3.159830e−03 | +9.045888e−02 | +4.721778e−02 | −2.775925e−02 | −2.838139e−03 |
| PL050 | 2.3623 | 1.8921 | 1.9563 / 2.0272 | −6.423244e−02 | −2.687654e−02 | +6.423244e−02 | +2.687654e−02 | +4.059915e−01 | +9.640680e−02 | −6.613193e−02 | −3.431928e−02 |
| UCLA048 | 1.1147 | 1.0834 | 1.1798 / 1.1275 | −9.634359e−02 | −4.970684e−02 | +9.634359e−02 | +4.970684e−02 | −6.512466e−02 | −2.593468e−02 | −9.613934e−02 | −4.930893e−02 |

### 队列汇总

| 读数 | E_MR_lit 均值 | E_MR_lit 中位 | native_adv 均值 | native_adv 中位 | C0−Bagg 均值 | C0−Bagg 中位 | E_MR_lit 正/负动物数 | 原生优势 Wilcoxon 单侧 p | 分支 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 主(逐动物对 12 留出单元求均值) | −4.179947e−02 | −2.594711e−02 | +4.179947e−02 | +2.594711e−02 | +1.218967e−01 | +1.155497e−01 | 3 / 4 | 0.1094 | `bin250_native_better` |
| 敏感性(逐动物对 12 留出单元求中位) | −2.156437e−02 | −1.134804e−02 | +2.156437e−02 | +1.134804e−02 | +5.183394e−02 | +4.721778e−02 | 2 / 5 | 0.0547 | `bin250_native_better` |

## 5. 仿真校准:S_PLDS 聚合损失地板

S_PLDS 归档面板重生成 SHA 逐位一致:`s101 8f37fb62…`, `s202 34882e81…`, `s303 0d948d1f…`(完整 SHA 见各 sim cell JSON);P2 原生五臂重算逐位一致(3/3)。表中为 12 个留出单元上的风险均值与差值(均值口径;括号中为逐单元中位口径的 native_adv)。

| 构造 | 种子 | C4 risk | B-Agg risk | C0 risk | native_adv mean (med) | C0−Bagg mean |
|---|---:|---:|---:|---:|---:|---:|
| `p2_panel_split50` | 101 | 1.124971 | 1.129073 | 1.135947 | +4.102e−03 (+1.916e−03) | +6.874e−03 |
| `p2_panel_split50` | 202 | 1.656767 | 1.665850 | 1.697020 | +9.083e−03 (+9.45e−04) | +3.117e−02 |
| `p2_panel_split50` | 303 | 1.375246 | 1.391042 | 1.401543 | +1.5796e−02 (+5.838e−03) | +1.050e−02 |
| `time_consistent_refinement` | 101 | 1.148398 | 1.144016 | 1.144650 | −4.382e−03 (−3.169e−03) | +6.339e−04 |
| `time_consistent_refinement` | 202 | 1.711418 | 1.717224 | 1.773799 | +5.806e−03 (−3.715e−03) | +5.657e−02 |
| `time_consistent_refinement` | 303 | 1.390960 | 1.398687 | 1.485378 | +7.727e−03 (−3.329e−03) | +8.669e−02 |
| **地板汇总** |  |  |  |  | `split50` 中位 **+9.083e−03**;`refinement` 中位 **+5.806e−03** |  |

比较:真实队列中位原生优势 `+2.595e−02`(均值 `+4.180e−02`)大于两个仿真地板(超出 `split50` 地板 `+1.687e−02`,超出 `refinement` 地板 `+2.014e−02`),亦大于 `2e−4` 判读阈值。因此真实差距不能仅由聚合损失解释。

## 6. 预冻结三分支判读

- **`bin250_native_better`**(与冻结分支语义一致:原生 bin250 C4 显著优于 B-Aggregate;主/中位双读数均一致,且超过 `±2e−4` 带宽)。
- 备选分支排除:`information_equivalent` 不成立(原生优势中位 `+2.595e−02`、均值 `+4.180e−02`,远超 `2e−4`);`no_coarse_info` 不成立(B-Aggregate 在队列主读数上优于 C0:队列中位 `C0−Bagg=+1.155e−01`,5/7 动物为正,Wilcoxon `p=0.0391`)。
- **解释(区分聚合损失)**:仿真地板仅约 `5.8e−3`–`9.1e−3` nats/bin,真实原生优势中位 `2.59e−2` / 均值 `4.18e−2` 明显超出该地板,支持“250ms 拟合捕获了 50ms 拟合遗漏的共享结构(图景 i)”而非纯聚合损失。由于存在 3/7 动物方向相反(尤其 DY_009、DY_016、KS043 的 B-Aggregate 风险略低)与 Wilcoxon 未达 0.05,结论应作为队列中位/均值幅度证据而非 7/7 一致方向结论,负向/异质结果已如实归档。
- 留出掩蔽次读数未改变主方向,已在每个动物 cell JSON 与 NPZ 中归档。

## 7. 复现与产物

- 脚本:`experiments/magi_hg_round/wave1_matched_resolution.py`(SHA-256 `c204aed4fc45c9a456c89735c10d407eed93716e1364765539e5fffe631d5202`)。
- 汇总结果:`results/magi_hg/wave1_matched_resolution_score.json`(SHA-256 `a490d728dc5597855aef1de84d4e6ff38ac3a702a5025d037a1ec62f1980af85`)。
- 逐动物 + 仿真 cell:`results/magi_hg/wave1_matched_resolution_cells/`:
  - `<animal>_matched_resolution_cell.json` + `_scores.npz`(7 动物);
  - `sim_S_PLDS_s{101,202,303}_matched_resolution_cell.json` + `_scores.npz`;
  - `sim_calibration_summary.json`。
- 复现命令(工作目录为仓库根;建议并行 ≤4 worker,`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`):
  - `.venv/bin/python -u -m experiments.magi_hg_round.wave1_matched_resolution check`
  - `.venv/bin/python -u -m experiments.magi_hg_round.wave1_matched_resolution real-cell <animal>`
  - `.venv/bin/python -u -m experiments.magi_hg_round.wave1_matched_resolution sim-cell <101|202|303>`
  - `.venv/bin/python -u -m experiments.magi_hg_round.wave1_matched_resolution real-aggregate`(内部生成 sim 汇总并写 score JSON)。
- 纪律:`scored=false`;`promotion="none"`;冻结文件未修改;负结果与异质性如实归档。
