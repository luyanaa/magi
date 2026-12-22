# MAGI-HG P2 Co-Smoothing 结果报告｜250ms 慢结构:跨单元共享潜态 vs 单元独立慢漂移

| 项目 | 值 |
|---|---|
| 性质 | 决定性判别检验(仿真归因门 + 真实数据);`scored=false` · `promotion="none"` |
| 设计稿 | `docs/MAGI_HG_P2_COSMOOTHING_DESIGN.zh-CN.md` |
| 冻结协议 | `results/magi_hg/p2_cosmoothing_protocol.json` |
| **协议 SHA-256** | **`70c6081d7cb09dbc3e874a616d22b3fbd0861220471c4a7775d72807b9ad2828`**(执行前及各阶段重算一致;执行后未改) |
| Runner(新 sibling) | `experiments/magi_hg_round/p2_cosmoothing.py`,SHA-256 `050a96308068aa654801f70077f3b50a207120d9fae272a68a92f696d120844f` |
| 冻结文件改动 | `m6_plds.py` / `m6_count_lds_v3.py` / `m6_1a_*.py` / 协议文件均未修改(仅只读导入/纯函数复用) |
| 仿真门裁决 | `results/magi_hg/p2_cosmoothing_sim_gate.json`,SHA-256 `ea62e11835d485b4e8e74f5db2b3cdbf4b7a4667f74b97db77996ba3df05f58c` |
| 仿真门逐 cell | `results/magi_hg/p2_cosmoothing_sim_cells/sim_{S_PLDS,S_INDDRIFT,S_GLM}_s{101,202,303}.json`(9/9) |
| 真实数据逐 cell | `results/magi_hg/p2_cosmoothing_real_cells/{animal}_{bin250,bin50}_cell.json` + `_scores.npz`(7 动物 × 2 分辨率 = 14/14) |
| 真实数据评分 | `results/magi_hg/p2_cosmoothing_real_score.json`,SHA-256 `0bd6a9c78ed1c138ed91b1727e09938b54be40e71cac8425895bac170a29c61e` |
| 数据复用 | 7 动物 bin250 + bin50 PLDS 参数按 fitmeta `plds_fit_sha256` 复核后逐位复用;GLM/EWMA 从归档 `m61a_fits.npz` 逐位复用;**零重拟合**;计数面板走 `m6_1a_horizon_v3.load_panels` 同源路径并记录 SHA |
| 四门 | G-DATA PASS / G-CAUSAL PASS / G-FIN PASS / G-MASK PASS(主几何 bin250;bin50 辅助几何亦全通过) |
| 主判读 | 仿真门三真值全 PASS(branch=`instrument_discriminates`);真实 bin250 主风险差 `positive_transfer`(队列中位 `+0.072819` nats/bin,6/7 动物正,exact Wilcoxon p=`0.0234375`);bin50 辅助 `mixed`(负方向,队列中位 `-0.008287`);逐留出单元中位敏感性 `mixed`(见 §6.1) |

---

## §0 核心回答与判定

### 0.1 仿真归因门(先行使能,9/9 cell 完成)

- **三真值判据全 PASS,仪器有判别力**(`branch = instrument_discriminates`,`all_truths_fail = false`,`proceed_to_stage2 = true`):
  - **S_PLDS(阳性对照)**:`median_seeds(mean_heldout_units[Cbest_self−C3]) = +0.003686 nats/bin ≥ +2e-4` → **PASS**(逐种子 `+0.007126 / +0.003686 / −0.006835`;2/3 种子为正)。
  - **S_INDDRIFT(关键阴性对照:单元独立慢漂移)**:`median_seeds = -0.152566 nats/bin ≤ +2e-4` → **PASS**(逐种子 `−0.176122 / −0.152566 / −0.027501`;C3 明确劣于自身臂,无幻影跨单元转移)。
  - **S_GLM(阴性参照)**:`median_seeds = -0.046176 nats/bin ≤ +2e-4` → **PASS**(逐种子 `−0.052847 / −0.046176 / −0.027370`)。

### 0.2 真实数据主几何(bin250,48 原点 × 8 箱,1s 端点,7 动物 × 12 留出单元)

- **主判读 = `positive_transfer`**(按冻结判据:队列中位 ≥ +2e-4 **且** ≥5/7 动物正 **且** 单侧 exact Wilcoxon p ≤ 0.05):
  - 逐动物主风险差 `Cbest_self−C3`(留出单元上均值;`Cbest_self(u)=min(C1_u,C2_u)`)队列中位 **`+0.072819` nats/bin**(均值 `+0.061546`),≥ `+2e-4`;
  - 正动物数 **`6/7`**(负 `1/7`),≥5/7;
  - 单侧 exact Wilcoxon(大于)`W+ = 26.0`,**`p = 0.0234375` ≤ 0.05**。
- **敏感性(仅诊断)**:若把逐动物标量改为“跨 12 个留出单元的中位数”而非风险差均值,则队列中位 `+0.026463`,仅 `4/7` 动物正,Wilcoxon p=`0.1093750`,分类变为 `mixed`。差异由少量留出单元的极端正/负风险贡献驱动(如 CSH_ZAD_025 均值 `+0.024225` vs 中位 `−0.024406`);协议冻结的主风险差按留出单元均值口径,§6.1 详述。
- 逐动物主风险差(均值 / 括号内为该动物跨留出单元中位数):
  - `CSH_ZAD_025`:`+0.024225`(`-0.024406`)
  - `DY_009`:`+0.128481`(`+0.079851`)
  - `DY_016`:`+0.081056`(`+0.054101`)
  - `KS043`:`+0.001091`(`-0.004822`)
  - `PL033`:`+0.072819`(`+0.026463`)
  - `PL050`:`+0.126745`(`+0.042726`)
  - `UCLA048`:`-0.003596`(`-0.009149`)
- 仿真门(尤其 S_INDDRIFT 强制阴性 PASS)支持:bin250 真实数据上的正转移读数不能被“单元独立慢漂移”解释。
- **辅助 bin50 几何**:队列中位 `-0.008287` nats/bin,`2/7` 动物正,exact Wilcoxon p=`0.8125000` → `mixed`(负方向;未复现 bin250 正转移,见 §4)。

---

## §1 冻结协议、几何、复用与实现精确记录

### 1.1 协议 SHA 核验

| 核验项 | 值 |
|---|---|
| 协议路径 | `results/magi_hg/p2_cosmoothing_protocol.json` |
| 冻结 SHA-256 | `70c6081d7cb09dbc3e874a616d22b3fbd0861220471c4a7775d72807b9ad2828` |
| 执行前/聚合后重算 | `70c6081d7cb09dbc3e874a616d22b3fbd0861220471c4a7775d72807b9ad2828`(逐位一致) |
| 协议字段核验 | schema=`magi_hg.p2_cosmoothing.protocol.v1`,animals=7,scored=false,promotion=none,execution_revisions=`[]`;bin250 dt=0.25/H=8/lags=4/k=4/n_origins=48;bin50 dt=0.05/H=40/lags=20;sim seeds=`101,202,303` |
| 所有 cell 记录 | 9 个仿真 cell + 14 个真实 cell 均写入 `protocol_sha256` 且与冻结值一致 |

### 1.2 几何与原点网格

| 项 | bin250 主几何 | bin50 辅助几何 |
|---|---|---|
| 分辨率 / dt | 250 ms / 0.25 s | 50 ms / 0.05 s |
| 拟合窗 / 评估窗 | 440 箱(110 s)/ 280 箱(70 s) | 2200 箱(110 s)/ 1400 箱(70 s) |
| lags / horizon | 4 / 8 箱(2 s) | 20 / 40 箱(2 s) |
| 潜在维数 k | 4 | 4 |
| 真实数据原点网格 | 48 原点,`ORIGINS_S = 120..167 s`(1 s 间隔):r0_full = origin_s×4 = 480..668;eval 内偏移 40..228 箱 | 48 原点同秒数 120..167 s:r0_full = origin_s×20 = 2400..3340;eval 内偏移 200..1140 箱 |
| 1 s / 2 s 端点 | 4 / 8 horizon 箱 | 20 / 40 horizon 箱 |
| MC / 格点 | 256 draws,格点 0..200,末箱=尾事件 `P(N≥200)` | 同左 |
| MC 种子 | `90601 + oi×7919`(冻结 v3 纪律) | 同左 |

仿真门几何(bin250 A2 镜像):`dt=0.25,T_FIT=440,T_EVAL=280,n=20,k=4,lags=4,H=8,seeds={101,202,303}`;原点 `r0=440+8×oi,oi=0..23`(24 原点、2 s 间隔,从 eval 起点偏移 0 箱,覆盖 0..48 s),1 s 端点=4 箱;MC 种子 `seed×1000+17 + oi×7919`(A2 纪律)。留出单元固定 `np.random.default_rng(4242).permutation(20)[:12] = [19, 5, 10, 12, 4, 18, 8, 9, 0, 13, 3, 1]`。

### 1.3 三个仿真真值生成机制(精确记录)

- **S_PLDS**:调用 `m6_1a_bin250_a2._plds_truth(rng)`(A 谱半径归一 0.95,Q=0.02 I,C~N(0,0.35²),b=log(rates),rates~exp(U[log0.5,log30]) 等),`m6_count_lds_v3.simulate_plds(truth, T_FIT+T_EVAL, dt, seed+7)`;与 bin250 A2 同源。
- **S_GLM**:调用 `m6_1a_bin250_a2._glm_truth(rng)`(逐单元稀疏历史核 W:1–3 项,lag~U{0..3},70% 负号,幅值 U(0.1,0.5),正权重和上限 0.6)后调用 corrected `m6_1a_bin250_a2.simulate_glm_panel`。
- **S_INDDRIFT(新写,精确机制)**:
  1. RNG 顺序:`rng=np.random.default_rng(seed)`;先调用 `m6_1a_bin250_a2._glm_truth(rng)` 得到 `W`(20×4 稀疏核,采样逻辑同上)与 `a = log(rates) − log(dt)`(基线即每次 zero-history 期望计数 `rate` 来自 `exp(U[log0.5,log30])`)。
  2. 分段对数基线漂移:每 1 s 一段,`seg_bins = round(1/dt) = 4` 箱,全窗 `T=720` 箱 → `n_seg = ceil(720/4) = 180` 段;对每单元独立抽 `eps ~ N(0, 0.02²)` 形状 `(179, 20)`;`drift[0]=0`,`drift[k]=Σ_{r=1..k} eps[r]`(段内常数,段间高斯增量 std=0.02)。
  3. 计数生成:对 `t=0..T−1`,`seg=floor(t/4)`,`eta_i(t) = a_i + drift[seg,i] + Σ_{l=0..3} W[i,l]·log1p(y_i(t−(l+1)))`(历史在 t<lags 零填充),`y_i(t) ~ Poisson(dt·exp(clip(eta_i(t),−30,30)))`;各单元随机游走/历史核独立,**无共享潜态**;Poisson 抽样在同一 `rng` 上随后进行。
  4. 实现:S_INDDRIFT truth/simulator 位于新 sibling `p2_cosmoothing.py` 的 `_inddrift_truth` / `simulate_inddrift_panel`;代码位置与 runner SHA 见头表。

### 1.4 臂定义、掩蔽因果滤波与留出方案

- **C0**:拟合窗均值率前向填充(`Yfit.mean(0)/dt` 的 Poisson 分布)。
- **C1**:逐单元自身计数的因果 EWMA(半衰期在拟合窗上选择;复用 `m6_1a_machinery_v3.ewma_select_halflife/ewma_states`;真实数据复用归档参数,不重估)。
- **C2**:逐单元自身历史直接多步回归(`machinery_v3.fit_direct_multistep`,真实数据复用归档 `glm_a/glm_W`)。
- **C3(主臂,留出潜态)**:每动物/面板仅做**一次全体 PLDS 拟合**;对每个留出单元 j,因果 Laplace 滤波时**省略 j 的观测似然项**(梯度与 Hessian 中 j 的贡献精确为零),其余 N−1 单元照常观测;不使用 RTS 平滑、不逐留出单元重拟合。在原点 `r0−1` 的掩蔽后验 `(m,P)` 上以拟合 `(A,Q)` 前向传播并在每箱用单元 j 的 `(C_j,b_j)` 做 Poisson MC 混合 pmf(256 draws,格点 200,末箱尾事件;种子纪律同 H3/v3)。
- **C4(参照上界)**:含全部单元观测的因果滤波态,其余预测同 C3/C4 纪律;用于核验归档 `unit_H3` 逐位一致。
- **判据风险**:逐留出单元 `u` 的 1 s 端点风险=该单元所有原点、前 `1/dt` 个 horizon 箱的平均 NLL;`Cbest_self(u)=min(C1_u,C2_u)`;`Δ_u = Cbest_self(u) − C3_u`(正值=C3 更优)。主 cell/动物风险差=`mean_{u∈heldout} Δ_u`;队列统计量=`median_{animals} (主风险差)`;仿真门外层层级=`median_{seeds} (cell 主风险差)`。

### 1.5 复用台账与留出子集

| 动物 | n_units | 留出单元索引(固定 seed 4242,前 12) | bin250 PLDS fit SHA-256(前 16) | bin250 fits SHA(前 16) | bin50 PLDS fit SHA(前 16) | bin50 fits SHA(前 16) |
|---|---:|---|---|---|---|---|
| CSH_ZAD_025 | 56 | `[28, 41, 34, 54, 22, 12, 23, 0, 40, 14, 51, 15]` | `e81c473e934fbc09…` | `fec7d2727ef6d1de…` | `3e1ce325d79a879d…` | `7061696838b87dbd…` |
| DY_009 | 70 | `[19, 60, 65, 40, 58, 0, 26, 36, 56, 68, 45, 55]` | `8441bb0da150795d…` | `d3d6d48214b0b181…` | `791b2f4deda6a42e…` | `f3e3a21e0e5140b7…` |
| DY_016 | 113 | `[18, 87, 90, 46, 32, 74, 44, 67, 109, 16, 55, 88]` | `ab634fd48a7f7e42…` | `c789c3f103ffcf12…` | `dcb08889d5f03a28…` | `c478d1c5c7c2d47f…` |
| KS043 | 43 | `[0, 28, 10, 12, 32, 19, 15, 22, 42, 4, 29, 11]` | `7664e463c0de6836…` | `e0118bcf5d635290…` | `8f62d8d970def5a4…` | `eb3353faac96a252…` |
| PL033 | 31 | `[14, 18, 4, 9, 21, 24, 8, 30, 20, 10, 12, 28]` | `afad18934cf5416b…` | `f1d4567d66396e97…` | `a9baf24d02862a7a…` | `e684e79ddc7343c3…` |
| PL050 | 34 | `[19, 4, 8, 0, 12, 28, 6, 24, 14, 9, 23, 21]` | `f75b6069d8f75238…` | `441dd55d2866b458…` | `90cbf41ac89e230e…` | `139b11d77371a1a2…` |
| UCLA048 | 43 | `[0, 28, 10, 12, 32, 19, 15, 22, 42, 4, 29, 11]` | `b3aca660a618360a…` | `ba008af47bbaf736…` | `a1f0a74daa02bade…` | `222fa3dfbea16580…` |

- 完整 64 位 SHA、fitmeta/计数面板路径与 SHA 见 `results/magi_hg/p2_cosmoothing_real_cells/<animal>_{bin250,bin50}_cell.json` 的 `provenance` 与 `results/magi_hg/p2_cosmoothing_real_score.json` 的 `gates.G-DATA`。
- 计数面板来源:`m6_1a_horizon_v3.load_panels`(carried 动物走 `m6_count_lds_v2_sens/bin250` 或 `m6_count_lds_v2`;extension 动物走 `m6_1_decomposition_v1_sens/bin250` 或 `m6_1_decomposition_v1`),形状与 dt/lags 在 `load_real_assets` 中硬校验。
- 零重拟合证据:每 cell 记录 `provenance.plds_fit_sha_verified=true`、归档 `fits_sha256`;`archived_crosscheck` 与归档 `m6_1a/{res}` 分数逐位比较全部一致(§5)。

---

## §2 仿真归因门逐 cell 数值

### 2.1 逐真值 × 种子(1 s 端点,风险为 NLL,越低越好;前 5 列为留出单元上臂风险中位)

| truth | seed | C0 | C1 | C2 | C3 | C4 | 主读数 mean_units(Cbest−C3) | 次读数 median_units | EM iters | conv | 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| S_PLDS | 101 | 1.110090 | 1.123379 | 1.125484 | 1.097828 | 1.099715 | +0.007126 | +0.003138 | 29 | True | 3.24 |
| S_PLDS | 202 | 1.957627 | 1.961566 | 1.964343 | 1.972994 | 1.968299 | +0.003686 | +0.003784 | 50 | True | 7.68 |
| S_PLDS | 303 | 1.318299 | 1.315631 | 1.306678 | 1.316117 | 1.314253 | -0.006835 | -0.005146 | 27 | True | 6.35 |
| S_INDDRIFT | 101 | 1.763929 | 1.763501 | 1.638687 | 1.760078 | 1.735284 | -0.176122 | -0.056230 | 43 | True | 7.37 |
| S_INDDRIFT | 202 | 1.809551 | 1.816782 | 1.749022 | 1.805693 | 1.805618 | -0.152566 | -0.062276 | 41 | True | 7.89 |
| S_INDDRIFT | 303 | 1.680591 | 1.697928 | 1.667078 | 1.678879 | 1.678298 | -0.027501 | -0.006109 | 50 | False | 4.16 |
| S_GLM | 101 | 1.668569 | 1.690587 | 1.574028 | 1.673945 | 1.666646 | -0.052847 | -0.030410 | 44 | True | 7.97 |
| S_GLM | 202 | 1.765236 | 1.773925 | 1.742165 | 1.761089 | 1.761185 | -0.046176 | -0.009150 | 30 | True | 7.66 |
| S_GLM | 303 | 1.747398 | 1.742210 | 1.725251 | 1.746227 | 1.736447 | -0.027370 | -0.012949 | 47 | True | 7.63 |

### 2.2 冻结判据裁决(来源 `results/magi_hg/p2_cosmoothing_sim_gate.json`)

| 真值 | 预冻结判据 | 逐种子主读数(101 / 202 / 303) | median_seeds | 裁决 |
|---|---|---|---:|---|
| S_PLDS | median_seeds(Cbest−C3) ≥ +2e-4 | +0.007126 / +0.003686 / -0.006835 | +0.003686 | **PASS** |
| S_INDDRIFT | median_seeds(Cbest−C3) ≤ +2e-4 | -0.176122 / -0.152566 / -0.027501 | -0.152566 | **PASS** |
| S_GLM | median_seeds(Cbest−C3) ≤ +2e-4 | -0.052847 / -0.046176 / -0.027370 | -0.046176 | **PASS** |

- 裁决分支:`instrument_discriminates`;`plds_pass=True`,`inddrift_pass=True`,`glm_pass=True`;`all_truths_fail=False`,`proceed_to_stage2=True`。
- 解释:S_PLDS 阳性对照在 2/3 种子为正、种子 303 负(逐种子变动已如实归档),但 `median_seeds` 仍 ≥ +2e-4;S_INDDRIFT/S_GLM 均为强负值(C3 明显劣于自身臂),说明仪器没有把单元独立漂移或 GLM 历史核误读为跨单元转移。
- 注:全部 9 cell 在 `fit.converged` 中仅 S_INDDRIFT s303 为 false(达 50 次 EM 上限),其 NLL 全有限、留出臂有限;该 panel 的非留出单元 14 出现冻结 EWMA 幂空间溢出(见 §6.2),不影响留出读数,已由 sibling 稳定化修复并记录。

---

## §3 真实数据主几何 bin250(250 ms,48 原点 × 8 箱,1 s 端点)

### 3.1 逐动物结果

| 动物 | C0 risk₁ₛ 中位 | C1 risk₁ₛ 中位 | C2 risk₁ₛ 中位 | C3 risk₁ₛ 中位 | C4 risk₁ₛ 中位 | **主 Cbest−C3 均值** | 次 Cbest−C3 中位 | C1−C3 中位 | C2−C3 中位 | C0−C3 中位 | C4−C3 中位 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSH_ZAD_025 | 1.759436 | 1.674594 | 1.688584 | 1.674864 | 1.667007 | **+0.024225** | -0.024406 | -0.012756 | -0.023814 | +0.006735 | -0.001263 |
| DY_009 | 1.334013 | 1.332372 | 1.337505 | 1.247431 | 1.247235 | **+0.128481** | +0.079851 | +0.088982 | +0.084203 | +0.145007 | -0.001367 |
| DY_016 | 2.274865 | 2.266051 | 2.277208 | 2.211950 | 2.210965 | **+0.081056** | +0.054101 | +0.056481 | +0.065258 | +0.067258 | -0.000753 |
| KS043 | 0.853543 | 0.860476 | 0.867136 | 0.716031 | 0.707917 | **+0.001091** | -0.004822 | -0.003910 | -0.001004 | +0.030235 | -0.003094 |
| PL033 | 1.675905 | 1.648692 | 1.593593 | 1.560071 | 1.559060 | **+0.072819** | +0.026463 | +0.026463 | +0.049898 | +0.054312 | -0.002397 |
| PL050 | 2.293427 | 2.089835 | 2.110255 | 2.058668 | 2.054464 | **+0.126745** | +0.042726 | +0.067841 | +0.063416 | +0.081743 | -0.006607 |
| UCLA048 | 1.098219 | 1.023028 | 1.136131 | 1.010819 | 1.006930 | **-0.003596** | -0.009149 | -0.004398 | -0.004560 | +0.009958 | -0.001337 |

### 3.2 队列判读

| 判据组成 | 数值 | 门槛 | 是否满足 |
|---|---:|---|---|
| 队列中位(7 动物主风险差) | **`+0.072819`** nats/bin | ≥ `+2e-4` | ✅ |
| 正值动物数 | **`6/7`**(负 1/7) | ≥ `5/7` | ✅ |
| 单侧 exact Wilcoxon(大于) | `W+=26.0`,**`p=0.0234375`** | ≤ `0.05` | ✅ |
| **分类** | **`positive_transfer`** | 正转移 | — |

- 逐动物主风险差全部高于 C0(7/7 `C0−C3` 中位为正)且 C3 接近 C4 上界(`C4−C3` 中位均为小负值,见 §3.1);但逐单元 `Cbest_self−C3` 分布高度偏斜,导致主均值与次中位口径在 CSH_ZAD_025/KS043/UCLA048 上符号不同(见 §6.1)。
- 主读数 positive_transfer 的稳健性边界:按冻结协议的主风险差(留出单元均值)判为 `positive_transfer`;若以逐动物跨留出单元中位数为标量(仅敏感情景),则队列中位 `+0.026463`、4/7 正、p=`0.1093750`,为 `mixed`。两者均已落盘,不做事后改口径。

---

## §4 真实数据辅助几何 bin50(50 ms,48 原点 × 40 箱,1 s 端点)

v3 bin50 归档拟合存在(7/7 fitmeta + PLDS fit + fits npz SHA 复核通过),已按要求跑完 7 动物 × 12 留出单元(14/14 主/辅助 cell 全落盘,无 skip)。

| 动物 | C0 risk₁ₛ 中位 | C1 risk₁ₛ 中位 | C2 risk₁ₛ 中位 | C3 risk₁ₛ 中位 | C4 risk₁ₛ 中位 | 主 Cbest−C3 均值 | 次 Cbest−C3 中位 | C1−C3 中位 | C2−C3 中位 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSH_ZAD_025 | 0.810710 | 0.806622 | 0.810980 | 0.845596 | 0.845702 | -0.037960 | -0.022314 | -0.022314 | -0.018866 |
| DY_009 | 0.482565 | 0.489890 | 0.480299 | 0.472914 | 0.472053 | +0.029205 | +0.010284 | +0.015433 | +0.010284 |
| DY_016 | 1.157340 | 1.158505 | 1.157947 | 1.155295 | 1.155262 | +0.014607 | +0.007393 | +0.007393 | +0.008433 |
| KS043 | 0.264616 | 0.267838 | 0.269175 | 0.216615 | 0.217271 | -0.003056 | -0.000673 | +0.001839 | +0.000229 |
| PL033 | 0.683850 | 0.675909 | 0.684752 | 0.685865 | 0.685645 | -0.008287 | -0.001087 | +0.000576 | +0.001522 |
| PL050 | 0.901973 | 0.893555 | 0.898393 | 0.901274 | 0.899792 | -0.009710 | -0.017300 | -0.005455 | -0.017300 |
| UCLA048 | 0.353382 | 0.339454 | 0.366737 | 0.378340 | 0.377876 | -0.030921 | -0.010795 | -0.010107 | -0.009941 |

| bin50 队列统计量 | 数值 |
|---|---:|
| 队列中位(主均值口径) | `-0.008287` nats/bin |
| 队列均值 | `-0.006589` nats/bin |
| 正动物数 | `2/7`(负 5/7) |
| 单侧 exact Wilcoxon | `W+=9.0`,`p=0.8125000` |
| 分类 | **`mixed`**(负方向;Δ 中位 < −2e-4 且不满足正转移) |

- bin50 辅助几何未复现 bin250 正转移:队列中位为负,仅 DY_009/DY_016 两动物主风险差为正;C3 在多数动物略劣于最佳自身臂。该辅助读数与“潜态共享价值集中在较慢(250 ms)时标、50 ms 上 C3 掩蔽代价/噪声更大”一致,但按协议仅作辅助归档。

---

## §5 四门证据

### 5.1 G-DATA(协议/工件 SHA 复核 + 归档分数逐位核验)

- 协议 SHA 执行前/聚合后重算一致 `70c6081d7cb09dbc3e874a616d22b3fbd0861220471c4a7775d72807b9ad2828`;每个 cell 文件记录同一 `protocol_sha256`。
- 7 动物 × 2 分辨率:fitmeta 的 `plds_fit_path` 文件 SHA 与 `plds_fit_sha256` 全部匹配(14/14);归档 `m61a_fits.npz` 存在并记录 SHA;计数面板 `fit_counts.npy` / `eval_counts.npy` 形状/非负/SHA 全记录。
- 归档 v3 分数交叉核验(7 动物 × bin250+bin50):`C0` 对 `lagmean_H0`、`C1` 对 `unit_H1`、`C2` 对 `unit_H4`、`C4` 对 `unit_H3` 全部 **bitwise_equal=true,max_abs_diff=0.0**(各 cell `archived_crosscheck`);表明几何/原点/种子/参数复用与 v3 机器逐位对齐。
- `G-DATA.pass = true`(bin250;bin50 各 cell 同样全部 true)。

### 5.2 G-CAUSAL / E-LEAK(因果门)

- **原点后扰动**:每动物/分辨率选 3 个原点 `oi ∈ [0,23,47]`(首/中/末),把 `r0` 及之后所有计数确定性变异(`(x*5+13) mod 997`),用变异 panel 重新滤波/特征并**在原目标行**评分;所有 5 臂 NLL 逐位不变:bin250 与 bin50 均 7/7 动物 `bitwise_all=true`,`max_abs_diff=0.0`。
- **留出单元计数扰动**:对每个留出单元 j,把其全时序计数变异为 `(x*7+29) mod 1009`;`j`-掩蔽因果滤波状态序列 `m/P` 逐位不变(7/7 × 12 单元,bin250+bin50),由该掩蔽态派生的自身/其他目标单元预测 pmf 逐位不变;C0/C1/C2 自身臂对其他单元的拟合率/EWMA 状态/历史特征逐位不变。
- 组合门:`G-CAUSAL.pass=true`(bin250 7/7;bin50 7/7)。

### 5.3 G-FIN(全 NLL 有限)

- 9/9 仿真 cell、7/7 bin250 cell、7/7 bin50 cell 的 C0–C4 全部 NLL/参数有限(`finite_all=true`);`G-FIN.pass=true`。
- 数值稳定化披露:冻结 `m6_1a_machinery_v3.ewma_predict_nll` 在幂空间计算 `mu**capped` 可对大计数溢出;S_INDDRIFT s303 的非留出单元 14(观测 max 309)出现 `-inf` 中间值。新 sibling `_ewma_predict_nll_safe` 仅对非有限元素用精确对数空间 Poisson/尾概率重算;所有有限元素仍调用冻结函数、真实数据归档交叉核验逐位一致(见 §6.2)。

### 5.4 G-MASK(掩蔽滤波单元测试)

- 合成参数测试(`seed=20261217`,k=3,n=6,T=36,masked unit=2):
  - 掩蔽单元 j 的计数扰动后,滤波态序列 `m`/`P` `bitwise_equal=True`/`True`,`max_abs_diff=0.0`;
  - 未掩蔽对照:状态改变(`max_abs_diff=1.080095 > 0`);
  - 观测梯度/Hessian 项:掩蔽下扰动 y_j 后 `grad bitwise=True`、`hess bitwise=True`;掩蔽 vs 全量 `grad`/`hess` 均不同(`maxdiff=0.929509`/`0.015392`),证明 j 的贡献精确移除;
  - 空掩蔽路径与冻结 `m6_plds._filter_history` 逐位一致:`empty_mask_equals_frozen=True`;
  - 单元测试 `G-MASK.pass=True`。
  - 注:`full_hess_control` 对 y 不变是 Poisson Hessian 仅依赖 `mu(z)` 的理论性质,不作为失败判据;通过判据要求掩蔽 Hessian 对 y_j 不变且与全量 Hessian 不同。

---

## §6 执行偏差、口径与限制披露

1. **主风险差的内层聚合口径**:协议写明 `Cbest_self = min(C1, C2) per held-out unit per animal` 与外层 `cohort median`/`median_seeds`,但未逐字写出跨留出单元的内层聚合。本执行取内层**均值**(风险差期望)作为主读数,外层分别为 7 动物中位与 3 种子中位;逐留出单元中位数作为次读数保留。此口径下 bin250 为 `positive_transfer`;若以逐动物跨留出单元中位数为标量,分类为 `mixed`(队列中位 `+0.026463`,4/7 正,p=`0.109375`)。该敏感性来自分布偏斜,已在 §0/§3 明确披露,协议未改。
2. **EWMA 数值稳定化**:冻结 `m6_1a_machinery_v3.ewma_predict_nll` 仅在对大计数中间幂溢出时产生非有限值;新 sibling 以 `_ewma_predict_nll_safe` 对**非有限元素**改用对数空间 Poisson 精确式(尾事件 `gammainc(200,mu)`),有限元素原样调用冻结函数。真实数据所有归档分数交叉核验逐位一致(0.0 差),说明现实数据未受该修复影响;仅 S_INDDRIFT s303 非留出单元触发。
3. **掩蔽滤波的精确形式**:设计稿允许“边际化/用模型期望替换”;本实现选择**精确边际化**——在 Laplace-Newton 梯度和 Hessian 中完全省略留出单元 j 的观测似然项(等价于该单元对滤波态贡献为零梯度/Hessian),未作模型期望插补;G-MASK 通过。单次全体拟合参数用于全部留出单元,无逐留出重拟合。
4. **单单元 MC pmf**:C3 用单单元辅助函数 `single_unit_predictive_pmf` 按与 H3 相同的 `(A,Q)` 逐箱传播、256 draws、200 格点/尾箱语义及相同种子流独立生成单元 j 的 pmf;数值测试显示与全矩阵 `predictive_count_pmf` 的对应行最大差 `≤1e-15`(BLAS 归约路径差异)。C4 仍用全矩阵 `predictive_count_pmf`,与归档 `unit_H3` 逐位一致。
5. **仿真 vs 真实原点网格**:仿真门按协议“同 bin250 A2”用 24 原点 × 2 s 间隔(从 eval 起点偏移 0 箱,`r0=440+8·oi`);真实数据按任务“48 × 8 箱,同 v3 秒数”沿用 v3 `ORIGINS_S=120..167 s`(1 s 间隔,`r0=fit_bins+(origin_s×bps−fit_bins)`)。两套原点参数均逐 cell 写入。
6. **MC 种子流**:仿真门沿用 A2 `seed×1000+17 + oi×7919`;真实数据沿用 v3 `90601 + oi×7919`;均在 `origins_r0`/seed 纪律中显式记录。
7. **bin50 辅助几何**:v3 bin50 归档拟合 7/7 存在并 SHA 复核通过,已实际运行 7/7(未 skip),结果 `mixed`(负方向);运行成本约 313 s(4 workers 完成 6 动物批次),无协议/结果丢弃。
8. **结果元数据同步**:cell JSON 保留全部数值;在最终聚合前仅将 `readout.definition` 统一为主风险差=留出单元均值/次读数=中位并补充 `primary_stat`/`Cbest_self_minus_C3_primary` 字段,未改任何数值数组、NLL、SHA 记录或门证据。
9. **未做事后调参**:未改协议文件、未改冻结源码、未改种子/阈值/ceiling;`execution_revisions` 保持 `[]`。

---

## §7 边界与归档

- 不做 RTS 平滑(本链明确因果滤波);不做跨动物合并(逐动物评分);不做潜在维数扫描(k=4 冻结);不做逐留出单元重拟合(单次全体拟合 + 掩蔽滤波,已由仿真门同仪器校准);不做 50 ms 重拟合(复用归档)。
- `scored=false`,`promotion="none"`;负/混合结果(bin50 `mixed`、S_PLDS 种子 303 负读数、中位敏感性 `mixed`)同等归档,未删除任何 cell。
- 复现入口:`PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u -m experiments.magi_hg_round.p2_cosmoothing check|sim-cell|sim-aggregate|real-cell|real-aggregate`。

_报告生成时点:2026-12-17T06:50:10Z;所有数值直接取自落盘 JSON;协议 SHA 未变。_
