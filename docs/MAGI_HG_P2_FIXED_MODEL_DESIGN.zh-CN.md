# P2-Fixed-Model 设计:固定全池 PLDS + 固定探针解码器的观测缩放

状态:设计稿(2026-12-17),冻结协议前置;`scored=false`,`promotion="none"`。  
动机:P2-Observation Scaling 在每个子集 S 上重新 EM 拟合 PLDS,风险曲线可能混入拟合/模型失配变化(D5);斑马鱼固定 73 维 D1 先例固定动力学与观测变换,只改变被观测单元。本实验补齐小鼠固定模型口径,统一两物种的固定模型缩放读数。

## 1. 问题

1. 在**固定**全观测池 PLDS(k=4,Poisson,EM)与**固定**探针解码器下,仅改变被观测子集 S ⊆ 观测池,探针 12 单元的 1s 端点预测 NLL(`E_REAL`)是否仍呈早饱和(k≤8 即触发饱和)?
2. 固定模型下是否出现 U 型(风险在最小值后回升),还是单调下降?
3. 固定模型与 P2-Observation Scaling 的子集重拟合曲线逐动物/逐策略/k 的差异有多大?
4. 固定模型参数内部 Riccati 选区(`task_riccati_probe`)是否仍优于随机嵌套选区?

## 2. 数据与固定模型

- 7 只小鼠 bin250 panel:CSH_ZAD_025, DY_009, DY_016, KS043, PL033, PL050, UCLA048;fit 440 箱、eval 280 箱、dt=0.25、lags=4、horizon=8 箱、原点 `origins_r0_abs` 48 个(480..668 步长 4)逐位复用 P2 co-smoothing cell;与 P2-Observation Scaling 相同 12 探针(seed 4242 排列前 12)与观测池(非探针单元,池大小 19/22/31/31/44/58/101)。
- **固定全池 PLDS**:对每只动物的完整观测池(全部非探针单元)在 fit 窗 440 箱上做**一次** k=4 Poisson PLDS EM 拟合,探针单元完全不参与拟合。冻结配置 `max_iterations=150, rel_tol=1e-5, spectral_cap=0.995`(F-CAP 数值稳定配置,与 P2 子集重拟合的 50 迭代配置不同,披露);拟合种子 `sha256("p2fix|pool|animal")[:12] % 2^31`。记录 `em_iterations/converged/fit_loglik_laplace/谱半径`。
- **固定探针解码器**:在上述固定全池模型对 fit 窗 440 箱全池滤波得到的后验均值序列上,逐探针做 Poisson ridge 回归(ridge=1e-6,intercept, offset=log dt,与 P2 `fit_probe_decoders` 同纪律),得到 `(a_j, W_j)`,**之后所有子集/策略/k 复用同一解码器**。属评估时适配器(NLB 标准,披露 D1);PLDS 参数不含探针信息(G-NLB 验证)。
- 固定模型参数 `(A,Q,mu0,V0,C_pool,b_pool)` 与固定解码器在单只动物全部子集评分中逐位不变(G-FIXED)。

## 3. 观测子集与策略

与 P2-Observation Scaling 相同池、相同 k 格点规则 `{4,8,16}+24/32(池足够)+全池` 与三种嵌套策略:
- `random_nested`:5 个确定性随机序,种子流 `sha256("rand|animal|rep")` 与 P2 归档逐位相同,因此子集序列与归档 P2 完全配对(配对核验写入 G-PAIR)。
- `task_riccati_probe`:在**固定全池模型**上贪心选择,候选池行 C 固定,噪声 `r_u=1/max(cbar_u,1e-6)` 来自 fit 窗,任务矩阵 `W_task = Σ_{h=1..4}(A^h)^T (W_fixed^T W_fixed/m)(A^h)`,每步用 DARE 稳态协方差重算增益;与 P2 归档的排序器实现不同(固定模型、单坐标框架,无 D3/D4 坐标混用),故子集不一定与归档 P2 配对,仅按策略/k 曲线比较并披露。
- `loading_norm_desc`:按固定全池模型载荷范数 `||C_u||` 降序嵌套(非归档全板载荷,披露)。
- 每子集仅用固定模型的对应 S 行观测滤波器(masked filter 等价路径:只传入 S 列,无漏观测),不重拟合 PLDS、不重拟合解码器。

## 4. 端点

对每个 `(animal, strategy, rep, k)`:
- `E_REAL(S)`:探针 12 单元 1s 端点(前 4 个 250ms 箱)预测 NLL 均值,nats/bin。用固定 A,Q、固定解码器 `(W_j,a_j)` 与 MC 预测 pmf 纪律(256 draws, n_grid=200, 尾箱 ≥200, 种子 `90601 + oi*7919` 与 P2 逐位相同)。
- `E_BAYES_H(S)`:模型自身预测 pmf 的熵均值(nats/bin)。
- `E_ENTROPY_GAP(S) = E_REAL − E_BAYES_H`(经验交叉熵减模型预测熵;不称 KL/Bayes 风险失配,见 P2-Obs-Scaling 勘误)。
- `E_BAYES_RICCATI_literal(S) = trace(W_task_fixed @ P_ss(S))`:固定模型线性高斯近似诊断,量纲 rate²,仅诊断,不参与分解恒等式。
- 饱和判据(逐策略、每倍增 4→8/8→16/16→32):每探针风险均值相对改善 `<1%` 且 95% bootstrap CI(12 探针,2000 次,种子由 `sha256("boot|animal|strategy|from|to")` 派生)上限 `<2%` 记为饱和;最早饱和倍增的 `from` 记为 `saturation_onset_k`。U 型:风险曲线在最小 k 之后存在回升且末端高于最小值。
- 固定 vs 归档子集重拟合对照:按 `(animal,strategy,k)` 取固定 `E_REAL` 减归档 `p2_obs_scaling_score.json` 中同位置 `E_REAL`;逐动物汇总 `median/mean over k`、逐 k 队列中位与固定更优动物数;`random_nested` 子集逐位配对,`task_riccati_probe`/`loading_norm_desc` 排序器不同故仅策略层比较。
- 主要分支判读(仅 `task_riccati_probe`,`scored=false`,非 promotion):
  - `fixed_model_early_saturation`:≥5/7 动物 `saturation_onset_k ≤ 8`;
  - `fixed_model_no_ushape`:≤1/7 动物 U 型为真;
  - `fixed_model_profile`:`early_saturation_no_ushape`(两者成立)/`early_saturation_with_ushape`(前真后假)/`delayed_or_mixed`(前假);
  - `fixed_beats_refit_majority`:≥5/7 动物固定模型在共享 k 上 `E_REAL_fixed - E_REAL_refit` 的 k 中位为负(固定更低 NLL)。

## 5. 门禁

| 门 | 判据 |
|---|---|
| G-PROTO | 协议 SHA 执行时重算一致;cell/score 记录协议 SHA |
| G-DATA | `p2.load_real_assets` 内部 SHA 校验;协议冻结的归档 P2 协议/score/cell SHA 逐项重算一致 |
| G-FIXED | 固定模型参数与固定解码器在全部子集评分前后逐位相等(记录参数/解码器 SHA 与检查结果) |
| G-PAIR | `random_nested` 每 (rep,k) 子集与归档 P2 cell 逐位一致(仅随机臂) |
| G-FIN | 全部 NLL/熵有限;预测 pmf 每行和在 1e-9 内 |
| G-NEST | 每策略每 rep 的 k 序列严格嵌套 |
| G-CAUSAL | 采样原点抹除起点及以后计数后,固定模型滤波态逐位不变(抽样多个子集) |
| G-NLB | 打乱探针 fit 窗计数后同种子重拟合全池 PLDS,参数逐位不变(探针不进入 PLDS 拟合) |

## 6. 边界与非目标

- 不重拟合任何既有归档 PLDS、不改冻结文件;不归档 `.npz`。
- 不跑 bin50、不做潜态维数扫描、不等于 P2 子集重拟合修正版;不是模型选择/promotion。
- 7 只动物是同一队列的 7 个 panel,不宣称独立队列复现;仿真校准不在本实验范围内。
- 固定模型拟合配置与 P2 归档不同,以及与 P2 子集重拟合对照的排序器差异均披露;阴性/边界结果同等归档。
