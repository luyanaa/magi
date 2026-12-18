# M6-1A bin250 A2 仿真门补跑设计:250ms 潜态价值的决定性裁决

状态:用户已裁决(2026-12-17,v3 镜像格点),协议冻结前置。

## 1. 动机

M6-1A v3 在 250ms 分辨率实测 J2 = H3(PLDS 潜态)− H4(历史 EWMA)= **−0.1081 nats/bin,7/7 动物负(p=0.0078)**——表面上是强潜态证据。但 v3 的 A2 仿真归因门只在 **50ms** 几何冻结并执行(结果:GLM-truth 下 H3 幻影胜出 −0.023 nats/bin,门 FAIL),250ms 几何下从未做过仿真归因。**风险**:250ms 的 −0.1081 可能只是箱化变粗后 GLM 错指定平滑幻影被放大,而非真跨单元慢潜态。快速裁决(分钟级算力)直接补跑 250ms 几何下的 A2 门。

## 2. 设计(用户裁决:镜像 v3 冻结几何)

- 机器复用:`experiments/magi_hg_round/m6_1a_gate_a2_v3.py` 逻辑逐字,仅几何参数切换为 bin250(dt=0.25s, lags=4, horizon_bins=8, 2s 地平线, latent_k=4)。新 sibling 文件,不改 v3 冻结文件。
- 格点:PLDS-truth 3 种子(101/202/303)+ GLM-truth 3 种子,k=4,n=20;T_fit 按秒数等效 v3 bin50:2200 箱 × 50ms = 110s → **440 箱 × 250ms = 110s**;T_EVAL 1400 箱 × 50ms = 70s → **280 箱 × 250ms = 70s**(同秒数非同箱数,v3 bin250 分辨率表 horizon_max_s=2.0 同)。horizon/lags 按 v3 分辨率表冻结值(lags=4, horizon_bins=8)不缩放。仿真种子/面板生成与 v2/v3 同族(`simulate_plds` + GLM-truth 生成器,machinery_v3 内)。
- 判据(逐字沿用 v3 修正后判据,ceiling = 2e-4 nats/bin):
  - PLDS-truth:PASS iff median(H3−H1) ≤ +ceiling 且 median(H3−H4) ≤ +ceiling(真族潜态臂不得输于廉价臂超过噪声天花板)。
  - GLM-truth:PASS iff median(H3−H4) ≥ −ceiling(错指定潜态臂不得赢真历史臂超过天花板——赢即幻影)。
- 交叉核验:v3 bin50 已归档的 6 cell 重新聚合作为精确对照(机器不变性验证)。

## 3. 裁决逻辑(预冻结)

| bin250 A2 结果 | 解读 |
|---|---|
| PLDS-truth PASS 且 GLM-truth PASS | 250ms 的 J2=−0.1081 可作为跨单元慢潜态窗口的证据采信(仪器在该几何下无幻影) |
| PLDS-truth PASS 且 GLM-truth FAIL | 与 50ms 同型幻影,−0.1081 不可采信;潜态价值裁决仍为否定/未定,需 co-smoothing 升级(P2) |
| PLDS-truth FAIL | 仪器在 250ms 连真族都拟合不利,几何本身有问题,如实归档 |

## 4. 边界

- 不重跑 bin50;不改 v3 任何冻结工件;不做 co-smoothing(属 P2 指标重构,待本裁决后立项)。
- 与真实数据无关——纯仿真门;真实 250ms 面板与拟合已归档(`m6_1a_horizon_v3_fit_bin250.json` 等),本链只做归因。
- `scored=false`,`promotion="none"`。
