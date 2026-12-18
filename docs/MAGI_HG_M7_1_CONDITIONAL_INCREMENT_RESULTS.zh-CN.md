# MAGI-HG M7-1 条件增量端点（I2/I3）结果报告

**状态**：已归档（negative/mixed，`scored=false`，`no_promotion`）
**分支**：`exp/magi-v2-sync-objective` ｜ 协议：`results/magi_hg/m7_1_protocol.json`（v3, SHA256 `03d3dc00b5a3969fa390caf024eb8147fb43a6840a4cf552c77873c5927c59d7`）

## 1. 主端点结论

**E_hist_given_U = R(I3) − R(I1) 在 7 鼠上符号混杂、不显著，方向与假设相反**：

| 指标 | 值 |
|---|---|
| 均值 | **+0.0075** nats/unit·bin |
| 负值计数 | 3/7（CSH/DY_016/DY_009 负，4 只正） |
| Wilcoxon 精确 p（负方向） | 0.656（不显著；正确方向 p 应为 ≤0.008） |

逐动物（per-unit-per-bin，配对 48 origins × 20 bins）：

| 动物 | R(I0) | R(I1) | R(I2) | R(I3) | E_hist_given_U | E_input_given_F | E_hist |
|---|---|---|---|---|---|---|---|
| CSH_ZAD_025 | 0.514 | 0.520 | 0.529 | 0.527 | +0.0072 | −0.0024 | +0.0152 |
| PL050 | 0.582 | 0.584 | 0.599 | 0.608 | +0.0235 | +0.0083 | +0.0176 |
| KS043 | 0.371 | 0.370 | 0.368 | 0.368 | −0.0018 | +0.0004 | −0.0031 |
| UCLA048 | 0.566 | 0.567 | 0.592 | 0.583 | +0.0157 | −0.0095 | +0.0258 |
| DY_016 | 0.854 | 0.855 | 0.818 | 0.820 | −0.0356 | +0.0015 | −0.0357 |
| PL033 | 0.699 | 0.705 | 0.686 | 0.793 | **+0.0874** | +0.1062 | −0.0126 |
| DY_009 | 0.394 | 0.407 | 0.366 | 0.363 | **−0.0441** | −0.0024 | −0.0286 |

telescoping 恒等式在全部 7 鼠**精确为 0**（配对 MC 种子逐位一致）；cap 命中 0；谱半径全部 <1（max 0.979）。

## 2. 判读

1. **加性输入驱动 LDS（I3）不改善 frozen-rollout 预测**：主端点混杂且均值反号。强负动物（DY_016/DY_009，大 N、健康拟合 ρ≈0.94–0.96）显示 input-given-history 有真实但**微小**的预测收益；强正动物中 PL033（+0.087）源于病态拟合（I3 LL 比 I2 低 558、50 步不收敛、R(I3)=0.793 全面劣化）——拟合不稳主导端点而非信号。
2. **E_input_given_F 同样混杂**（均值 +0.0146，3/7 负）：I3 对 I2 的增量在大多数动物为零或负。结合 M7-0 的 I1 编码臂本已微弱（E_input 真值 −0.0009~+0.0131，6/7 正，为"无未来输入"衰减下的结构性偏移），**in-task 神经动力的输入驱动分量在 50 ms rollout 尺度上基本不可检出**。
3. **机器本身验证合格但鉴别力证据弱**：truncation 因果测试 7/7 bitwise 通过。安慰剂干净细胞（排除伪迹种子后 4 格/鼠）中 4/7 动物真值负于安慰剂 max（DY_009/DY_016/CSH/UCLA048），但 PL033 真值（+0.087，拟合病理）远正于其全部安慰剂（max −0.013），均值层面真值 +0.0075 vs 安慰剂 −0.0006 无系统性分离；且圆形移位安慰剂本身保留部分窗内统计，非纯 null。**机器因果性合格，但端点信噪比不足以支撑任何方向的强结论**。
4. **B 参数结构**：全部 7 鼠 `signed_contrast` 列范数精确为 0；最强输入为 fb_recency/in_trial/wheel_abs——试次结构变量主导，感觉对比度不进入条件动力。

## 3. 协议修正链披露（全部先于真数据拟合，证据归档）

| 版本 | 失败/修正 | 证据 |
|---|---|---|
| v1（SHA `51a7383a`） | 真值构造把潜变量逼进 std 4–5（M6-0 验证域 ~10×），Laplace 机器数值发散——**有/无输入两臂同崩**，证明构造缺陷而非 I3 缺陷 | 崩溃 traceback 归档；v1 门执行 1 次后修正 |
| v2（SHA `bf3dec1e`） | 门 4/5 通过但 power probe +8.02：探针把全部 7 通道常数冻结，而 AR(1) 输入均值回归，平坦冻结偏差被累积增益放大——不代表真实评分结构（4/7 通道精确重算）。三构造对比（同拟合）：all-frozen +8.02 / realistic-split −3.05 / oracle −4.54 | `m7_1_simgate_v2_failed.json` |
| v3（现行） | power probe rollout 镜像真实结构（2,3,5,6 精确、0,1,4 冻结） | `m7_1_simgate.json` **5/5 通过** |

## 4. 安慰剂伪迹披露（承自 M7-0）

种子 771001（shift 164.74 s）在圆形移位拼接点注入轮速跳变尖峰（单 bin z≈+632σ），GLM 指数速率爆炸（R_I1 天文数字）。**同一细胞存在于 M7-0 验证 ledger（同构造同种子），其符号判据将其静默记为通过**——M7-0 的 A6 安慰剂结论应在该披露下重新加权。I3 refit 在相同移位输入上全部正常收敛（R_I3 健康），证明爆炸在 GLM 编码臂而非动力机器。分析排除该种子后按 28 个干净细胞评估。

## 5. 冻结门符合性（设计文档 §6 M7-1 行）

- ① 仿真恢复门：v3 5/5 通过（determinism bitwise、latent 4/4 维 |corr| 0.978–0.992、impulse response cosine 0.977、power −0.0509、pmf 1e-9）✓
- ② causality/placebo：truncation 7/7 bitwise ✓；placebo 方向正确但含上述构造伪迹 ⚠️（披露+干净细胞分析）
- ③ 谱半径 <1 ✓（max 0.979）；pmf 归一化 ✓；cap 命中 0 ✓
- ④ fit 阶段零 eval 接触：I2/I3 仅在 fit 窗（bins 0–2199）拟合，SHA 链完整 ✓

## 6. 工件

- 机器：`experiments/magi_hg_round/m7_1_plds_input.py`（I3 Laplace-EM，frozen m6 未改）
- 运行器：`experiments/magi_hg_round/m7_1_conditional.py`；冻结脚本 `scripts/magi_hg_m7_1_freeze_protocol.py`
- ledger：`m7_1_protocol/simgate/simgate_v2_failed/fit(+per-subject)/score/truncation/validation/report`（`results/magi_hg/`）
- 验证聚合：`scripts/magi_hg_m7_1_validate_aggregate.py`

## 7. 对 M7-2 的影响

M7-1 主端点为 null/mixed。M7-2（输入依赖转移 I4，E_AofU）的前提动机减弱：加性输入通道的可检出收益已接近机器分辨极限，交互项 $A(u)$ 的可检测性只会更弱。按设计文档 M7-2 双仿真门规矩，若继续，功效+特异性门必须先证机器灵敏度余量；鉴于 M7-1 混合结果与拟合不稳（3/7 动物 I3 样本内 LL 不优于 I2），**建议暂停 M7-2 待用户裁决**。
