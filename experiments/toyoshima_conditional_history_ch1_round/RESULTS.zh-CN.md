# CH-1 四个 record-fold task 结果

## 估计目标与执行范围

按冻结 CH-1 protocol，在每个新 origin `u` 预测 `x[u+29] ∈ R³` 的 native-3D 条件密度。Baseline 输入为完整当前 `Y[u]`、`x[u−29]` 与同一完整已知 `D_h(u)`；history arm 只额外加入 `x[u−58]`。主对比为 `Δ_CH = NLL_history − NLL_baseline`，负值表示 history arm 的 exact NLL 较低。两头使用相同 origin、target、cycle-equal 支持及 stage chart。

唯一生产 run 为 `runs/ch1_real_four_tasks_001/`，按 4/fold1 → 4/fold2 → 6/fold1 → 6/fold2 顺序运行。`results.json` 与 `progress.json` 记录 4/4 completed、0 failed、0 unstarted；没有 synthetic task。运行使用 SHA `719edc61e99b13710d2d8bb10923a08dd94dfea8e6a43de1a4d0d03ba62202ca` 的实现、protocol SHA `af76e1fb4d2c1d1899209703e208e08345f09da5df554c9098c176c9c0d7ab8d`、source identity SHA `919fb3a51393722d9c04772b96ba1fd9e7209b913acd5946c11f54d06df7fae3`。新 CH-1 授权 SHA 为 `4793adad7967fbb623849fdbbb946c18347eadb037b334cd54b577568ab30d1f`；run manifest 记录仅解码既有 processed calcium payload（records 4、6），旧 CAL authorization 未迁移。

每个 head 按冻结 `K∈{1,2}`、`η∈{0.05,0.1,0.25,0.5,1}` 完成 inner selection、81 点 temperature 校准与 selected 配置 final refit/独立校准，随后一次 test score。以下 summary 对每个 fold 的已支持 test cycles 等权；cycle median 是该 fold 的 2 或 5 个 `cycle_means` 的中位数，不是逐 origin median。

## 逐折 cycle-equal 结果

| Record / outer fold | Test cycles | Supported test origins | Cycle-equal mean Δ_CH | Cycle-mean median Δ_CH | 负值周期数 |
|---|---:|---:|---:|---:|---:|
| 4 / 1 | 10–11 (2) | 657 | 0.03304432228311174 | 0.03304432228311174 | 0 / 2 |
| 4 / 2 | 12–16 (5) | 1,685 | 0.0030891167962218335 | −0.0033431432027692066 | 3 / 5 |
| 6 / 1 | 10–11 (2) | 656 | 0.22744620236929758 | 0.22744620236929758 | 0 / 2 |
| 6 / 2 | 12–16 (5) | 1,683 | 0.11846714843425535 | 0.075728051270366 | 0 / 5 |

## 全部 14 个逐周期差值

| Record / outer fold | Cycle | Δ_CH = NLL_history − NLL_baseline |
|---|---:|---:|
| 4 / 1 | 10 | 0.04891799232041716 |
| 4 / 1 | 11 | 0.01717065224580633 |
| 4 / 2 | 12 | 0.07376212085718006 |
| 4 / 2 | 13 | 0.03240204657733335 |
| 4 / 2 | 14 | −0.059044120239293854 |
| 4 / 2 | 15 | −0.028331320011341185 |
| 4 / 2 | 16 | −0.0033431432027692066 |
| 6 / 1 | 10 | 0.3508344632849226 |
| 6 / 1 | 11 | 0.1040579414536725 |
| 6 / 2 | 12 | 0.19638021799276584 |
| 6 / 2 | 13 | 0.23642902403217236 |
| 6 / 2 | 14 | 0.075728051270366 |
| 6 / 2 | 15 | 0.015803489472723014 |
| 6 / 2 | 16 | 0.06799495940324946 |

## 所选配置与拟合诊断

`T_inner` 为 inner-selection 中所选配置的温度；`T_final` 为 final refit 后独立 calibration 选择、实际用于 test 的温度。所有 head 最终均选择 K=1。

| Record / fold | Baseline: K, η; T_inner → T_final | History: K, η; T_inner → T_final |
|---|---|---|
| 4 / 1 | 1, 0.10; 1.059253725177289 → 0.8413951416451951 | 1, 0.10; 1.059253725177289 → 0.8413951416451951 |
| 4 / 2 | 1, 0.05; 1.059253725177289 → 0.6683439175686147 | 1, 0.05; 1.059253725177289 → 0.6683439175686147 |
| 6 / 1 | 1, 0.25; 0.298538261891796 → 0.31622776601683794 | 1, 0.50; 0.16788040181225602 → 0.18836490894898006 |
| 6 / 2 | 1, 0.05; 0.8912509381337457 → 0.8912509381337457 | 1, 0.05; 0.8912509381337457 → 0.8912509381337457 |

四折共 80 个 inner candidate 状态均为 `ok`；320 个 K=2 starts 中 319 个 `converged`，1 个 `finite_at_iteration_cap`：record 4/fold 2 的 history head、K=2、η=0.5、seed 5（500 次迭代）。该 start 有限且对应候选仍有效，但没有被选中；未回退或重试。全部所选 inner 与 final calibration 温度均未触及 81 点网格边界；无 candidate、final-refit、calibration、score 或 paired-comparison failure。

## 描述性解读与限制

四个 fold 的 cycle-equal 均值均为正，即在这四个留出折中，添加 `x[u−58]` 的 history arm 平均 exact NLL 较高；record 4/fold 2 同时有 3/5 个周期为负，显示逐周期结果并非一致。此处只逐折报告，不把记录或 fold 合并为一个估计量，也不计算 p 值或置信区间；这不是 science-winner gate。

结果仅表示冻结程序下，这四个任务中增加一个更早 PCA 读出 `x[u−58]` 对 native-3D 预测评分的探索性比较。虽然这些周期对本轮模型是 held out，但已在前序研究中查看，因此本分析是研究级回顾性探索再分析，不是新的确认集。输入 `Y` 来自 `cleandata_smoothened2` processed sequence；上游平滑/预处理是否严格因果未核实，不能声称从原始采集时钟起在线无泄漏预测；`D_h(u)` 是名义输入，不是实测 delivery。

Baseline 已包含完整当前神经观测 `Y[u]`、近期读出 `x[u−29]` 和 `D_h(u)`；本轮只问再加 `x[u−58]` 是否改善预测，不检验所有 history。结果不识别因果效应或偏差分解，也不是 CI/CMI、Markov 性、状态充分性、物理记忆、closure、跨动物迁移或总体效能的判据。

sourceVAR2 已知充分 synthetic fixture 的 oracle `Δ_CH=0`，但单次拟合 `Δ_CH≈−0.0188 nats`；单次方向不是 CI 判据。两个 NONPRODUCTION fixtures 仅验证已知律和工程路径，不估 FPR、power 或 finite-fit null 分布，不为真实 `Δ_CH` 设阈值或作修正，也不计入真实任务/样本数。

决策上，本轮结果不支持继续把更早 lag 扩展作为候选预测改进；保留强 baseline 作为预测参照，不另立卡或启动新实验。条件分布 `p(x[u+29] | Y[u], x[u−29], D_h(u))` 的输出是下一步 3D PCA 读出，不含未来完整 `Y`；不能仅凭该 3D 输出直接递归生成真实观测或宣称生成闭合，closure 仍未检验。
