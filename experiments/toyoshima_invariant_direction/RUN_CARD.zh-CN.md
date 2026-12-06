# 三周期仿射不变方向预测：执行卡

## 冻结状态与来源

用户已授权继续执行历史设计卡的**精确方案**。本目录是执行副本；历史设计卡保持原样：[NEXT_CARD.zh-CN.md](../toyoshima_dynamics_identifiability/NEXT_CARD.zh-CN.md)，SHA-256：`8a7e99eb2eb74d6193bb040226f3b7510648f45e8f9f74c72241361f7ec669ea`。本地冻结版本不是盲法预注册：primary20 的 20 条记录、17 只动物、19 个 animal×AN 单位此前已暴露。

执行细节冻结在 [`protocol.json`](protocol.json)，结果字段与状态见 [`result_schema.json`](result_schema.json)。在独立执行前代码复核和负责人（director）GO **都完成前**，不得读取任何 Y 数值以提取新 U、方向符号、概率或分数；本轮当前仅实现代码、纯合成测试并锁定元数据身份。独立审阅人仅负责 `audit/`，本卡及 producer 不生成/填充 audit 文件。

## 冻结分析定义

- 输入仅为当前 source manifest 指定的 processed `calcium/{sample_id}.npy` float32 Y 与逐行 literal `calcium_ids/{sample_id}.txt`；只读 mmap。行号直接映射 `Y[r,:]`；只按 UTF-8 `splitlines()` 精确匹配 `ASEL, ASER, BAGL, BAGR`，不 strip、别名或 canonical 映射。
- 每条记录用 `window_plan.json` 的全精度 `first_frame`、`half_period_frames`：`N=floor((6000-f0)/(2h))`，`b(k)=floor(f0+2kh)`。对 `g=1,5`，`P=[N-6-g,N-3-g)`、`G=[N-3-g,N-3)`、`F=[N-3,N)`；G 不进入任何 contrast。每块周期的中心按同一完整帧支持 `c_i=(l_i+u_i-1)/2` 精确计算，`B=(c3-c2,c1-c3,c2-c1)`。
- P 与 F 各三周期，每个周期的每帧都必须 finite；不补值、不滤波、不使用有限子集中心。将存储 float32 值无损解释为 binary rational，按冻结有理 B 和整数帧数精确计算 U；只在精确 U 正、负、零时分别输出 +1、−1、0，不用 epsilon。正号是“后段斜率减前段斜率 > 0”。U 的有理数权威值输出为字符串。
- 16 个 strata 分开：AN0/AN1 × 四个 literal neuron × 两个 gap。每个 target 是 animal×AN；source 必须排除该目标动物的所有 primary20 记录（跨 AN）。候选 donor 只来自匹配 AN/neuron/gap 的其它动物；该 donor 的该 AN 下任一预期重复缺 literal 标签或 P/F 任一周期不全 finite，则整只 donor 排除。合格 donor 数为 D、每只动物预期重复数为 k 时，每条 donor 记录权重精确 `1/(D*k)`。
- `p0` 仅由 source future 符号与权重估计；绝不读取目标 P。`p1(f|p)` 是 source 限定联合质量在过去类别 p 内的条件概率，不在 past 类内重新等权动物。无 source prior 明确为 `no_source_prior`；目标过去类别 source 质量为零明确为 `undefined_source_category`，不回退到 p0、不平滑、不合并类别、不造 fallback。
- Brier 固定类别顺序 `[-1,0,1]`，平方误差对三类求和、不除以 3。先逐 target record 计算 prior / conditional Brier，再对该 animal×AN 的预期重复等权平均。target 任一重复 P/F 支持失败，整单位 prior 与 conditional 都不完整；若 target 全支持但某重复的 past 类在 source 未见，则 conditional 与配对差整单位未定义，prior 单位分数仍可单独保留。配对 prior/conditional 摘要必须来自同一完整配对单位 mask；delta 为每单位 `conditional − prior`，汇总 `median(delta_i)` 与范围，不能用两个边际中位数相减。

## 输出与解释边界

完整运行预期保留 40 个 geometry rows、160 个 feature rows、160 个 record rows、152 个 source-fold rows、152 个固定 animal-stratum rows、16 个 summaries；literal 标签缺失/有限支持失败/空 donor/未定义类别都显式留行。smoke 使用四个 target 动物 `1,15,17,23` 的全部 AN 单位及完整重复，同时使用全部 primary20 donor pool；scope 明确标为 partial，不根据 score 停止或改设计。

每个 source fold 保留 donor 记录、精确权重、P/F 类别、3×3 joint mass、边际质量与概率；每条 target record 保存概率与逐记录分数，便于独立重建。所有有理权威数值使用分数字符串，另附 numeric cross-check，绝对/相对比较容差均为 `1e-10`。

若报告该窗口关系，P(g=5)、P(g=1)、F 的 cycle 起点分别是 `N−11`、`N−7`、`N−3`，相邻块起点相隔四周期。该配对 Brier 预测实验不检验符号状态的充分性、时间齐次 Markov 闭合、共同半群或 `K8=K4²`，也不识别唯一动力学算子；不得把 Brier 改善/不改善表述为这些主张的证据。Brier 不与旧 mean-MSE 数值比较，也不声称复现旧 MSE 的历史收益。

不报告 p 值、bootstrap、总体置信区间、跨层总分、全局赢家或自动科学接受阈值。解释仅限此已暴露队列、指定 processed Y、literal neuron、AN、gap、完整重复支持及冻结预测器的 retrospective 方向预测。未知上游 filter/fill/QC 时序支持与 float32 量化仍是限制；不推断因果效应、物理 gain、充分状态或 latent F。

## 冻结后命令

先做仅 hash/header/label metadata 的 source identity freeze（不得读取 Y 样本值）：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_invariant_direction/run_experiment.py --phase freeze
```

只有独立 pre-extraction code review 及 director GO 后才能执行 smoke；全量需单独 GO：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_invariant_direction/run_experiment.py --phase smoke --go
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_invariant_direction/run_experiment.py --phase full --go
```

producer 不覆盖已有 receipt/result。冻结 cohort 是已暴露数据；source hash freeze 只锁定后续可复核的字节身份，不会把同队列再分析变为盲法或独立复现。
