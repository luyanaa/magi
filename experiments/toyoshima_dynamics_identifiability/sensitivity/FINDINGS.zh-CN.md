# Estimator sensitivity 与 projection 几何交叉核对

## 结论边界

只分析既有 `results.json` 中的特征几何、归一化 source weights、已序列化奇异值与已存在的 scored contrasts；没有读取信号数组、重新拟合任何 y 模型、重算预测/loss、模拟、置换或推断检验。`sensitivity_results.json` 保留 130 个完整 channel case ID 和成对 h / 既有通道 signed-loss contrasts、152 个 source-fit 诊断、40 个 record 层汇总、38 个 animal×AN 重复平均汇总；source inputs 的 SHA-256 在两个 JSON 输出中程序化记录。

`h* = x*'(X'WX)^(-1)x* = ||R^(-T)x*||²` 由各既有 source fit 的归一化权重做 weighted QR / triangular solve 计算。`sqrt(h*)` 是该模型下对 source response 加权 L2 扰动的最坏情形算子范数；W 是 animal-balancing 权重，不是已知的 inverse-noise covariance。因此 h 不是标准误、noise variance 或生物不稳定性；没有额外协方差假设时不能把 `σ²h` 当作预测方差。

对嵌套模型，用基准设计 `X0` 与增加列 `v`，令 `γ=(X0'WX0)^(-1)X0'Wv`、`u=v-X0γ`、`u*=v*-x0*γ`，则精确有 `h_H=h_0+(u*)²/(u'Wu)`。这里 history 相对 level 增加 `z`；相对 recent-only 可在 `(r,m,1)` 基底中视为增加 `m`。因此 history 的 h 不小于 level/recent-only 是设计子空间恒等式，不是拟合效果或生物学结论。130 个 channel case 的差值全为正；history−level 的 min/median/max 为 `0.000132 / 1.320165 / 40.715278`，history−recent-only 为 `0.000020 / 1.026518 / 78.989869`。donor 截距模型 h=1（最大偏差 `4.44e-16`）。QR 对 Gram 方程的最大绝对差 `5.68e-14`；两种 Schur 增量恒等式最大残差分别 `7.11e-14` 和 `1.10e-13`。现有序列化设计奇异值与从 X 几何重算值的最大绝对差 `8.88e-16`。

增加一列造成的估计敏感性可能增加方差，也可能减少偏差；这里没有响应噪声模型，不把 observed losses 解释成条件互信息，也不把大 h 归因为误差或“positive history / neural memory”。没有阈值、排除或选择赢家。

## h、source D 与既有 signed loss（分层呈现）

每行 `h` 的范围/中位数均以 channel cases 计（不能当作独立动物）；loss 是沿用已存在的 animal×AN 重复平均 `recent_only_minus_history`，其 N 是右列动物数。`D` 是严格 complete donor animal 数，不是 record Kish N；同时列出 source record 数仅用于描述 repeats。

| AN / lag | channel cases；目标 animal×AN N | D source animals min/median/max；source records min/median/max | h history min/median/max | h level min/median/max | h recent-only min/median/max | 既有 animal-level `recent_only_minus_history` median [range]；+/− |
|---|---:|---|---|---|---|---|
| AN0 / 1 | 38；11 | 5 / 10 / 10；5 / 11 / 11 | 1.014 / 3.352 / 72.598 | 1.001 / 1.249 / 71.740 | 1.005 / 1.421 / 23.997 | −0.014094 [−0.274705, 0.021771]；3 / 8 |
| AN0 / 5 | 38；11 | 5 / 10 / 10；5 / 11 / 11 | 1.002 / 3.544 / 27.293 | 1.000 / 1.544 / 10.075 | 1.000 / 1.522 / 20.977 | +0.003356 [−0.065454, 0.049385]；6 / 5 |
| AN1 / 1 | 27；8 | 5 / 6 / 6；5 / 6 / 6 | 1.000 / 3.424 / 101.033 | 1.000 / 1.311 / 60.318 | 1.000 / 1.451 / 37.886 | +0.129749 [−0.121288, 0.749613]；5 / 3 |
| AN1 / 5 | 27；8 | 5 / 6 / 6；5 / 6 / 6 | 1.089 / 4.691 / 32.765 | 1.021 / 1.297 / 11.507 | 1.002 / 1.559 / 19.244 | +0.078534 [−0.299420, 0.409667]；5 / 3 |

整体固定 target animal×AN 分母仍为 AN0=11、AN1=8；AN strata 不合并。通道 h 与 animal-level loss 分属不同聚合层，本表不是 h-loss 相关性检验。完整通道、record 与 repeat/animal case 对照分别见 JSON 的 `paired_channel_cases_all_130`、`existing_record_level_cases_all_40`、`existing_animal_an_repeat_averaged_cases_all_38`；record 先对 common channels 求均值，再按 expected repeats 等权聚合到 animal×AN，未把 130 个通道当作生物学 N。

加权中心化 m,z 的相关及无量纲标准化条件数（每 AN×lag 的 channel-case 范围/中位数）依次为：

| AN / lag | weighted corr(m,z) min / median / max | standardized κ(m,z) min / median / max |
|---|---|---|
| AN0 / 1 | −0.925 / −0.747 / 0.701 | 1.131 / 2.630 / 5.066 |
| AN0 / 5 | −0.569 / −0.096 / 0.889 | 1.051 / 1.621 / 4.121 |
| AN1 / 1 | −0.809 / −0.083 / 0.596 | 1.006 / 1.439 / 3.077 |
| AN1 / 5 | −0.584 / 0.060 / 0.899 | 1.005 / 1.323 / 4.347 |

按 152 个已拟合 source design 的序列化 singular values 算 raw `κ=max(s)/min(s)`，history 的 min/median/max 是 `5.779 / 10.648 / 22.416`，level `1.683 / 3.884 / 14.850`，recent-only `1.810 / 3.281 / 10.073`，donor 截距 `1 / 1 / 1`。raw κ 依赖列的单位和基底，不设阈值，也不单独据此诊断共线性；标准化相关/κ 仅补充展示 m,z source geometry。

## 全 40 组 projection idealization crosscheck

`projection_crosscheck.json` 对 20 records×2 lag 的全部 40 个 metadata geometry 建立明确的 6000 维 `m,r,z=r−m,y-window` 权重向量，并用 `Q=I−11'/N−qq'/sum(q²)` 做秩二残差化；frame bounds 与每个对应 feature row 完全一致。显式 Q gram 与标量恒等式的最大绝对差 `2.66e-18`，Gram 对称性残差 `3.00e-18`，interval overlap 公式交叉残差 `2.60e-18`。标量式为 `w_A'Qw_B = w_A'w_B − (sum w_A)(sum w_B)/N − (q'w_A)(q'w_B)/(q'q)`；两个归一化 interval mean 下即 overlap/(n_A n_B)−1/N−μ_Aμ_B/S。

这是**声明的普通 OLS 全局线性 detrend 理想化**，不是对上游实现的验证。若额外假设预 detrend 信号为球形白高斯噪声，则 `Qx` 在 `range(Q)` 内各向同性；若 `s` 是与 `||Qx||` 成比例的全序列残差 SD，归一化后的残差方向均匀，因此 `E[(Qx)(Qx)'/s²]=常数×Q`。于是线性形式的总体协方差/相关（及相应总体 R² 几何）与 Q Gram 成比例/保持；这不是任意有色或非高斯数据下可将随机分母提出期望的通用结论。该理想化只展示“非动力学依赖可能存在”，不解释或分摊 observed history loss gain 的任何比例。

三段互不重叠 cycle means 若使用精确 frame center `c_i`，对比向量 `v=(c₂−c₃)w₁+(c₃−c₁)w₂+(c₁−c₂)w₃` 的权重和与一阶 frame-time moment 都为零；所以 `v'Y` 对**任意系数选择下被减去的加性仿射趋势 `a+bq`**不变，并由此得到 `v'Q=v'`。统一正 SD 归一化也保留 `sign(v'Y)`。这只消去当前精确 frame clock 上的仿射分量，不解决上游 QC/filtering/nonlinear support，也会同时去掉真实的 affine biological component。整数取整导致周期长度/中心不等时，普通等间距二阶差分不一定消除 frame-time 斜率。本次只审查代数与 metadata，未算任何 neural contrast、曲率/sign feature 或预测模型。

## 可复现执行

从仓库根目录运行：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_dynamics_identifiability/sensitivity/analyze_sensitivity.py
```

脚本实际生成 `sensitivity_results.json` 与 `projection_crosscheck.json`；所有旧结果、协议、audit/preflight 与 window-plan 的 SHA-256 均写在输出中。
