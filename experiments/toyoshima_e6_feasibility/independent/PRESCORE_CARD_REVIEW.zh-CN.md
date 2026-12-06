# 已发布 E6 prescore card 数学/实现契约复核

**状态：当前卡片、实际 producer/schema 已复核；独立 checker 已写但尚未运行，未计算矩阵、秩、条件数或几何分数。** 本文件只记录命令-only 数学/实现契约，不访问 Y、图像时钟或响应结果。

## 结论

卡片的核心估计量与我的独立推导一致：在两段对齐的 60-s primary phase 上，对每一相位拟合任意共同固定函数时，残差为 `−D/2`、`+D/2`，故未归一化 residual Gram 的准确系数是 `1/2`；`G_R ⪯ G_C`，并且只在 `G_C` 可解析的正值子空间上解释 generalized eigenenergy。卡片对 zero-init filter 的差分状态 `δτ`、`v=u(·+60)−u(·)`、合并原事件及 `−60 s` 平移事件、保留到 420-s 前缀末端的 finite transient，也与解析卷积恒等式一致。

## 当前卡片与实际 schema/code 复核

最新 card 已收紧早期审阅中的定义问题，当前数学合同自洽：

1. `m_s(x)` 仅定义在 `x∈[0,60)`，并用两个半窗残差积分表达 phase fold；这与 `G_R=½∫DDᵀ` 完全等价，积分域/周期延拓歧义已消除。
2. 差分输入 `v(r)=u(r+60)-u(r)` 与状态 `δτ` 从 `r=−60` 起推进，合并原始与平移命令事件；前史从 session 0 连续经过，不把 420 s 当作稳态。
3. source 全 540 s 与 target 首 120 s 的窗口明确；滤波状态按完整前缀和各自完整 suffix 构造后才截取积分。
4. `R_raw`、`R_centered` 与增广 `R_augmented` 的归一化对象/零范数列明确；当前 schema 也要求三种归一化 Gram 的 `{10,100,1000}·p·ε64·λmax` 数值秩诊断、条件数范围，以及 5×5/6×6 PSD 特征值与自身范数界。
5. generalized support 由 `R_centered` 的 `100·p·ε64·λmax` 决定，并以 `β=S_C⁻¹V` 映回原系数空间；rank `<5` 时只报告 resolved-support 范围，不用 ridge 或截断替代 null space。
6. 解读边界清楚：这些对象只审计名义命令特征几何，不表示 Y、图像采样率、神经植物、可检测性或 E6 primary 已被验证。

独立 checker 在 `verify_command_moments.py` 中直接对 piecewise 输入做事件分段卷积，以 128 点 Gauss–Legendre 及每个事件区间二分细化核验 `M1/G_raw/G_C/G_aug/G_R`；`v` 卷积明确保留 `[-60,0)` 历史。它输出与当前 `result_schema.json` 同形的五个 case，并把 quadrature 收敛、phase-fold 残差、矩阵恒等式、解析秩预测与 producer 比较放在独立 diagnostics sidecar。跨实现比较包含矩阵与广义特征值；`resolved_beta_basis` 仅比较支持投影子空间/度量恒等式，不比较特征向量符号或排序。

仍需父级的 `ARMED_NO_SCORES` precompute manifest 与明确 GO；当前文件清单中尚无 `identifiability/precompute_manifest.json`。在此之前不运行 CLI、不生成几何数值。

## 解释上限

即便矩阵与主实现一致，也只验证冻结**名义命令特征**的连续时间几何。它不验证 E6 的逐图像时间戳、实测递送、原始/因果 Y、神经机制、β 估计、预测损失或动物级效能。