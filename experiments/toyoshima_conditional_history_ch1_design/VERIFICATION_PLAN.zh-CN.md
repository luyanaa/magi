# CH-1 验证计划

_本计划界定 CH-1 的确定性 oracle 验证、两份非生产 synthetic fixtures 与真实任务的授权边界。规范参数见 [protocol.json](./protocol.json)，科学命题见 [EXPERIMENT_CARD.zh-CN.md](./EXPERIMENT_CARD.zh-CN.md)。_

---

## 📋 权限与验证对象

| 活动 | CH-1 scope | 当前运行边界 |
| --- | --- | --- |
| 解析 oracle 与确定性数值验证 | 四个 matched templates；含全部 lambda=0 分支 | 确定性检查，不生成轨迹 |
| Synthetic implementation fixtures | 恰好两个指定的完整 6,000-frame datasets | 当前 scope 仅限这两份；runtime permission 由独立 receipt 绑定 |
| 真实记录分析 | 四个 record-fold tasks | 实现/验证时不 decode 或训练真实 Y；须通过 source/metadata preflight 和 Phase 1 verification，再由 DIRECTOR 发行新 receipt |
| 额外 synthetic Monte Carlo profile | 不属于 CH-1 | 未定义、未授权，不是待实现占位 |

本轮明确允许两份 fixture 的有限实现验证；但 protocol 保持 design-only execution/training/decode/replay flags 为 `false`，不自行充当 runtime receipt。DIRECTOR 审阅三份 CH-1 文件并放行实现后，运行两份 fixture 仍须用独立 receipt 绑定本计划的精确范围，不需再推定旧 CAL 权限有效。四个真实 task 的新 `execution_authorization` 仅在新 CH protocol/code、source/metadata preflight 与 Phase 1 verification 通过后发行；授权依据是用户对紧邻 CH-1 提案的明确“同意。”及本次上下文，不是旧授权，也不是虚构的“请开始训练”指令。

## 🧮 确定性数学与支持检查

1. **重新枚举支持。** 对每条记录的冻结 `cycle_edges_frame` 和每个 inner/final frame block $[a,b)$，直接从整数帧枚举 `max(a,58) <= u < b-29`。逐项核对 [protocol.json](./protocol.json) 的 stage 和 test-cycle origin counts；不读、平移或裁切旧 origin 列。断言 `u-58 >= 0`、$u$ 在 stage block 内、`u+29 < b`、cycle attribution 依据 $u$，且两臂 origin 序列逐元素相同。
2. **输入契约。** 对所有支持检查 baseline 是 literal full `Y_u` + `x_(u-29)` + 完整 `D_h(u)`；History 只把 `x_(u-58)` 追加在末尾。断言没有独立重复的当前 PCA `x_u`、没有额外 lag、target 仅是 3D `x_(u+29)`。核对 D 的顺序为原始 `u_nom[u:u+29]`（含 u）29 个值在前，再接以冻结 rounded analysis-phase 字段计算的 `phi(u)` sin/cos 1–4；不得用 exact qualification clock。
3. **共同坐标与权重。** 确认两臂逐 stage 共用 fit-frame-only PCA chart、fit/calibration/validation/test support、target 与 cycle weights；模型输入 scaler 仍各自在 fit origins 上拟合。验证输出维数 3、identity scale，禁止跨 fold chart 对齐。
4. **sourceVAR2 oracle。** 对四个匹配 record-fold source templates，按 frozen source 参数解析构造 one-step 条件律；在确定性 probe points 比较 baseline 与 history oracle log density。绝对差需不超过 `1e-10` nats（仅 float64 实现容差，不是科学等效界限）；oracle expected `Δ_CH=0`。
5. **matched residual oracle。** 对四个 templates 验证 `lambda=0` 的 baseline/history law 一致且 expected `Δ_CH=0`。对 `lambda=0.5` 独立从 residual recurrence 推导并数值核对 `p_base=N(m_(u+h),I_3)`、`p_history=N(m_(u+h)+lambda*rho,(1-lambda^2)I_3)`、`E[Δ_CH]=1.5*log(1-lambda^2)=-0.43152310867767135` nats。按 `NLL_history-NLL_baseline` 方向校验负号，不借用旧 composed-minus-direct `g`。检查两种 K bracket 定义，但不把它们解释为真实噪声来源。

## 🧪 两个 synthetic implementation fixtures

只有下列两个新生成的完整数据集可用于当前 preflight；每个数据集都由同一个 trajectory seed 生成，并供 baseline/history 两头共享。两 fixture 覆盖两条记录、两个 folds、两个 K brackets、充分 sourceVAR2 与已知 older-lag 路径。lambda=0 分支用上节解析检查覆盖全部四个 templates，不再额外生成 lambda=0 trajectory。

| Profile fixture | DGM | Template | Innovation bracket | 用途 |
| --- | --- | --- | --- | --- |
| 1 | sourceVAR2 | `6_1` | `K_AR095` | 已知充分 null |
| 2 | matched `lambda=0.5` | `4_2` | `K_I` | 已知 older-lag 增量 |

每个 fixture 使用全新 verification namespace，重新生成完整 6,000-frame synthetic data，并按该 record/fold 走完整 pipeline：stage transforms、内层所有 K/η 候选与 native 3D calibration、native 3D validation selection、final refit/calibration、synthetic outer-test 精确 NLL。每个数据集两臂共享 trajectory / chart / support / weights；trajectory seed 不含 arm/head 名。GMM initialization seeds 固定为 0–7。不得引用旧 fixtures 或旧卡 finite scores 作为 CH-1 证据。

该 preflight 只验证可执行流程、形状、隔离、seed 和显式状态处理。有限 fixture 上 `Δ_CH` 的正/负/零不构成工程验收条件，不与解析 oracle 设方向阈值；两份 fixtures 不能量化 CH 有限拟合误差或假阳性率，也不进入生物留出证据。单个已声明 candidate/start failure 仅审计并排除该失败项，其他预先定义的有效候选继续；`finite_at_iteration_cap` 与 `calibration_temperature_boundary` 按有效状态处理。全 grid 无有效候选，或选中配置的 final refit/final calibration/final score 失败，均须保留 trace 并令该 fixture/model readiness 不通过；不得换 runner-up、删行或重抽种子。`unexpected_exception` 必须保持该状态，不能重标为 expected candidate failure。旧 CAL Monte Carlo 结果不是 CH-1 证据。

## ⚙️ 模型与隔离断言

- 每个 head 只拟合目标 $x_{u+29}$；candidate grid、K2 0–7 初始化、η shrinkage、native 3D T 网格、tie-break、failure policy 必须与 protocol 一致。
- 每个候选先独立在 calibration support 选 native 3D T，再以 calibrated native 3D validation NLL 选 K/η；final 只 refit、重校准并 test 一次。确认没有旧 `state_h` composed-6D selection、composed target、测试调参或额外模型头。
- Score 直接由两个条件密度精确计算。确认未执行 forecast draws、ES、ED、sampler、bootstrap、frame/cycle p-value 或 post-hoc threshold。
- Test support 仍按模型训练/选择/校准隔离；报告需同时注明真实 test periods 已被前序研究看过，因此 study-level 结论仍是回顾性探索性。

## ✅ 完成判据与真实任务边界

工程 readiness 要求两份 fixture 均完成两头的完整 normative candidate selection、final refit/calibration 路径，且每头在所有支持 origins 上都有 finite native 3D scores。仅有 failure metadata 不算完成；若全 grid 无效或最终配置失败，保留 trace 且 readiness 不通过。允许单个 candidate/start failure 在审计后按既定规则继续；`finite_at_iteration_cap` 与 `calibration_temperature_boundary` 是有效状态。科学分数方向不属于工程验收条件；真实 task 的科学输赢也没有门槛。

CH-1 正式真实 scope 是四个 record-fold tasks（record 4/6 × fold 1/2），其支持、折分、两臂和完整候选流程均在 protocol 中定义。实现/验证阶段不得 decode 或 fit 真实 Y；待新 protocol/code/source/metadata preflight/Phase 1 verification 通过后，DIRECTOR 才发行绑定该 CH-1 规格的新独立 `execution_authorization`，随后仅运行这四个 task。不存在 CH-1 synthetic Monte Carlo profile；旧 CAL flags 与结果均不迁移，两个 synthetic fixtures 也不构成新的生物留出。