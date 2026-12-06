# B1 模型规格正式审查

_审查对象：`MODEL_SPEC.zh-CN.md`（快照 `#9334`）与 `model_protocol.json`（快照 `#95FA`），并按已知 B1 科学契约核对；不审旧源码、不读数据、不运行模型。结论只针对设计文档。_

---

> **最终状态（窄复审）：** 对当前 `MODEL_SPEC#6160` 与 `model_protocol.json#7020` 的指定修改均已出现；下方原始发现及 `#9334/#95FA` 行号保留为历史，不回写覆盖。
> **原始检查回执：** parse PASS、63 PASS / 1 FAIL、exit 1。唯一失败项 `path_length_and_no_duplicate_u_t` 的 actual 为 `"m=29 for one-h and m=58 for direct two-h."`、expected 为 `"one_h=29,two_h=58"`；这是无效文字匹配断言，不是数学错误。独立 h/2h、path-dimension 与 `u_t` 未重复断言均 PASS。原 receipt 保留，不改、不重跑、不称 64/64 PASS；不保留或 repin 该 wording test。
> **边界：** 规格层数学缺口已按本次窄范围补齐；实现/数值可用性尚未运行验证，原 checker 进程仍为 exit 1。未读取新来源、训练、运行 synthetic fixture 或解除 HOLD。提供的 method SHA `dd89fc64329641f9b999d8694dc2d5d1c57db5ec49c5fc938bde159e57847620` 未独立核验。


## ✅ 已一致的核心设计

- 主估计器是 `K=1/2` joint shrinkage GMM 的解析条件律；K1 是新定义的单高斯锚点，K2 的初始化、八个 seed、收缩更新、固定迭代上限、cap 状态和训练 joint-score 起点选择均有明确规则。作者没有把它称作单调 ML 或全局最优估计。
- `state_h`、独立 `state_direct_2h`、全 `Y` GMM 与 `[Y_t,x_(t−h)]` GMM 使用同族；`fullY_Ridge_direct_2h` 是另一个明确标出的强基线，文档没有把跨家族差异称为同族嵌套充分性证明，也规定 outer test 不择优参考。这一组合和选择边界可接受。
- 状态/目标顺序、Dirac 复制、无未来状态泄漏、common `2h` 起点、cycle-equal fit 权重、阶段内 PCA 与 input scaler、identity output scaler、一步温度后直接组成、direct/reference 原生 6D validation NLL 选择，以及失败/no-support 的区别均清楚。
- 四阶相位谐波、完整 `u_nom` 路径和联合维数相符：主 `h/2h` 为 46/78；sample6 full-Y/nested 为 155/158；sample4 为 130/133。K1/K2 的 10 格配置、81 点温度网格和不按 test 选型在两文件中一致。
- ES 与 ED 估计式正确；ED cross 项使用不同模型 seed streams，within 项用 off-diagonal 独立 draws，不复用跨模型 CRN；有限负 ED 不截零，MCSE 被限定为数值误差。主 NLL 走 exact log-density，不依赖抽样。

我核对了支持规则及文档内维数，不重算 JSON 中预期 origin counts，也没有运行 synthetic verification。

## 🚫 必须补齐的规格缺口

### 1. 增加真正的 held-out calibration diagnostic

`MODEL_SPEC` 第 67、71、75 行与 JSON `calibration` / `scoring_and_estimands` 只定义了温度拟合、calibration NLL 和 validation/test proper scores；proper score 不是 calibration diagnostic。当前还明确说 calibration 集诊断不是 held-out，但未补充 held-out 校准读数。这不满足继承的 B1 “报告适合所选概率律的 held-out calibration”要求。

最小方案是解析 joint Rosenblatt/PIT，并只把它作为诊断、不作 iid 检验：

- 对 composed law 按 `x1` 三坐标、再 `x2` 三坐标顺序计算；第二因子可条件于真实 `x1`，但须标注这是联合诊断，不是末端边际 forecast。
- 对 direct 6D `(x2,x1)` 仅为 PIT 重排为 `(x1,x2)`，即坐标索引 `(3,4,5,0,1,2)`；对 GMM 逐坐标条件化先前目标分量，使用更新后的混合权重与一维 Gaussian CDF。Ridge Gaussian 同样可解析计算。一步核另对 native `x1` 三坐标报告 PIT。
- 在不参与拟合、温度校准或模型选择的 final outer test 上，按模型、折、记录及 Rosenblatt 条件坐标报告 10 个等宽 bin 计数，以及 PIT 落在中央 50/80/90% 区间的比例（`[0.25,0.75]`、`[0.1,0.9]`、`[0.05,0.95]`）。标明这些是条件 Rosenblatt 坐标，不是原始边际或 6D 椭球覆盖；按周期展示支持，不做 iid p 值、总体 CI 或生物学推断。

把公式、坐标序、报告支持和“不用于选型”写进两个文件；只补 “NLL/ES” 或 `T` 并不够。

### 2. 为 6D forecast law 建立独立、固定的 Monte Carlo IDs 与调用顺序

JSON `fixed_model_ids` 目前列的是 7 个拟合头，其中 `state_h`/`clock_h` 是 3D 一步核；但 ES/ED 实际样本还包括 6D `state_h∘state_h` 与 `clock_h∘clock_h`。`energy_distance_models` 还用自然语言 `"state composition"`，不能直接作为 seed template 中的固定 ID。请分列 fit-head IDs 与 forecast-law IDs，新增并固定 `state_composed_2h`、`clock_product_2h`，明确每个 6D ES/ED draw 使用哪个 ID；不要让 3D kernel ID 同时暗指 6D law。

目前每模型 128 draws / 8 batches 可合理共用于 ES 和 ED；请明确是否复用。建议复用每个 forecast-law ID 的同一批 128 draws；不同 ID 仍按各自 seed 独立，所以 ES 跨模型没有 CRN（这合法，只是没有 CRN 的方差收益），ED cross 项也保持模型间独立。现有 ED 公式/独立性声明正确，不需改估计式。

seed 哈希、PCG64、每样本先抽分量再抽标准正态、composition 先 first 再 later 已有部分定义，但还不能唯一重放 draws。固定每个 `(forecast ID,record,fold,stage,origin,batch)` 的 Generator 初始化、batch 内样本序号、分量抽样调用/边界规则、`standard_normal(d)` 调用和矩阵乘法顺序；composition 每个样本 first draw 后紧接 later draw。还需明确 K1 是否消耗分量随机数（建议不消耗，固定 `k=0`）。版本号不能替代调用顺序规范。

`reference_pairs` 现为 `"A vs B"` 字符串。改成有 `first_id`/`second_id` 的结构并为每个配对风险差规定 `metric(first)-metric(second)`，负值代表 first 的 NLL/ES 较低；energy distance 本身仍是无方向模型分歧。

## ⚠️ 其余必要的一致性澄清

- **相位时钟：** `MODEL_SPEC` 第 32 行的“精确记录周期”容易与资格时钟混淆。两文件应明确 `φ` 只用既有分析相位字段 `f_round,p_round`（JSON 中的 `analysis_phase_*_rounded`）；按精确 rate × manifest 秒数重建的资格时钟只用于周期边界资格，不用于替换 `p_round` 或重建模型相位。不得改写 `u_nom`。
- **Ridge 协方差来源：** JSON 第 204 行已明确 `C` 是 fit residual covariance；主文第 46 行的“残差协方差”应补成“由 fit block 残差估计”，calibration block 只用于选 `T`，不能估计基准 `C`。
- **PCA rank gate：** JSON `coordinates.pca.rank_requirement` 要求至少 3 个通道 SD `≥1e−6`；继承的 B1 契约是至少 3 个非恒定通道，同时 `SD<1e−6` 置尺度 1 且保留。主文第 30 行仍写“非恒定”，两者可能造成不同 stage pass/fail。请定义该条件的精确判定并与继承协议对齐；若有意采用更严格门槛，需在两处明确它是新增资格条件，不可静默加严。

## 🧪 修正独立 synthetic composition 对照

`MODEL_SPEC` 第 89 行“composed joint density 等于两项 native log-density 之和”若仅对同一实现调用两边，属于定义的自比，不能独立验证组成实现。将该项补成一个已知 K1 线性 Gaussian 基准，并与现有 native conditional 解析核独立实现的 6D joint Gaussian 对照。固定驱动下令

`x1=A x0+B x−+c1+e1`，`x2=A x1+B x0+c2+e2`，`e1,e2 iid N(0,Q)`，

则 `m1=A x0+B x−+c1`、`m2=A m1+B x0+c2`；目标顺序 `(x2,x1)` 的均值为 `(m2,m1)`，协方差为

`[[Q+AQAᵀ, AQ], [QAᵀ, Q]]`。

要求独立比较此 6D Gaussian 的 Cholesky log-density 与条件链式 log-density，并以预先固定数值容差对照解析样本均值/协方差；另保留 sampled-`x1` 回馈和改变观测未来 `x1` 不影响 free-run 的检查。本轮不运行 toy 或任何数据。

## 🔒 处置

除上述校准诊断、6D forecast IDs/调用顺序/配对方向、时钟与 Ridge 来源澄清、PCA gate 对齐和独立 K1 composition 对照外，当前两文件的主模型族、同族嵌套参考、独立 Ridge anchor、输入输出维数、拟合/校准/验证顺序及失败策略与已知 B1 契约相容。补齐前此审查不构成数学冻结确认、执行放行或训练批准；本轮未改主文/JSON，未读新来源、运行代码或分析数据。

## 📌 窄复审处置（当前版本）

仅对本次指定段落作窄复核：`MODEL_SPEC#6160` 与 `model_protocol.json#7020` 已补齐前述设计文档修订。PCA rank gate 现按原始 fit-frame `SD>0` 计数，`SD<1e−6` 仍只改尺度且保留；模型 phase 显式取分析 rounded clock，资格时钟与之分开；encoder 使用四阶谐波且主/参考 joint dimensions 匹配。Ridge 基础协方差明确仅由 fit residual 估计。

新 JSON 分离了 fit-head 与 6D forecast-law IDs，并定义两个 product ID、每个 seed 的调用顺序、K1 不消耗类别 uniform、同一 128 draws 复用于 ES/ED、ES 无 CRN、ED 两模型独立流，以及 first-minus-second 风险差方向。Held-out Rosenblatt/PIT 现给出校准温度下的条件 CDF、direct 重排、composed 的 `x1→x2` 条件序、10-bin 与 50/80/90 central-PIT 读数，并禁止 iid 推断或用于选型；公式中按 `TΣ` 更新非空前缀的 mixture 权重，数学上正确。

新增 `known_K1_VAR2_Gaussian6D_fixture` 为独立全联合 Gaussian oracle，明确 `(x2,x1)` 的均值/分块协方差、factorized native density 与独立 6D Cholesky 比较、两种 sampler 的预先固定矩误差门及未反馈未来 `x1` 的 free-generation check。该路径足以替换历史 review 指出的定义自比；它仍是未来实现验证计划，本轮未执行。

**本轮窄结论：** 所列文档修订均满足，指定范围内没有剩余数学设计 blocker；原 `MODEL_SPEC_REVIEW` 发现及旧快照行号保留作历史，不再表示当前草案仍缺这些条款。方法规格在数学上已完整到可进入后续实现审查，但实现、synthetic fixture 和真实训练均未验证，也未批准 release。

**Checker 回执独立处置：** 原 `model_spec_check.json` 仍是 parse PASS、63 PASS / 1 FAIL、exit 1。唯一 FAIL `path_length_and_no_duplicate_u_t` 是无效文字匹配断言（actual `m=29 for one-h and m=58 for direct two-h.`；expected `one_h=29,two_h=58`），不是维数或模型数学失败；独立 h/2h、路径维数和 `u_t` 未重复检查分别 PASS。该文字断言不应作为有效 checker 条目或被重 pin；保留原始失败回执，不重跑、不改规范以迎合它，也不宣称 64 PASS。此回执状态不改变上述数学文档复核，但也不构成任何实现或执行验证。