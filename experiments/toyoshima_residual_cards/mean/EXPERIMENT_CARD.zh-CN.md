# H_mean：固定 persistence 后的残差条件均值

_状态：FROZEN_DESIGN_NOT_RUN（仅科学设计冻结；未读取新真实 cohort 响应值、未做真实 cohort 拟合/预测/评分，也未授权这些操作。Main 单独授权的 shared `Ppolicy(Q)` synthetic checks 允许进行，但不构成真实 cohort 结果。两卡已在任何新 held-target score 前共同冻结。执行顺序固定为先完成 H_mean，再完成其独立结果审计，之后才允许实现/运行 H_shape）。_

## 问题与边界

**问题：**固定原先 source-calibrated persistence `P` 的 held-animal 条件均值后，source-only 的 residual conditional-mean correction 是否降低留出 physical animal 的下一窗 `MSE_2`？若降低，改善是否超出只用共同背景 `B` 作残差校准的控制模型？

观测仍只是旧 Toyoshima YC2.60 processed ratio `[RIMR, RMED]` 的同窗、无重叠、名义 10 秒窗均值；不是 raw movie、YFP/CFP 通道或物理浓度。沿用旧冻结 protocol 的 cycle-4 几何、前六窗 prefix、`j=5` 首个 origin、target `Z_(j+1)`、source-only `G` 与相位/时间上下文。`d=Z_j-g_j` 含 current prefix point，不是 past-only innovation。旧结果是同一已暴露 cohort；未知上游全程 detrend/normalization 与 filter/fill 时间支持、nominal phase 不等于实际 delivery。不得声称在线/因果/内在神经控制/Markov/物理噪声机制/独立复现/总体效应。

固定支持为 17 physical animals、19 animal×AN units、19 ordered same-record `[RIMR, RMED]` records、1,176 target rows。AN0/AN1 各自拟合；任何目标动物从全部 record 与两个 AN 的 source folds 排除，但每个模型只用同一 AN donor。record 24 按旧规则记 unsupported（缺 RIMR），record 23 保留且为 AN0/R1/T54。评分权重逐行固定为 `1/(17 U_a R_u T_r)`；任何 registered primary pair 技术缺失使完整支持 contrast unavailable，绝不删行、重归一化或改支持。无 p/CI/bootstrap/permutation/equivalence/阈值/global PASS，也无 median/majority/all-animal/stratum 效果 veto。

## 固定的 full-P 均值和估计量

每个 outer held animal 的基准均值固定为**旧 registered round 的原 full-P 条件混合均值**：`m_P = g + rho*d + E_P[e|B]`，`e=Y-g-rho*d`。读取/重用其 identity-verified old selected model 与分析式 mixture mean；不重新选择 `rho,eta`，不以 H_mean held score 选择均值/基线，也不替换成 `g+rho*d`、last-value、线性 rho 或别的易算基线。若旧 selected model identity 不符则该 fold 明确 unavailable，不 fallback。

对于任意同 AN donor pool `Q`，定义 `Ppolicy(Q)` 为原有限 P 策略：只在 `Q` 内做 physical-animal LOAO 选择 `(rho,eta)`；每个 inner validation `v` 的候选模型在 `Q\\{v}` 上拟合，训练 animals 的 `G` 逐 animal cross-fit，验证 `v` 的 prefix `G` 仅用 `Q\\{v}`；按旧 raw-coordinate `NLL_2`、旧 animal/record aggregation 和旧 tie/failure rule 选择。最后在 `Q` 上以训练 animals 的 cross-fitted `G` 特征拟合选中的 P，预测外部 animal 时用 `G^Q`。每个 `G` 都严格是对应 source pool 的 moment estimates；背景/mixture/scaler/hyperparameters 一律不接触被排除物理动物。

### 真正的 source OOF residual stack

Outer target `h` 的 donor 集合 `S=AN_group\\{h}`。对每个 source animal `a∈S`，只用 `Ppolicy(S\\{a})` 预测 `a`，产生

`u_a = Y_a - m_P^(S\\{a})(a)`，

并用同一 `S\\{a}` 的 `G` 生成其 `B,d`。即 `a` 的标签既不进入 residual prediction，也不进入该 P policy 的 `rho/eta` 选择、source moments 或 scaler。OOF residual 的训练 baseline 是 |S|-1 donors；最终 held target baseline 是旧原 full-P 的 |S| donors。这一 donor-count transport/calibration 差异是明确限制，不能把改善称为真实 conditional innovation/noise。

## 有限校正模型、控制与 source-only 调参

- **P（固定基线）：**原 full-P 均值 `m_P`。
- **P+B（factor-only 控制）：**`m_P + f_B(B)`，用上面的 source OOF `u` 拟合多输出 ridge residual regression。
- **P+B+d（唯一 H_mean 变体）：**`m_P + f_Bd(B,d)`；同一个训练 residual stack 和同一个 ridge 算法，只比控制多两个 current-`d` 坐标。

特征按该 AN 的 source-OOF rows 计算 weighted population mean/SD 并标准化（精确零 SD 设 1、保留维度）；`u` 输出也按 source OOF weighted mean/SD 标准化（零 SD 设 1）。权重 `w_i=1/(D_s R_a T_r)`，即 donor animal→记录→窗口等权后归一为和 1。固定 `lambda=0.1`，解

`min_(b0,beta) sum_i w_i ||u_z,i - b0 - beta^T x_z,i||^2 + 0.1 ||beta||_F^2`,

intercept 不惩罚，预测反变换回 raw residual units。此 lambda 在本卡 score 前固定，不以外层/内层 outcomes 选择；P+B 与 P+B+d 共用它。没有 nonlinear feature、history embedding、lag search 或额外模型族。

不做 correction-level inner CV。对 outer source `S` 内每个训练动物 `a`，完整生成 `Ppolicy(S\\\\{a})` residual：其中 P 的 rho/eta hyperselection 在 `S\\\\{a}` 内部 LOAO，所有该动物的 `G/B/d` 也只从 `S\\\\{a}` 来。绝不把 outer `S` 选出的 rho/eta 或 outer-S OOF residual 用到训练 `a`。固定正 ridge 是一个预先完整定义的有限策略；它少调一层，避免只有 6/9 source animals 时不稳定的 penalty selection，也减少 H_mean 先行 run 工作，但代价是 lambda 0.1 可能过/欠收缩，结论只适用于这个预定 regularizer。不能因此削弱 P nested source isolation 或换简化基线。

## 唯一主分数和结果读法

在 raw processed-ratio 坐标中，`MSE_2(m,Y)=||Y-m||²/2`。固定支持上报告：

1. 主 contrast `Δ_mean_vs_P = mean_w[MSE_2(P+B+d)-MSE_2(P)]`；小于 0 表示该 finite d-enabled correction 比原 P 的固定政策 MSE2 低。
2. 必要 d-specific 对照 `Δ_mean_d_vs_B = mean_w[MSE_2(P+B+d)-MSE_2(P+B)]`；小于 0 才支持在 B-only residual calibration 之外，加入当前 d 有增量价值。
3. 校准诊断 `Δ_mean_B_vs_P = mean_w[MSE_2(P+B)-MSE_2(P)]`。

若 `Δ_mean_vs_P<0` 但 `Δ_mean_d_vs_B>=0`，只能说校正可能改善 P，不能归因于 d；若两个都小于 0，只支持本队列上这套 source-fitted ridge `B+d` policy 对固定支持预测分数较低。非负/失败只约束该有限 estimator，不表示所有条件均值或动力学不存在。全程保留动物/unit 描述统计但不作 veto；不作 inferential uncertainty/threshold。

必须同时讨论的竞争解释：P 的 rho/eta 按 NLL2 选，固定 ridge 的残差系数按 MSE2 拟合（lambda=0.1 不是 MSE2-tuned optimum），objective mismatch/基线 calibration 可产生收益；旧 rho grid 粗，细化 rho 或直接优化 MSE2 的 P policy 未检验；OOF 训练基线比 held-target 原 full-P 少一个 donor，存在小样本 stacking transport 偏差。

## 选择与竞争设计

选直接按 held-target `MSE_2` 目标训练的低维、多输出 ridge residual correction，而非再拟合一个能同时改变 mean/shape 的联合密度；相同 source-OOF residual stack 上的 `B`-only 对照辨别 d 增益与 B-only 校准。备选是 source-LOAO 选 lambda，但仅 6/9 outer-source animals 时 penalty CV 增加一层 nested P fit、选择方差也大；故预先固定正 `lambda=0.1`（feature/output 标准化、OOF 权重归一后，对 collinear B/d predictors 作温和尺度相对稳定化），不是声称它最优。完整 `Ppolicy(S\\\\{a})` hyperselection/source G isolation 不降级。保留原 P 粗 rho grid、不追加搜索：P 按 NLL2 选而 correction 系数按 MSE2 拟合，objective mismatch/有限 calibration 与 finer rho/direct MSE2-P 都是竞争解释；绝不把 correction gain 称为独特 residual law。

## donor / fits 预算与缓存纪律

AN0/AN1 分别有 11/8 个单位动物，outer source donors 为 10/7。`Ppolicy(S\\\\{a})` 内部 P 选择最深 source candidate pool 排除完整 roster `{h,a,v}` 后为 AN0 8、AN1 5 donors；P fit 内为某训练 animal 构造 G 时仍留 7/4 donors，超过旧 G 最低 2 donor。按全 roster 去重，三排除 pools 为 `C(11,3)+C(8,3)=221`；每个固定 25 个 `(rho,eta)` cells，共 5,525 新 P fit cells / 最多 44,200 starts。无 H_mean correction-lambda CV cells；final outer B-only/B+d corrections 为 19×2=38 ridge fits。

H_mean 仅需 221 个三排除 source pools、5,525 个新 P-grid fits（最多 44,200 starts）和 38 个 outer ridge correction fits；不做四排除 pools / correction-lambda CV。运行 receipt 只记录实际 argv/env/UTC/exit/wall time，不作耗时或工作量估计。资源约束：单进程/native threads=1；host 6 CPU/8 GiB total、available RAM unknown、disk free 19.2 GB，detector stdout 无 fingerprint；不把这些总量误报为可用 RAM。

可只读复用旧 83 pair-held pool 的 25 P-grid cells 和 19 个原 outer selected P models，必须使用旧 `_fit_job` exact key 并验证 ordered actual `source_records`/input/code/model/hyperparameters。旧 `FitCache.__init__/load` 只读；绝不 store 到 old root。**纯 P fit identity** 保持旧 immutable fit code/input/model/hyperparameter identity；新 Ppolicy selector/组合算法 hash 另存于 selection/receipt artifact identity，不能把新 selector hash 塞进 pure-fit key 后误称 old cache 不匹配。三排除 missing fits 写新 root；四排除 shape-only fits 在后续 card gate 前不得启动。不能按文件名或 serialized 顶层 `model` 字段猜 family。

## 实施 / 审计门

1. **H_mean implementation + numerical gate**（Main card disposition/release 后、held scoring 前）：校验完整 `.npy` SHA；Ppolicy recursion、source-record sets 与 pure-fit/selection 两层身份；对每个 `a` 确认其从预测自身 residual 的 P fit/hyperselection/G/scaler 排除；fixed weighted ridge 对 synthetic objective；支持、status、raw-unit MSE2 lineage。
2. **H_mean result audit**（先于 H_shape implementation/run）：独立重算三个 fixed-weight contrasts、1,176 paired rows、原 full-P identities、fixed lambda、OOF donor lineage 与失败账本，无 partial-support renormalization。
3. 只有第二门完成后才做 H_shape implementation/numeric gate；H_shape actual result 再经独立 audit 后才能下结果结论。

当前为 FROZEN_DESIGN_NOT_RUN：设计冻结不等于真实 cohort fit 或 held-target score 授权；无科学 PASS。实现前仍须取得 Main 对 H_mean 的单独 run release；H_mean 审计完成前不得实现/运行 H_shape。

## 实现接口与 cache 身份

在获准的实现/验证阶段，以 `python -B`、`sys.dont_write_bytecode=True` 和 fully-qualified package import 调用旧 `runner.load_dataset()`，取得 verified in-memory dataset（该函数无 receipt side effect）。缺失 nested P pool 调旧 `runner._fit_pool(dataset, anesthesia, pool_animals, backend, cells=P_ONLY_25_CELLS, kind="inner", cache=new_root_cache)`，保留旧 `G` cross-fit/weights；P raw-NLL LOAO 选择复用 `_validation_scores`/`_select_candidate` 的 exact语义，固定 lambda 不再开 correction CV。旧 `FitCache.__init__/load` 只读，不对 old cache `store`；纯 P fit key 按旧 `_fit_job` 精确重算并保持 immutable old fit-code/input/model/hyperparameter identity。新 Ppolicy selector/组合代码 hash 另存 selection/receipt artifact identity，不塞进 pure-fit key。serialized payload 顶层 `model` 已被覆盖，必须从重算 job key 确认 family，绝不按路径猜。CompositeCache/新缺失 fits 只写 new root；receipt 绑定 ordered actual `source_records`、输入/full-file SHA、pure-fit key 和新 selection artifact/code identity。
