# H_transport：跨 AN 的零目标域拟合 shape 风险

_状态：FROZEN_DESIGN_EXECUTION_SEPARATE。Main 已接受 Gate1；当前仅另行授权 `matched_eta` implementation 与 synthetic-only full CLI smoke。Transport implementation/执行仍未获授权，须待 matched_eta actual audit 完成及单独 Main release。_

---

## 🎯 研究问题与 claim 边界

**问题：**对每个目标 unit `(h,AN_t)`，仅用相反 AN 的 source domain 拟合并选择完整政策（包括 P mean policy、OOF P errors、G、source scalers/RMS、X0 eta 与两臂 shape fits）后，X1=`[B,Vprefix,d]` 是否比 X0=`[B,Vprefix]` 在 held target centered-error NLL2 上更低？两臂共用完整 source policy 产生的同一个 `mP_source`，X1 也使用 X0 source-only LOAO 所选的共同 eta。

这是**当前已处理分析阶段的有限跨 AN 预测策略风险比较**，不是因果域不变性、纯 covariance transport 或 d-free 对照。两臂共享的 P mean 已经使用 `d`；`Vprefix`/`d` 只构造误差分布条件输入。共同均值可能有偏，centered second moments 仍可包含均值失配。相反方向差异仅作描述。

零目标域拟合只适用于现有 processed inputs 之后的模型拟合/调参；whole-trace 上游 detrend/normalization 与 filter/fill 的时间/域支持未知，因此不得声称 whole pipeline zero-shot 或 online。

## 📋 固定支持与来源纪律

继承旧 H_shape 的 frozen observable、`B/d/Vprefix`、P-policy 选择规则、K=2 zero-mean mixture、seed/shrinkage/convergence/failure 数学、raw NLL2、row-weight 与报告禁项，不在本卡复制或改写；见下文 pinned source links。队列仍为 17 physical animals、19 animal×AN units、19 ordered same-record `[RIMR,RMED]` records、1,176 target rows；AN0/AN1 为 11/8 units、720/456 行。record 24 固定 unsupported；record 23 保留。

目标权重严格使用旧注册值 `w_i=1/(17*U_a*R_u*T_r)`，总和 1；任何必需行缺失令 full-support primary unavailable。target unit 按 `animal|AN` 唯一分区；**不能**按 physical-animal roster 给 AN 分组。共享 physical animals 只有 15、17，跨 AN 时仍先从 source donor roster 中排除目标 h（若存在）。

## ⚙️ 唯一 transport 算法

对目标 `(h,AN_t)` 设 `AN_s=1-AN_t`，`S=A_s` 若 h 不在 source roster，否则 `S=A_s\{h}`。同一 source pool 的所有 target rows 可共用同一个 source 拟合策略；仅各自 target prefix 和 target labels 不同。

| source pool | donor set | 目标方向/约束 |
| --- | --- | --- |
| `AN0` 完整 roster | 11 | 预测 AN1 中不在 AN0 的 target animals |
| `AN1` 完整 roster | 8 | 预测 AN0 中不在 AN1 的 target animals |
| `AN0\{15}`, `AN0\{17}` | 10 each | 排除 source 中的同一 physical h 后预测其 opposite-AN unit |
| `AN1\{15}`, `AN1\{17}` | 7 each | 同上 |

每个 pool 的完整政策按如下顺序建立，且训练/选择数据始终限制在 source AN：

1. **Source P policy。**严格复用旧 P 的 25-cell `(rho,eta)` grid、原始 G own-animal cross-fit、NLL2 validation、record-equal 后 animal-equal 汇总、缺 cell 不可用与原 tie rule。对 full roster，旧 `baseline.pool_kind` 会拒绝完整宇宙；新 root 的薄 adapter 应直接调用旧 frozen `runner._fit_pool`、`_validation_scores`、`_select_candidate`，不改旧 baseline。其 folds `S\{v}` 是旧 outer pool；只复用重算 key 完全一致的 P cell。full-S final refit 使用新 key kind `transport_full_source`、仅写 new-root cache，不与旧身份碰撞。四个 reduced pools 直接复用经核验的原 P anchor/缓存。
2. **Source OOF 栈。**每个 source animal `a∈S` 的 `e_a=Y_a-mP^{S\{a}}(a)` 必须由完整 `Ppolicy(S\{a})` 产生；其 G、P `(rho,eta)`、OOF residual、scaler 与 fitted parameters 均不能见到 a 或任何 target-AN 数据。按 `1/(D_s R_a T_r)` 构造来源权重并归一；任何 registered source row 不完整则该 stack 不可拟合，不作缺失行重加权。
3. **X0-only eta。**在 S 内做 source-animal LOAO：每一 validation `v` 用 Q=`S\{v}` 独立重建 source OOF 栈，X0 在 eta `{0.05,0.10,0.25,0.50,1.00}` 各拟合一次并对 v 评分。依旧按记录内 row mean、记录等权、validation animals 等权的 raw NLL2 选 eta；缺一折候选不可用，exact tie 取较大 eta。**不做 X1 eta-CV**；X1 直接用 eta0(S)。
4. **两臂 shape fit。**对每个不同 S，仅在 source OOF 栈上拟合 X0、X1 两个旧 K=2 zero-conditional-mean shape models，共用 eta0(S)、相同 errors/weights/output RMS；feature scaling 仍依 arm 分别拟合且只用 source。所有旧模型约束与数值失败规则由 pinned protocol/model 继承。
5. **Target inference.**target 记录由 `AN_t` 选择，source policy 的 G/model 由 `AN_s` 提供。预测调用将 `anesthesia=AN_t, animal=h, policy=Ppolicy(S)` 传给复用的 `predict_rows`：`anesthesia` 只选择 target rows，`policy['nuisance']`/`policy['model']` 决定 fitted source law。h 的 observed prefix 仅作为预测输入，计算 `g,d,B,Vprefix` 并由 source `G^S` 与 source P model 重算 `mP_source=g^S+rho_S*d+E_{P^S}[e|B]`；不以该 target prefix 拟合/更新/缩放/选择参数。不可复制原 `h|AN_s` anchor 的 target-mean array（该 array 属于 source AN 记录）；anchor 的 source model/G training law 仅在 identity 匹配后复用。`Y`/future target 仅在将来 Main release 后用于评分。

```mermaid
flowchart LR
    accTitle: Cross AN Transport Policy
    accDescr: Fit and select every part of the predictor on the opposite AN source roster, then apply its source law only to the target animal's observed prefix before later target scoring.

    target_unit[Define target h and AN] --> source_pool[Build opposite-AN S]
    source_pool --> p_policy[Select and fit source P policy]
    p_policy --> oof_stack[Build nested source OOF errors]
    oof_stack --> x0_cv[Select eta by source-only X0 LOAO]
    x0_cv --> shape_fit[Fit X0 and X1 at eta0]
    shape_fit --> target_prefix[Apply source law to target prefix]
    target_prefix --> target_score[Score fixed target rows after release]
```

## 📊 主要 contrast 与描述表

令 target row `e_i=Y_i-mP_source(i)`；两 arm、两 shape models 共用这个 source-fitted mean。以旧 raw two-channel score `ell=-0.5*log q_raw(e|X)` 定义唯一 primary：

`Delta_transport=Σ_(i=1..1176) w_i [ell_i(X1,eta0(S_i))-ell_i(X0,eta0(S_i))]`。

完整支持下负值只表示有限 X1 cross-AN 策略有较低固定权重 centered-error NLL2。任何目标 row 缺 score 时 primary unavailable，不用 partial row、去除有限极端值或事后重归一化。

方向描述按 `AN_s -> AN_t` 给出各方向原 target row weight mass 与该方向内按原权重计算的均值；整体 primary 的 17-physical-animal 权重不变。另按 target `unit` 计算分层描述，行集合必须无重叠并覆盖 1,176 行。Transported P `MSE2=||Y-mP_source||²/2` 只作 calibration/bias diagnostic，不选策略、不判 PASS。

旧 H_shape 或新 matched_eta 的本地模型/对比可以并列作描述背景，但不能用 target outcome 选择 transport；local-vs-transported mean 不是纯 covariance transport effect。两个方向相反不作 AN veto。

## 🧾 预设计 fit/cache 清点

独立只读 coverage 清点（不是拟合/score）报告：6 个唯一 source pools；P policy 有 1,331 个 directed uses（含 refit），其中 873 个 directed cache uses、458 个缺失 uses；去重后仅 1,277 个 unique fit keys（819 cached、458 missing），由 1,275 unique fold keys 加 2 个新 full-source selected-P refit 构成。1,325 个 directed CV scores；四个 reduced selected-P refit 已包含在 outer-fold keys。四个 overlap-reduced pools 的 34 个 directed fold uses 对应 32 个 unique pair pools、800 个 unique P fold cells，全都有 exact cached key；两个 full roster 的 19 个 outer pools 共需 475 个候选 cell，旧缓存仅有19个已选 cell，其余456缺失；另需两个 full-source refit。
另行报告完整 **nested dependency closure**（与上述六个 outer policies 子集分开计数，不可互相替代）：53 个 unique shape stacks（2 full + 19 outer + 32 pair）；221 个 unique Ppolicies（2 full + 19 outer + 83 pair + 117 triple），其中含物理 15/17 的 triples 为 AN0 81、AN1 36；含 15/17 的 quad exclusions 为 AN0 204、AN1 55。该 closure 合计 14,552 个 unique pure-P fit jobs（2 selected full + 19×25 + 83×25 + 221×25 + 259×25），14,094 cached、458 missing。此完整 lineage coverage 不替代前述 1,277/819/458 六个 outer-policy coverage。

Shape fit-cell 预期：full-source X0 LOAO 为 `19×5=95` 个 eta cells，19 个旧 X0 outer fits 是潜在 exact eta-cell reuses、76 个候选缺失；两个 full S 的 X0/X1 final fits 共 4 个新 fit。Reduced pools 已有 X0 内层五 eta 和 X0 final fit；物理动物 15 的两个 reduced source pools 的 X1 eta0 outer 参数 fit 将由 Card A `matched_eta` 的精确 source identity 提供 2 个；不得读取 Card A target outcomes、预测或 score，若所需 source fit 不可用则原样传播 typed failure，不重试/重拟合。物理动物 17 的两 pool 仅在 exact identities 相符时复用。因此 82 个新 shape cells 是**相对旧 root**；Card A 提供 2 个后，Card B 还需 80 个（76 CV + 4 full-source final），两卡合计新增 93 个（Card A 的13 + Card B 的80）。以上均是 planning coverage，不是新运行结果；目标预测/评分与所有真实拟合仍未发生。

Full-source P policy 的 final refit key kind 与同一 source pool 的各 fit cell 身份须清晰区分；复用只按完整 old job key、frozen input/code/model/hyperparameter identity、按顺序的 animals/source_records 校验。旧 root 永远只读，新缺失 fit 若未来获准，仅写本卡 new root。

## 🧭 竞争解释与失败规则

| 候选/竞争解释 | 可观察预测 | 结论边界 |
| --- | --- | --- |
| H1：对向 AN 的有限 source policy 可输运 X0→X1 shape 增量 | 完整支持下 `Delta_transport<0` | 仅支持该 source law/该 processed cohort 的固定策略描述 |
| H2：跨 AN domain/processing shift 或 source P 均值校准不足 | 可能造成 direction 差异、总体恶化或 centered-error score 改变 | 本卡不识别 shift 机理；P MSE2 仅 diagnostic |
| H3：`mP_source` 存在共同 mean-misspecification | 即使 X1 较好，d 仍可能预测误差二阶矩中的共同偏差项 | 不可将结果表述为纯 covariance 或物理/神经噪声效应 |
| 技术/支持失败 | 任一 source policy、nested fold、shape fit、target prefix 或 1,176 行评分失败 | full primary unavailable；不删行、不换 local law、不改 weights、不 fallback |

若 target-AN 的任一记录/label 进入 source fit、CV、G、scaler、RMS 或 eta selection，或物理 h 在 source AN 存在却未被排除，则为 protocol violation，结果作废，不可在评分后修补。不可退化为 target-AN calibration、在目标组其余动物上调参、按 target 分数重选 eta、变更 K/seed/grid/收敛门槛或删除 outlier。

## ✅ Gate 1 后的可核验路径

正式 release 前，复核六个 source pools、相反 AN 和 15/17 物理动物排除；验证每个 target call 的 target-row selector 与 source-law provider 分离，target mean 在目标 prefix 上重算而非复用旧 target-mean array。先核对六个 outer-policy 的 1,331 directed uses / 873 directed cached uses / 458 missing uses，1,277 unique keys（819 cached、458 missing）、1,325 directed CV scores、1,275 unique fold keys、4 个已落入 fold keys 的 reduced refits 和 2 个 full-source refits；再独立核对 nested dependency closure 的 53 stacks、221 Ppolicies、14,552 unique pure-P jobs（14,094 cached、458 missing）及 triple/quad exclusions；nested Ppolicy training lineage 不得用 outer subset 数代替。检查 full-S adapter kind、源记录顺序和 new-root 写边界。逐层检查 `Ppolicy(S\{a})`、每个 X0 CV fold、scaler/RMS/shape fit 都不含 validation animal/target domain，且最终两臂都使用 eta0。执行后独立复算固定权重 contrast、AN unit 行分区、direction masses、P MSE2 diagnostic、缺失状态与完整 1,176-row support。

Gate 1 后、任何真实运行前，执行一次实际 subprocess 完整 CLI synthetic-only smoke：`python -B -m experiments.toyoshima_shape_generalization_round.runner transport --synthetic-smoke`。使用隔离临时 new-root cache/output，记录 argv/cwd/environment，分开捕获 stdout/stderr 与 exit code（预期 0），断言预期 artifact/status 且旧 roots 无写入；环境显式设 `PYTHONDONTWRITEBYTECODE=1`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`VECLIB_MAXIMUM_THREADS=1`、`NUMEXPR_NUM_THREADS=1`。仅扰动严格晚于 origin 与 registered target-label window 的数据、保持标签固定时，同 origin suffix smoke 的 features/mP/prediction/score 不变；另 prefix 固定而修改 future `Y`，features/mP/prediction 不变，score 按修改后的 `Y` 重算。Missing-label smoke 保持 forecast finite、不重归一化，并记录 `target_label_unavailable` / primary unavailable。另断言 dual-AN physical 15/17 从 opposite-AN source pool 排除但各 target row 仍用 target AN 查行，source AN 保留 policy/cache identity。容差：mP atol/rtol `1e-10`；source scaler/RMS atol `1e-12`、rtol `1e-10`；row raw NLL2 atol `1e-9`、rtol `1e-10`；weights atol `1e-15`、rtol `0`；primary atol `1e-9`、rtol `1e-10`。IDs、support/index/fold membership、eta、status 精确一致；独立复算 K2 density 与 raw-scale Jacobian，不调用 producer score helper。

## 🔗 固定来源

- 原始 frozen 设计与 K=2/feature/source math：[H_shape protocol](../../toyoshima_residual_cards/shape/protocol.json) · [H_shape card](../../toyoshima_residual_cards/shape/EXPERIMENT_CARD.zh-CN.md)
- 原始 source policy 与兼容性接口：[baseline.py](../../toyoshima_residual_cards/baseline.py)（特别是 `predict_rows` 的 target-row AN 与 source `policy` 分离）· [frozen runner.py](../../toyoshima_mode_transition_round/runner.py)
- Cohort、ordered panel、processed window geometry 与 source-plan pins：[mode-transition protocol](../../toyoshima_mode_transition_design/protocol.json) · [source plan](../../toyoshima_state_sufficiency/source_plan.json)
- 历史结果只作 provenance，不用于本卡选择：[旧结果摘要](../../toyoshima_residual_cards/shape/RESULTS.zh-CN.md) · [结果 JSON](../../toyoshima_residual_cards/shape/results_shape.json) · [selection JSON](../../toyoshima_residual_cards/shape/selection_shape.json)
- 数值依赖在新 freeze 时一并 pin：[baseline.py](../../toyoshima_residual_cards/baseline.py) SHA-256 `94d5caea4b5fefe4db36b56b877373d856d2af63e4a7a3adf9a48870c42099cf`；[mean/model.py](../../toyoshima_residual_cards/mean/model.py) `c67aed8c03411524d698eb0dd14ea41cb7dc15d5f386c3682ecf3c887316df91`；[mean/run.py](../../toyoshima_residual_cards/mean/run.py) `f5313dd45e561049d6352434e517bf32191663036cf8f5304504f1372fc7aa69`（若用 PolicyMemo/meananchor 则为依赖）。

旧 experiment/cache 只读；本卡不得改写冻结协议或历史结果。