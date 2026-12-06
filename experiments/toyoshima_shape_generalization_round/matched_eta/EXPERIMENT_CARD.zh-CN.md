# H_reg（matched_eta）：X0 锚定 eta 的误差形状比较

_状态：FROZEN_DESIGN_EXECUTION_SEPARATE。Main 已接受 Gate1 并授权仅 `matched_eta` implementation 与 synthetic-only full CLI smoke；不授权 real cohort execution。真实运行须待实际 audit 后另行 Main release。_

---

## 🎯 问题与 claim 范围

在每个 outer unit 上保持**原始 full-P 条件均值**、source-OOF errors、输入特征、权重、scalers/RMS 与 K=2 zero-conditional-mean shape model 不变时，X1=`[B,Vprefix,d]` 是否在与 X0=`[B,Vprefix]` 相同、仅由 X0 source-only nested LOAO 选择的 eta 下，取得较低的 held-target centered-error NLL2？

两 arm 都使用完全相同的 `m_P=g+rho*d+E_P[e|B]`，所以 `d` 已进入 shared P mean。本卡只比较**P mean 之外**的 error-shape context，不是 d-free 对 d-present forecast、history causality 或条件互信息估计。负 contrast 也不能区分真实误差 covariance 信息与共同 P mean misspecification；相同 eta 不等于相同容量/拟合/聚类。

## 📋 继承的固定基底

继承旧 H_shape frozen protocol/card/model 中的数据、source P-policy 嵌套、K=2 零均值模型、feature/scaler/RMS、seed/shrinkage/convergence/numerical/failure 规则与 raw NLL2，不重写或更改。队列为 17 physical animals、19 animal|AN units、19 eligible same-record `[RIMR,RMED]` records、1,176 target rows；AN0/AN1 各 11/8 units。record 24 仍是 unsupported missing RIMR；record 23 保留。外层 target h 从其所有记录和 AN 的训练中排除；拟合同 AN source roster。

每行使用旧注册权重 `w_i=1/(17*U_a*R_u*T_r)`。任何必需行失败使 full-support contrast unavailable；不删行/动物、不丢有限极端、不作缺失后重加权。数据已暴露，whole-trace upstream detrend/normalization 与 filter/fill support 未知、nominal phase 不等于已验证 delivery；无 causal/online/Markov/noise/population/fresh-confirmation 或统计检验、阈值、AN/animal veto、global PASS。

## ⚙️ 唯一 eta 规则与新增拟合

对 outer unit `u=(h,AN)`，直接复用旧 selection 中的 `eta0_u`：它是原 X0 在同 AN source `S=AN\{h}` 上的 source-only nested LOAO 选择，eta grid `{0.05,0.10,0.25,0.50,1.00}`。该旧 selector 对每个 validation v 重建 `Q=S\{v}` source OOF stack，用 `Ppolicy(Q)`/`G^Q` 预测 v；按旧规则记录内 row-mean、记录等权、动物等权。任一预定 validation cell 缺失则候选不可用，精确并列取较大 eta。**不重跑选择、不为 X1 另选 eta、不增加网格。**

- X0 outer 模型及逐行 score 原样复用；原 full-P 均值、source OOF 栈、权重与 `e=Y-m_P` 均不变。
- X1 在同一冻结 stack/scaler/shared output RMS 上以 `eta0_u` 拟合。若序列化数值缺失，只允许依冻结定义与精确 source records 确定性重建并核对相同 features、source OOF stack、scalers/RMS；禁止改定义、权重或重拟合 P/X0。仅在 arm、eta、输入、frozen model/code、ordered source records 与 source-stack identity 完全匹配时复用旧 X1 fit；否则只新建缺失 outer X1 cell。
- Metadata inventory：19 units 中 6 个 X0/X1 eta 相同，可候选复用旧 X1 outer fits；13 个不同，须拟合 X1 at X0 eta。新建 inner eta cells、P cells、X0 fits 均为 0。以下手列 unit/eta 仅作只读 inventory cross-check，不得供执行选 eta；运行必须从 pinned source selector artifact 读取 `eta0_u`：`2|0:0.05, 4|0:0.25, 5|0:0.5, 6|0:0.1, 7|0:0.05, 15|0:0.25, 9|1:0.5, 11|1:0.5, 12|1:0.1, 14|1:0.1, 15|1:0.5, 20|0:0.1, 22|0:0.25`。这是只读 coverage 结果，不是运行结果；任何复用仍须 exact cache identity 验证。

## 📊 Primary 与预锁定次要分解

逐行 `ell_i(arm,eta)=-0.5*log q_raw(e_i|X_i;arm,eta)`；唯一 primary：

`Delta_matched = Σ_i w_i [ell_i(X1,eta0_u)-ell_i(X0,eta0_u)]`，使用完整 1,176 行与原权重。负值只表示该 finite matched-eta X1 policy 的 NLL2 较低；非负只反驳本有限策略的 improvement。

同时报告锁定的**纯算术分解**：

`Delta_original = Delta_matched + [L(old X1 at eta1)-L(new X1 at eta0)]`

其中 `L` 为同一固定权重平均 raw NLL2，`eta1` 是旧 X1 independently selected eta，`eta0` 是旧 X0-selected eta；X0 模型和分数不变。方括号是 selector-policy 的有限风险增量，不是独特机理/因果归因。无 eta sweep。若任一 required X1 row 不可用，matched contrast 与分解项均 unavailable，不能以部分行替代。

## 🧭 解释竞争与核验门

| 解释 | 预测或反证范围 |
| --- | --- |
| H1：在共同 P mean 下，d 提供 finite error-shape 增量 | 完整支持下 `Delta_matched<0`；非负只反驳该 matched policy，不反驳其他 shape effect |
| H2：旧 X1 独立选 eta 贡献旧 contrast 的一部分 | 展示上式；selector increment 符号不预设，也不作因果归因 |
| H3：d 可预测共同 P mean 的误差项 | 即使 X1 较好，仍不能识别 covariance 与 common mean-bias contribution |
| indeterminate | 任一注册 source fold、fit、prediction、row score 缺失时报告 unavailable；不 fallback、不减支持、不重权 |

后续 Main release 前核验：旧 full-P mean/source records、source-OOF stack、weights、features/scalers/RMS 与 X0 row scores 未改变；`eta0` 只来自原 X0 LOAO 且 folds/ties 完整；逐一核对 6 个 reusable、13 个新 X1 identities。继承旧 oracle 对 zero conditional mean 与 raw density 的工程证明；release 后独立复算 1,176 行、primary 与分解。合成数值证明不是科学结果。
Gate 1 后、任何真实运行前，各卡须经一次实际 subprocess 全 CLI synthetic-only smoke：`python -B -m experiments.toyoshima_shape_generalization_round.runner matched-eta --synthetic-smoke`；隔离临时 new-root cache/output，记录 argv/cwd/environment、分开捕获 stdout/stderr 与 exit code（预期 0），断言预期 artifact/status 且旧 roots 无写入。环境显式设 `PYTHONDONTWRITEBYTECODE=1`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`VECLIB_MAXIMUM_THREADS=1`、`NUMEXPR_NUM_THREADS=1`。扰动仅限严格晚于 origin 且晚于 registered target-label window 的后缀、标签保持固定，此时同 origin features/mP/prediction/score 不变；另在 prefix 固定时修改 future `Y`，features/mP/prediction 不变，score 必须按改变后的 `Y` 重算。缺 label 时 finite forecast 不变、状态为 `target_label_unavailable`、固定支持 contrast unavailable 且不重归一化。容差：mP atol/rtol `1e-10`；source scaler/RMS atol `1e-12`、rtol `1e-10`；逐行 raw NLL2 atol `1e-9`、rtol `1e-10`；row weight atol `1e-15`、rtol `0`；primary delta atol `1e-9`、rtol `1e-10`。ID、support/index/folds、eta、status 必须精确；独立复算 K2 density 与 raw-scale Jacobian，不调用 producer score helper。

## 🔗 固定来源

- 旧 [H_shape protocol](../../toyoshima_residual_cards/shape/protocol.json)（SHA-256 `2f479117…`）、[card](../../toyoshima_residual_cards/shape/EXPERIMENT_CARD.zh-CN.md)（`4f1cef76…`）、[model](../../toyoshima_residual_cards/shape/model.py)（`420247b3…`）、[run](../../toyoshima_residual_cards/shape/run.py)（`2014bb5f…`）
- 历史只读 [selection](../../toyoshima_residual_cards/shape/selection_shape.json)（`e6a293bf…`）与 [results](../../toyoshima_residual_cards/shape/results_shape.json)（`a4ad3c06…`）；不得用 outcome 重新选择本卡 policy
- 原始 [baseline](../../toyoshima_residual_cards/baseline.py)、[mode-transition protocol](../../toyoshima_mode_transition_design/protocol.json) 与 [source plan](../../toyoshima_state_sufficiency/source_plan.json)
- 共享数值依赖在新 freeze 时同时 pin：[baseline.py](../../toyoshima_residual_cards/baseline.py) SHA-256 `94d5caea4b5fefe4db36b56b877373d856d2af63e4a7a3adf9a48870c42099cf`；[mean/model.py](../../toyoshima_residual_cards/mean/model.py) `c67aed8c03411524d698eb0dd14ea41cb7dc15d5f386c3682ecf3c887316df91`；[mean/run.py](../../toyoshima_residual_cards/mean/run.py) `f5313dd45e561049d6352434e517bf32191663036cf8f5304504f1372fc7aa69`（若用 PolicyMemo/meananchor 则为依赖）。

旧实验与 cache 只读。本设计已冻结；当前仅授权 matched_eta 实现与合成全路径 smoke，不授权任何真实数据读取、拟合、预测或评分。