# 固定最新状态后的条件历史预测：revision 2 实现修复

## 阶段、范围与问题

**修订身份与状态：** `revision_2` 是旧冻结 producer/schema 的独立可执行实现修复，不是新科学实验；旧目录内所有实现、冻结回执、smoke/full 结果与审计均保持只读。此修订修复两个消费者可见缺陷：(1) 已知 target `(S0,S1)` 时先判断空 source，再访问 computed-only history pair；空 source 仍返回 `undefined_source_prior`、null probabilities 与 null score，computed 查表不变量仍显式报错，不使用 KeyError 捕获、宽泛 `.get()`、fallback、平滑或补值；(2) 关闭 `recordRow.forecasts` schema 定义，使原有 score/unit/stratum definitions 回到 `#/$defs` 根层级，结果字段不增不减。科学问题、输入五项及 SHA、模型、支持/zero-pair 规则与统计定义从旧冻结协议继承不变。当前等待独立代码/科学 parity 审查与负责人明确 metadata-freeze 授权；本阶段仅允许 synthetic tests、JSON/AST 检查，不生成新 receipt、真实 pair coverage、scores 或结果。

唯一问题：在相同 AN × literal-neuron strata、同一全动物留出 source fold 与固定目标完整重复记录上，预测未来 `S2` 时，较细条件 `P(S2 | S1,S0)` 相较只给定最近状态的 `P(S2 | S1)`，held-out 三类 Brier 风险描述有何差异；多少目标查询因 source 中未见 `S0,S1` 组合而不可定义？这只是固定最新 `S1` 后加入较早 `S0` 的条件增量探针，不识别二阶齐次 Markov dynamics，不建立任何时间顺序或因果 `F` 结论。它是已暴露数据上的有限队列描述/预测比较，不是因果估计、intrinsic-memory 证明、控制变量识别或外部验证。

候选解释保持并列：可能存在给定 S1 后仍有预测信息的 S0；有限 source 估计的方差/稀疏支持可能抵消任何真实条件改进；动物静态特征、背景混合、未知输入/处理或测量过程可能制造预测差异；同队列选择与目标/source 分布差异也可能影响结果。这里不自动选择或排序机制。

## 固定输入与继承来源

只接受既有 `experiments/toyoshima_direction_consistency/results.json` 的完整结果，按 byte digest 绑定：

- consistency `results.json`: `49a682cf6da42e1fef5b237f0ec64194d6064e6c85bb00037cb067929fc5072d`；
- 配对 `result_schema.json`: `5c9e143ccf9a798b22fa7e702fab8dd58b892866940d694c3a365f797b00e347`；
- 旧 `input_receipt.json`: `2dc685df3a8de56935821ebc71cceabf0ad046516313406c8ad169a562002876`；
- `audit/independent_full_audit.json`: `8689079e0ad47ecc6e1a3c93f5cca4eac1ce19317c7ba0eeebea16d58476431f`；
- `audit/independent_full_receipt.json`: `4e1c4e75f65d060924f67787be2cb53a04d584bb7202a7ab519ed60943ee83e5`。

沿用既有 `source_folds[*].source_joint_cells` 的 exact `J(S0,S1,S2)`；读取同一 fold 的 `source_contributions` 与必要 fold/unit metadata，只用于 exact pair mass / 匹配 source record 与 animal 诊断及来源追溯。不得拷贝、复跑或重建旧 46KB reader / 旧全部 kernel；不得从 raw feature rows 重新构造 J。独立 reviewer 将以 cached triples 和 integer LCM 独立重建 J，审计该缓存复用。忽略并不读取旧 kernel 作为新拟合输入；仅在 identical supported records/units 上，将新算出的 `P(S2|S1)` / `P(S2)` probability、record Brier 与 complete-unit loss 分别和旧 `late_direct` / `future_prior` 作 exact parity audit；旧分数只作 parity reference，不作新估计或新结果。

不读 `.npy`、movie/影像、rawY、任何新方向特征或时间窗；不新增信号/筛选，不重做旧方向估计、不更改原始支持或增加 donor exclusion。旧 triple 已暴露；本地冻结不是盲法或独立 replication。

## 固定状态、队列与 source folds

使用旧协议同一状态块、类别及对齐：`S0` 为 g=5 过去块，`S1` 为 g=1 过去块，`S2` 为两者共享未来块；三类顺序固定 `[-1,0,+1]`。只以其既有三状态与 old feature-row identity 作为目标状态。分析 8 个互不池化的 `AN × literal neuron` strata（ASEL、ASER、BAGL、BAGR）；strata 动物/记录重叠，不称独立。维持 20 条记录、17 只动物、19 个 animal×AN 来源单位，固定 AN0=11、AN1=8；输出全部 80 record×neuron 行、76 animal×AN×neuron 单位槽及 8 个 summaries。旧数据暴露下可预期 65 个 supported/15 missing triples、62 个 complete/14 unsupported units；这些只用于结果对照，不是筛选或成功门槛。

对每个 target animal×AN×neuron，直接使用已审计一致性结果中同 ID 的全动物留出 source fold；目标动物跨 AN 的所有记录已从 donor pool 排除，donors 已匹配 AN/neuron、complete repeats 且使用原来的 `1/(D*k)` 记录权重。不得重新平衡 pair 内动物，不得重选 donor。输出 source fold ID、状态、heldout/candidate/eligible/excluded donor metadata 的必要 provenance 与贡献计数；不重复输出旧 J payload。

## 预先固定的条件分布与零支持规则

对同一缓存 `J(a,b,c)`：

- history: `pH(c|a,b)=J(a,b,c)/Σc J(a,b,c)`；
- current baseline: `pC(c|b)=Σa J(a,b,c)/Σa,c J(a,b,c)`；
- future prior: `q2(c)=Σa,b J(a,b,c)`。

所有概率向量保留三类；精确 `Fraction` 字符串权威，另存有限 float cross-check。预测端在查看 target `S2` 之前，只以 target `(S0,S1)` 查询 history/current；`S2` 只用于随后评分。若 source joint 为空，prior 状态为 `undefined_source_prior` 且 fold 标记 `no_source`。若 source 非空而 `(a,b)` pair mass 精确为零，history 为 `undefined_source_pair`；不得 fallback 至 current/prior，不平滑、不补值、不合并类别。pair mass >0 必须蕴含 current row `b` 定义；否则拒绝运行。若 current S1 行也为零，current 状态为 `undefined_source_current`。prior 只在 source joint 非空时定义。

每个 computed source fold 均保存 9 个可能 S0×S1 查询 pair（包括零质量 pair）：exact pair mass、source-contribution 所支持的 matching source record/animal 数与 IDs、每条 matching source record 的原始 exact contribution mass、history/current 三类概率或 null、状态，以及仅当两向量均定义时的 pair-level `TV=1/2 Σ|pH−pC|`。这些 coverage 是诊断，不设最小 coverage gate；不因零 pair mass 改变其他预测。Pairmass 来自缓存 J，matching IDs/counts 来自缓存 contribution metadata；动物内不同 repeats 可落入不同 pair，保留其原始贡献比例。

## 目标预测、风险与配对 mask

对每个完整目标记录先分别生成 history、current、future-prior 三类 `S2` 预测；记录 Brier 为三类平方误差之和，不除以 3。只对相应预测与 target S2 均定义时打分。按每个动物×AN×neuron 的全部预期 repeats 先逐记录评分，再对 repeats 等权均值形成 unit score。绝不先平均 repeat 概率向量再评分。

整 unit history mask 要求每个预期 repeat 均有 target S0/S1/S2 且对应 pair history 定义；current mask 独立要求每 repeat S1/S2 与 current row 定义；future-prior mask 独立要求每 repeat S2 与 prior 定义。分别保存 history/current/future-prior 在各自 complete-unit mask 上的 defined n 与 score summaries；primary history-vs-current paired mask 是 history/current 两完整 mask 的交集。只在此 mask 计算逐单位 `ΔBS = history_BS − current_BS`（负值表示 history 较低）。pre-value choice 的 primary empirical-risk descriptor 是每 strata paired unit Δ 的等单位算术 mean；同时报告 median、min/max（全范围）、负/零/正 sign counts、mask unit IDs；同时报告 history/current 同一 paired mask 的 absolute scores。mean 必须直接对配对单位 delta 求平均，绝不通过相加/相减 medians 推导。另分别保存 current-only 与 future-prior-only 完整 mask summaries，禁止把它们与 paired-mask summary 混为一谈。

secondary anchors：current−prior 只在 current/prior 自身完整且可配对的 mask；history−prior 只在 history/prior 自身完整且可配对的 mask。各自记录配对 scores/mask/summary，禁止跨不同 mask 比 score。对每个 target query 的 history/current TV 先 record-level 计算，再在 primary paired unit 内对 expected repeats 平均；只在相同 primary paired mask 汇报 TV 的 mean/median/range。TV 不定义时为 null，而非 0。

完整输出固定记录与单位槽、原始 target statuses/reasons/IDs。每 strata 明示 expected 11/8、requested n、current/baseline-defined、history-defined、future-prior-defined 及 primary-paired n；缺失 expected repeat 与 source pair 未见分别计数。列出 baseline-defined 但不在 pair mask 的 unit IDs 与其 baseline loss；unknown history loss 保持 null，不插补。current-alone、history-own-complete、future-prior-alone summaries 与 primary common-paired summaries分别保存。

## 端点与支持诊断

每 strata 分别在 current/baseline complete domain 与 history-pair-complete domain 汇报 target S2 三类计数、domain unit/record IDs、requested fixed slots 中不在 domain 的 unknown/missing unit IDs、未请求的 smoke fixed-unit IDs（单独列出）、future-prior loss defined/undefined IDs，以及 exact zero-prior-loss ceiling 状态。只有对应 target domain 非空、所有 expected S2 完整可见且所有 unit future-prior losses 均已定义并精确为零时，才描述为该明确 domain 上的 `observed_zero_prior_loss_ceiling`。空域、缺失 repeats、prior undefined 均显式标 unknown；不得用 source-fold 单类别/q2 singleton 冒充 target ceiling，也不把训练折的类别构成称 target ceiling。

## 解释与禁止事项

更细条件会弱地降低 finer-partition in-sample training Brier，这是由条件细分构造保证的数学性质，不是 held-out validation 或科学证据；source partition 变细或 TV>0 本身也不构成支持某机制的证据。对真正同一 law 下的已知条件预测，期望 Brier 改善可写为 `E||pH−pC||²`；该同 law 恒等式不自动适用于有限样本 LOO pair-mask 的估计预测与 source/target transport，本实验也不识别或验证二阶齐次 Markov dynamics。`(S0,S1)` 作为输入可以携带静态动物、背景或测量 context，因此预测增益不证明 intrinsic memory；没有时间顺序的动力学或因果 `F` 推断。结果可受有限估计误差、静态动物特征/背景混合、未知输入、处理与测量差异及 target/source law 差异影响。zero-prior-loss 与常数 S2 只是在显式观测域内不具区分力；固定槽缺失仍 unknown。

不做 p 值、CI、bootstrap、permutation、新 model/feature variants、pooled 科学分数、跨 strata 合并、global winner/pass、post-hoc coverage cutoff、新 acquisition 或 external replication。不得依据方向大小自动拒绝/接受 Markov 性、断言 intrinsic memory、控制-F/因果机制、状态充分性或普适预测改进。

## 审查与运行门

阶段一仅写卡、protocol、schema、纯 helper producer 与 synthetic 边界测试；允许 focused synthetic tests 及 JSON/AST parse，不允许 real pair conditional、queried pair coverage、真实 scores 或新结果文字。完成独立审查修订并获得负责人 metadata-freeze 明确授权后，才允许生成不可覆盖的 final code-bound `input_receipt.json`。之后 smoke 仍须显式 `--phase smoke --go`，仅目标动物 1、15、17、23 的全部 AN/neuron/repeats，source pool 仍为完整冻结 pool；smoke 固定输出 80/76/8 个槽。full 是独立显式 `--phase full --go`，分析全部 76 个 target units。Receipt/result/artifacts 均 create-only，不覆盖。

执行使用仓库 `.venv/bin/python`，`PYTHONDONTWRITEBYTECODE=1`，`sys.dont_write_bytecode=True`，并将 OMP/OpenBLAS/MKL/VECLIB threads 设为 1。最终 producer 与 independently rebuilt-J audit 应报告实际 statuses、coverage、masks、hashes；独立审计不重读 rawY/movie。
