# Toyoshima 来源动物敏感性实验卡

## 问题与范围

本实验只评估既有有限 cohort 的来源动物敏感性：对每个冻结的留一目标动物 source fold，分别从原始 cached joint `J_i=P(S0,S1,S2)` 中独立移除一个原本 eligible 的来源动物，观察原 primary 配对域 `M0` 的支持覆盖是否保留，以及固定共同支持域 `M*` 上 history/current/prior 风险描述是否依赖某一个来源动物。它不是新模型、统计检验、外部复制或因果分析，也不自动接受/拒绝任何机制假说。

三类 `[-1,0,+1]` 表示已有局部方向斜率变化符号，不是直接活动升降、神经元控制输入或完整状态。沿用冻结窗口：`S0=[N-11,N-8)`、`S1=[N-7,N-4)`、`S2=[N-3,N)`；预测目标仅为 `S2`，对比 `P(S2|S0,S1)`（H）与 `P(S2|S1)`（C），同时计算同一删源 `J` 的 `P(S2)` prior。

## 已知观察与假说边界

冻结 baseline 覆盖 20 条记录、17 个动物、19 个动物×AN source units；固定 80 条 record-neuron、76 个 animal×AN×neuron unit、8 个 AN×literal-neuron strata。八层彼此重叠，不独立、不合并。baseline 的 H/C primary mask `M0` 共 51 个单位；完整 target 数据、未见 H pair 与不完整重复均按原状态保留，不能由新情景替换 mask。AN0-BAGR 的原 `M0=11`、`mean(Δ=H−C)≈−0.0366`、`6/1/4` 负/零/正以及 H-prior 约 `−0.0107` 是来源敏感性焦点，不是 winner。AN0-ASEL 的原 M0 仅含 S2 正类，唯一负类目标动物20因未见 pair 不在 M0；AN1-ASEL 的 prior 0 不区分机制。这些均是已暴露的 cohort 描述，不是本轮预注册预测。

候选问题限于：原 M0 覆盖是否被单一来源移除破坏；在仅由 target 完整性与 source support 决定的共同域 M* 上，原负平均 Δ 是否依赖单一来源。稳定或敏感均只更新“本 cohort 的有限来源稳健性”判断。静态动物/背景 context、未知输入、处理/测量差异、source/target law 差异及有限估计仍是竞争解释；结果不能证明 S0 无信息，也不能证明 intrinsic memory、二阶齐次 Markov、因果 control 或 causal effect。

## 数据边界、授权与证据路径

只使用冻结 cached consistency `results.json` 中 76 个 source folds 的 27 个 `source_joint_cells`、`source_contributions`/donor metadata，以及该文件的 `triple_rows`（本轮 target triples 与实际 S0/S1/S2 states）；冻结 revision_2 的 `record_rows.states` 是 target-state baseline/parity reference，`unit_rows` 的 expected repeats 和相关 metadata 固定 target slots，revision_2 原始 full results 的 stratum `primary_paired.unit_ids` 固定 M0。共享数学函数从 revision_2 producer 通过文件 SHA 固定后导入：仅复用 `joint_from_cached_fold`、`derive_conditionals`、`pair_coverage_rows`、`make_record_row`、`summarize_unit`、`metric_summary`、`sign_counts`、`verify_cached_metadata` 等纯函数；不调用其 `main` 或 `build_result`，不复制整份 producer。所有本轮新分析只负责动物贡献移除、行动状态应用、固定 mask/M* 与报告。独立审核须从 pinned cached triples 独立重建/核对 J 与删源，不能将 producer 输出当审核。

禁止读取/导出 `.npy`、rawY、YFP/CFP 电影、图像、行为文件或重建新方向特征/窗口；不联网、不安装依赖、不产生新 acquisition，不训练收缩/其他模型，不做 p/CI/bootstrap/permutation/显著性检验，不给总体分数、跨层合并或全局胜者，不设全局统计阈值。所有概率、质量、Brier、差值和 summary 均保留精确分数；浮点数只是可核对显示。

执行由本地可重复证据建立：纯语义 toy tests 检验贡献按整只动物删去、repeat 内原权重、情景独立、同源 H/C/prior、未定义不回退、完整 repeats、M0/M* 域规则及空/常数 endpoint；JSON schema 只检查声明结构和所有本地 JSON Pointer 可解析，不宣称标准 JSON Schema 验证。metadata freeze、smoke GO、full GO 分别需 Main 明确授权；input receipt/results create-only。

## 来源动物情景与目标规则

Scenario list 在冻结前仅由全部 76 个原 source folds 的 `eligible_source_animals` 并集确定，共 17 个动物，按数值升序，和预测、loss 或 TV 无关。每个全局来源动物 `j` 都是完整情景；每个情景从各 fold 自己的原 `J_i` 起步，不累计其他删除。目标动物 `i` 仍按旧 whole-animal leave-out 跨 AN 留出。

只有 `j` 在该 fold 原本 eligible 且本次确实移除了 `j` 的正贡献质量时，行动才是 `deleted`/`applicable`/`affected`。eligible deletion 即使 J 的边际、预测、TV 或 loss 恰好不变，也仍是有效删源情景。若 `j=i`，标 `already_target_held_out`；若原 fold 不 eligible，标 `not_eligible`；仅这两者是 no-op，必须保留原非零预测和 H−C 差，不填 0，也不当独立扰动。Smoke 未请求目标显式 `not_requested_smoke`，不能计为有效 no-op 或 affected。

每个原 eligible animal 等权：`D_i` 个来源动物中，动物 `j` 对联合质量的贡献 `C_ij` 是该动物全部 matching-AN source records 的加和；其重复在动物内等权，不能按单条电影/记录把整只动物删除。合法删除后：

`J_i,-j = (J_i − C_ij) / (1 − 1/D_i)`。

移除后每个剩余来源动物的新总质量为 `1/(D_i−1)`，其内部 repeat 相对权重保持原样；不在 query pair 内重平衡。核对原始 `J` 总质量为 1、所有 cell/mass 非负、`C_ij` 质量为 `1/D_i`、删除后质量为 1。若 `D_i=1`，删除结果必须是空 J / `no_source`，H/C/prior 均 undefined；不得跳过、伪造概率或平滑。实际冻结 folds 的 D 为 5–10；singleton 是 toy 边界。

## 固定域、风险与依赖诊断

所有 17 个情景每个都保留 80 record、76 unit、8 stratum slots。Smoke 只请求动物 1、15、17、23 的全部 AN/neuron/repeats，删源仍使用完整 frozen source pool；其他 target 槽明确 `not_requested_smoke`。记录、单位、层结构可复用 baseline 布局，但不复制每个原始 J 大 payload。

每层 `M0` 固定为 baseline 原 paired unit IDs；smoke 只取其 requested 交集。所有情景在该 mask 上仅报告 H/C/prior coverage、undefined 与缺失类别，不另算变 mask 的风险均值来冒充比较。`M*` 是 M0 中在 full-source 及全部预声明适用删源情景下，H/C/prior 对每个 expected repeat 均有定义、target 数据完整的单位交集。M* 只由 source support 与 target completeness 决定，不依赖任何 score。先报支持，再报风险。

每层 M* 上同域重新计算 full-source baseline 和每个情景的 H/C/prior absolute risk 与 `Δ=H−C` 的等 unit mean、median、min/max、negative/zero/positive counts；均值直接对完整 unit 风险/Δ求算术平均。`M*` 空时 `n=0`、所有风险为 null，不造 0。若 M* full-source baseline mean Δ≥0，不能称为删除导致翻转；仅当 M0 baseline mean Δ<0、M* baseline mean Δ≥0 且 M* 与 M0 unit mask 确实不同，才可描述为 mask/domain composition effect。若 M0 baseline mean Δ 本就非负或 mask 未变，不暗示域变化。风险包络是预声明有限 cohort 的枚举值范围，不是 CI：每层的情景 active 仅由 `M*` 至少一个 fold 原 eligible `j` 预先判定，不看结果是否改变；所有 active 与 no-op 情景 raw risk/state 均保留，no-op 影响数另列。没有 active 情景时不称为有效扰动。

M0 与 M* 分别报告 S2 class counts、覆盖完整性、constant-target 状态及 scenario-specific zero-prior-loss guard。guard 只有非空域、target 完整、域内 prior unit loss 全定义且全为零才为 observed ceiling；空、incomplete 或 prior undefined 保持 unknown。prior ceiling 随 source scenario 变化；常数目标或 observed ceiling 都不是机制证据。

每 fold 的九个 query pairs 报原 pair mass `m_iq`、情景动物的原贡献质量 `m_ijq` 与该动物专属 `scenario_rho_ijq=m_ijq/m_iq`（mass 为 0 则 null）。另在每个 query pair 内按所有原 eligible source animal 分别报告 exact mass 与 `rho_ijq`，并计算 `rho_max_iq=max_j rho_ijq` 和真正达到该最大值的 source animal IDs；`m_iq=0` 时最大值为 null、tie IDs 为空。禁止把单个 donor 跨九个 query pairs 的最大值命名为 `rho_max`，pair 支持动物 IDs 与最大值 tie IDs 是不同诊断。repeat 对同一 pair 的贡献仍按 fractional record mass 保留。记录级 H/C/prior 预测与 Brier 均逐条留存。预测 TV 是 scenario-vs-full-source、只在双方该 model 预测定义时计算；先 record 后对全部 expected repeats 完整的 unit 等权平均，undefined/null 不能当 0。另保留 data-missing、原 H undefined、新 H undefined、新 C undefined、H/C both undefined IDs。

## 结果更新规则

对每层按预声明情景陈述 M0 覆盖变化、M* 支持、同域风险与有限来源依赖；明确 no-op、空域、未定义和常数 endpoint。假说保持 candidate；只陈述证据支持/削弱或仍无法区分有限 cohort 来源稳健性，不给自动验收。无论稳定还是变化，未知静态 context、输入与测量竞争解释仍开放；本轮不提出或实施新正则模型。