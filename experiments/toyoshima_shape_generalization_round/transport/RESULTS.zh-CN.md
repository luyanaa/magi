# H_transport：实际结果与独立 Gate3 复核

_现有已处理队列上的跨 AN 有限风险比较；运行与技术复核均已完成，未作科学 PASS 判定。_

---

## 🎯 问题与冻结设计

对每个目标单元 `(h, AN_t)`，取相反 AN 的来源域 `AN_s`，令 `S=A_s`；若目标物理动物 `h` 同时出现在来源 roster 中，则按**物理动物**从 `S` 排除。来源域独立建立完整 `Ppolicy(S)`、`G`、OOF 残差栈、scaler/RMS，并只用来源域的 X0 LOAO 选择 eta；两臂共享该来源选择的 eta。X0 的 shape 输入为 `[B, Vprefix]`，X1 为 `[B, Vprefix, d]`。目标自身已观测 prefix 可用于推断特征并重算来源政策下的 `mP_source`，但不用于拟合/选择/校准参数；`AN_t` 只选择目标记录，`AN_s` 提供来源模型。物理动物 15、17 在跨域时均按动物而非 record ID 排除。

主要对比是在完整 1,176 行固定原权重上的 `NLL2(X1) − NLL2(X0)`。它衡量这项有限、来源选择的策略中，额外 `d` 条件输入对**中心化误差 shape 头**的增量，不是 d-free 对照：两臂共享的 `mP_source` 已使用 `d`。与 Card A 不同，Card B 的均值和来源策略来自对向 AN，而非原始本地 full-P 均值；两卡的绝对 NLL 不对应同一个完整预测策略。

## 📊 实际结果

| 指标 | 结果 |
| --- | ---: |
| X0 加权 NLL2 | 0.7802995750784141 |
| X1 加权 NLL2 | 0.7792153991569205 |
| 生产结果的主要差值 `X1 − X0` | **−0.0010841759214935687** |
| `MSE2` | 0.18972755813487857（诊断项，不用于选择） |
| 目标支持 | 1,176 行、19 个 `animal|AN` 单元、17 个物理动物、6 个来源池 |
| 独立复核对主要差值的重算 | −0.0010841759214934676；与生产结果绝对差 `1.0104764247564901e−16` |
| 原始目标权重总和 | 1.0 |

| 来源 → 目标 | 行数 | 固定目标权重质量 | 方向内加权平均 `Δ NLL2` |
| --- | ---: | ---: | ---: |
| AN0 → AN1 | 456 | 7/17 | −0.00647838896275077 |
| AN1 → AN0 | 720 | 10/17 | +0.0026917732073866605 |

方向行是各方向内按原权重归一的描述，不是总体贡献；全局主要值仍使用全部 1,176 行的原始权重。方向相反不构成 AN veto，也不支持纯 covariance transport 的解释。

## 🔬 技术复核与来源范围

Main 授权的实际 B 进程于 2026-11-06 06:25:01Z–06:27:59Z 运行 177.899327 秒，exit 0、stderr 为空。Oracle 的独立 Gate3 replay 于 07:29:14Z 完成，exit 0；复核前先按冻结 source plan 对 20 个 signal 与 20 个 label 文件的完整字节作 SHA-256 校验，再加载已处理 payload。新生产者 fit/score/select 模块未被参考侧导入。

| 独立复核项 | 覆盖与最大绝对差 |
| --- | --- |
| 新 full/outer `Ppolicy` 数值选择 | 21 个政策、185 个 validation folds、4,625 个原始 NLL2 单元；与保存值最大差 `7.105427357601002e−15` |
| 旧 nested `Ppolicy` 摘要 | 200 个既有政策作 selection/lineage 与保存汇总算术核验；缺少逐折 raw score 时不声称完整数值重放 |
| 源 OOF | 53 个栈、27,468 行；X0/X1 feature 最大差 0，error 最大差 `3.33e−15`，RMS 最大差 `2.22e−16`，weight 最大差 `4.34e−19` |
| X0 eta 选择 | 6 个 source pools、265 个有向分数单元；raw NLL2 最大差 `5.00e−16`，未触达的保存 CV fit 为 0 |
| 目标重放 | 1,176 行全支持；raw NLL2 最大差 `1.599e−14`，共享 `mP` 最大差 `1.554e−15`，X0/X1 features 差 0，weight 差 0 |
| reduced shape lineage | 2 个精确 Card A 新拟合复用，2 个精确 legacy-cache identity；不是四个新拟合 |
| 实际 pure-P cache 使用 | 2,669 个唯一加载/拟合 job（458 新、2,211 既有），5,304 条访问记录、4,388 次复用；14,552 是逻辑依赖闭包计划数，不等于本次实际读取的 job 数 |

未来 suffix / missing-label smoke 通过：未来 suffix 改动不改变 feature 或 `mP`；自身 prefix 会改变 feature；prefix 扰动不要求 `mP` 改变；missing final label 不改变已登记目标权重支持，也不重归一化。

## 🧭 解释、竞争解释与边界

本结果是一个暴露过的 processed cohort 上、冻结来源政策的有限风险差异。负的全局差值说明本次 X1 策略在该固定支持上有略低的 centered-error NLL2；不证明一般化的新增信息、最优政策或因果机制。与之相容的解释包括：`d` 对特定来源政策下的误差 shape 有有限增量；对向 AN 的 P 均值/域校准差异改变了误差分布；或因 AN roster、有限样本与来源选择而出现方向异质性。

若 `b_S(I)=E[Y|I]−mP_source(I)`，则在完整信息 `I` 下 `E[eeᵀ|I]=Cov(Y|I)+b_S(I)b_S(I)ᵀ`。因此共享均值偏差可进入误差二阶矩；若 shape 条件 `x` 比 `I` 更粗，`Cov(e|x)` 也不能直接等同 `Cov(Y|I)`。Card A 的 matched-eta 差值为 −0.00037590141055685223；A 的 AN0/AN1 方向分别为 −0.0115986027 / +0.0156565290。B 改变了 P/G 来源策略，B 与 A 的差值不能当成 eta 或 shape 的唯一因果归因。B 的绝对 NLL2 高于本地 A；历史 native full-P NLL2 `0.41850060344543255` 也更低。这些均为描述性比较，不是同一来源策略的受控比较。

整个 processed cohort 已在先前工作中暴露；上游 detrend、normalization、filter/fill 的时间与域支持仍未知。结果不证明在线/因果/Markov/dynamical-law、单动物控制能力、神经噪声机制、population transport 或新鲜重复。没有 p 值、区间或 population-level inference。

## 🔒 封存决定与证据

A 的 Gate2、B 的 Gate3 技术/数值复核均已完成；**这不是统一科学 PASS**。本地残差 shape 路线现已封存：不再做 feature、lambda、模型族或阈值搜索，不启动新 fit/experiment。后续另行审查单动物延迟/名义相位增广的预测与生成闭合，侧重可验证的预测/生成而非唯一机制识别；联合状态空间是可选模型路线，不预设实测输入或大模型，未声称新实验已完成。该审查不等于获准实现或实验。

| 证据 | 路径 / SHA-256 |
| --- | --- |
| B artifact manifest | `real_run/artifact_manifest.json` · `af95f36656c4527cb610765fcb8937f352e7ac54976e87c5df15d7715197247b` |
| B results / fits / numerics | `real_run/results.json` · `edce76c173f157e8870495d45ac0d02500c74b8f3a1ccc35b1f6e24347e33293`; `real_run/fits.json` · `6687f0a8382d4833048529009cae674863ac4cd24abcb11bc9af3113f729c0d1`; `real_run/numerics.npz` · `f1e71837483c3af84ea0e4fd9376cf890e8fd374bcc60c49bf3e075146663ab6` |
| Producer release / process receipt | [`real_release_receipt_after_policy_memo_fix.json`](real_release_receipt_after_policy_memo_fix.json) · `dc97ae30f55686e80914858a5e39378a10d84b8690760aeec28b8dad10d6018e`; [`../receipts/transport_real_after_policy_memo_fix_20261106T062501Z_process_receipt.json`](../receipts/transport_real_after_policy_memo_fix_20261106T062501Z_process_receipt.json) · `108203a2863f0956e40846266edcbb31395b3b84cc30e02356492c17811fc89e` |
| Independent Gate3 report / execution receipt | [`../review/gate3_real_audit_attempt8.json`](../review/gate3_real_audit_attempt8.json) · `16d0d3eb30208217da6e9d37cfeaed82df448c534dd919b40dfaea5a8647708c`; [`../review/gate3_real_execution_receipt_attempt8.json`](../review/gate3_real_execution_receipt_attempt8.json) · `a5803f0d0c84928a29976e48da4cbfdeb03a5ff15413264328ce1dcd38b4e66f` |
| Main technical disposition | [`../review/gate3_main_disposition.json`](../review/gate3_main_disposition.json) · `19a305420e175f824919e99bdcd85013c736d17a5ba370480f35004b0b976647` |
