# Past-trajectory：existing-signal full20 结果

## 最小结论与有界假设修订

本轮把两周期校准的最近周期偏离 `z = r - m` 加入当前 stored-Y 的 retrospective window-mean prediction。`recent_only_minus_history = L_recent_only - L_history` 是区分“历史信息”与“只是使用更近水平”的主要对照：正值表示 history loss 较低。其 animal×AN 中位数在 AN0 lag1 为 −0.014094（8/11 为负）、AN0 lag5 为 +0.003356（6/11 为正）、AN1 lag1 为 +0.129749（5/8 为正）、AN1 lag5 为 +0.078534（5/8 为正）。这是依 AN/lag 而变的方向，且每组范围很宽；不支持跨组稳定的额外历史收益结论。

有界修订：本批已暴露队列里，`z` 相对 recent-only 水平的预测差异依 AN 与 lag 而异；`history_affine` 没有显示一致的跨组优势。AN1 的 level/recent-only 对照中位数偏向 history，而 AN0 lag1 偏向较简单模型；AN0 lag5 接近零。`donor_target_mean_minus_history` 四层混杂或接近零，并非一致为正；混合或接近零也不代表零效应/等效。该比较是 animal×AN 损失的汇总，不支持把相对预测差异升级为个体历史信息或“neural memory identified”，也不合并 AN/lag 估计总体胜者或解释 AN 因果效应。`history_affine` 估计 3 个参数（a,c,b），level/recent-only 各 2 个；在小样本与有限 donor 数下，多一个参数可能带来估计方差与预测稳定性代价，属于模型复杂度风险而非机制证据。同一队列此前已暴露，不能称为盲法或独立复现。

## 执行与支持

- Full CLI 实际退出码 0，输出 `results.json`，状态 `FULL_COMPLETED`。20/20 primary records 均逐条流式读取；20 条也全部为 requested targets，覆盖 17 animals、19 个 animal×AN 单位。固定 AN 分母分别为 11 与 8。
- 完整输出：160 `feature_rows`（130 `ok`、30 `missing_channel_label`）；152 source-fit rows，包含 608 个 `fitted` 模型项及 152 个 `fixed_rule` persistence 项；160 channel-score rows（130 `scored`、30 `no_feature_support`）；40/40 record×lag rows 与 38/38 animal×AN×lag rows 均 scored；4 个 AN×lag summaries。没有 rank/finite/model-fit failure，也没有未定义的 animal×AN×lag 汇总；30 个缺失 channel 特征由 literal label 缺失造成。
- Smoke CLI 在 parent 条件 GO 后实际退出码 0；`smoke_results.json` 使用全部 20 records 作 source pool，目标为 9、1、23、24。生成 160 features、24 个 source-fit rows（96 个 fitted 与 24 个 fixed-rule 项）、32 channel-score rows（24 scored、8 no feature support）、8 个目标 record rows、38 个固定分母 animal rows（6 scored、32 `not_requested_smoke`）及 4 个 summaries。
- 每个组内严格匹配 AN/channel/lag；target animal 的所有跨 AN records 都从 donor pool 排除。source animal 的预期 repeats 必须全部通过 literal label 与两个 calibration 子周期、T 各至少 100 finite frames 的支持条件。每个 donor animal 的总权重为 `1/D`；record 权重为 `1/(D*k_h)`。五模型使用相同 eligible donor pool 和归一化权重；加截距 weighted OLS 用 SVD。record loss 先在共同通道内平均，再对预期 repeats 等权平均；结果保留固定分母。

## 四个独立 signed contrasts

下表的值是 animal×AN loss 差的中位数与范围，括号为正/负/零动物数；正值代表对照模型 loss 高于 `history_affine`，负值代表对照模型 loss 低于 `history_affine`。最后一项 persistence 为次要描述性锚。每个 AN×lag 的完整逐动物 signed 值（含 animal ID）、loss、支持状态与模型诊断均保存在 `results.json` 的 `stratum_summaries[].contrast_summaries.*.animal_values` 与相应 rows 中；分母均固定且全部定义。

| AN | lag_cycles | 固定 n | Contrast | median [range] | + / − / 0 |
|---|---:|---:|---|---|---:|
| AN0 | 1 | 11 | `level_minus_history` | −0.023967 [−0.445973, 0.080079] | 3 / 8 / 0 |
| AN0 | 1 | 11 | `recent_only_minus_history` | −0.014094 [−0.274705, 0.021771] | 3 / 8 / 0 |
| AN0 | 1 | 11 | `donor_target_mean_minus_history` | −0.036647 [−0.613398, 0.017716] | 2 / 9 / 0 |
| AN0 | 1 | 11 | `persistence_minus_history`（次要） | −0.045462 [−0.623294, 0.306127] | 3 / 8 / 0 |
| AN0 | 5 | 11 | `level_minus_history` | −0.003140 [−0.095856, 0.021239] | 5 / 6 / 0 |
| AN0 | 5 | 11 | `recent_only_minus_history` | 0.003356 [−0.065454, 0.049385] | 6 / 5 / 0 |
| AN0 | 5 | 11 | `donor_target_mean_minus_history` | 0.006408 [−0.199246, 0.116833] | 6 / 5 / 0 |
| AN0 | 5 | 11 | `persistence_minus_history`（次要） | 0.126911 [−0.142469, 0.321069] | 9 / 2 / 0 |
| AN1 | 1 | 8 | `level_minus_history` | 0.130470 [−0.063547, 1.494074] | 5 / 3 / 0 |
| AN1 | 1 | 8 | `recent_only_minus_history` | 0.129749 [−0.121288, 0.749613] | 5 / 3 / 0 |
| AN1 | 1 | 8 | `donor_target_mean_minus_history` | 0.016038 [−0.181543, 0.485865] | 4 / 4 / 0 |
| AN1 | 1 | 8 | `persistence_minus_history`（次要） | 0.145610 [−0.326730, 1.056614] | 5 / 3 / 0 |
| AN1 | 5 | 8 | `level_minus_history` | 0.092285 [−0.313057, 0.256732] | 6 / 2 / 0 |
| AN1 | 5 | 8 | `recent_only_minus_history` | 0.078534 [−0.299420, 0.409667] | 5 / 3 / 0 |
| AN1 | 5 | 8 | `donor_target_mean_minus_history` | −0.025380 [−0.424067, 0.429381] | 3 / 5 / 0 |
| AN1 | 5 | 8 | `persistence_minus_history`（次要） | −0.039091 [−0.538288, 1.171598] | 3 / 5 / 0 |

## 与 corrected prior experiment 的 baseline 核对

仅在 source pool 与 target support/features 可比的窗口均值层级核对既有 baseline，不与旧 full-trace MSE 或单位比较。Full 的 480 个候选比较中，390 个可比且全部在 abs/rel `1e-10` 容差内匹配，0 mismatch；其余 90 项均为 `target_support_or_mean_differs`，不可比项没有硬算误差。可比项的最大绝对误差为 `1.6653345369377348e-16`，最大相对误差为 `3.485232904604427e-15`。Smoke 中 96 个候选项有 72 个可比且全部匹配，24 个因 support 不同不可比，0 mismatch；最大绝对误差 `4.163336342344337e-17`，最大相对误差 `5.71733896005674e-16`。这验证同 support 下 `level_affine`、`donor_target_mean`、`persistence` baseline 预测复现；不改变或选择新模型。


## Independent numerical audit status

Independent smoke/full numerical audits **passed**: receipt [`independent/audit_receipt.json`](independent/audit_receipt.json), status `SMOKE_AND_FULL_INDEPENDENT_AUDITS_PASSED`, `errors: []`. The authorized audit commands in `README.md` were exercised on both existing outputs with `--go`. It independently re-extracted all 20 current Y records using `fsum` arithmetic for features and weighted QR/covariance fits against producer SVD, and checked normalized weights, traces, ranks, support, holdouts and aggregates. The audit consumed the published `result_schema.json` using narrow direct declaration checks; this is **not** a claim that a general Draft 2020-12 JSON Schema library was used. Independent baseline checks matched 72/72 comparable smoke and 390/390 comparable full predictions within unchanged abs/rel `1e-10`. The receipt preserves two initial checker-only execution failures; final audit outputs report no errors. The existing smoke/full result JSON files were unchanged by audit.

## 设计与推断边界

只用了当前 configured `calcium/{record_id}.npy` 的 stored float32 Y 与同 ID literal `calcium_ids/{record_id}.txt`。C/T 使用冻结的 late-window half-open frame bounds；C 在 `floor(first_frame + (calibration_cycles[0]+1)*2*half_period_frames)` 处分成两个完整周期，`m=finite_mean(C)`、`r=finite_mean(C_last)`、`z=r-m`、`y=finite_mean(T)`。`z` 是最近周期相对两周期均值的偏离，不是速度、状态导数或物理量。旧实验仅提供 cohort/geometry/prior baseline 参照；旧 E5 信号、覆盖、拟合与 loss 未复用。

Past-only 的新窗口均值提取并不使 stored Y 成为 causal/online：现有 Y 已经过 whole-series detrending 与 per-trace full-series mean/std normalization，故早期窗口有确定的 future-sample dependence；median/fill/filter 的 temporal support 与 edge handling 仍未知。本结果不识别 intrinsic F、physical gain、noise mechanism、新刺激 transfer 或因果效应；AN strata 不作因果解释，AN 与 lag 分开报告、不合并。未读取/请求 raw YFP/CFP/movies，未下载或新采集，也未做 simulation、shuffle、bootstrap、p-value、population CI 或全局赢家判定。

`CARD.md`、`protocol.json`、`result_schema.json`、`produce.py`、`pure_core.py` 与 `pre_score_source_hash_receipt.json` 固定本轮设计与输入身份；source identities/hash 由 receipt producer 按 manifest 程序化绑定，receipt 在任何新 feature statistic 前生成。完整逐行、support failures 与 baseline 核对记录见 `smoke_results.json` 和 `results.json`。