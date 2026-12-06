# 现有 processed neuronal signals：full20 结果

## 最小结论与假设修订

`affine_window_mean` 在这个已暴露同队列中有**异质、依 AN/lag 而变**的 past-window→late-window-mean 预测表现，不支持单一总体胜者。它相对 persistence 的正差异在 AN0、ell5 较常见（9/11），但相对 donor-weighted mean 的正差异较少（6/11）；AN1 中两项比较多数或一半不利于该 affine predictor。修订后的解释是：某些 animal×AN 条件下，目标校准值与 donor 学得的映射有预测用途，但这不是已识别的 state-transition dynamics、内在 F、neural gain 或因果时序效应。已知 whole-series detrend 与 per-trace full-series mean/std normalization 使用完整 trace，因此对较早校准块有确定的 future-sample dependence；filter/median/fill 的 temporal support 与 edge handling 仍需另行辨明。stable traits、colored residuals 与这些 preprocessing effects 均可解释表观迁移。两项 baseline 比较分开报告，没有 combined acceptance/winner。

## 执行与支持

- Parent 授权 full20；实际命令退出码 0，输出 `results.json`，状态 `FULL_COMPLETED`。
- Primary20 的 20 个 current records 均逐条读取；17 animals、19 个 animal×AN units（固定分母 AN0=11、AN1=8）。目标记录：`1,2,4,5,6,7,9,10,11,12,13,14,15,17,18,19,20,22,23,24`。
- 输出：152 个 source-fit rows（152/152 `fitted`、rank 2），160 个 channel rows（130 `scored`、30 `missing_channel_label`），40/40 record×lag rows scored，38/38 固定分母 animal×AN×lag rows scored，4 个 AN×lag summaries。无 target support、finite-window threshold、rank 或 incomplete-repeat outcome failures；30 个 channel 缺失均为 literal label 缺失。
- 每个 source-fit 对 D 个 retained donor animals 使用规范化记录权重 `1/(D*k_h)`，因此每个动物总贡献 `1/D`，全 fit 权重和为1。JSON 的 `source_records.weight` 与 `source_animals.total_fit_weight` 都报告此规范化权重。strict-support 排除原因均为 literal channel label 缺失（AN0 180、AN1 70 个 animal-fit 排除项；这是跨拟合的重复计数，不是独立动物数）。held-out target 的所有记录跨 AN 排除于 donor pairs，并单独列在 `heldout_record_ids_across_AN`。
- 目标 channel label 支持：ASEL 26 scored/14 missing，ASER 28/12，BAGL 38/2，BAGR 38/2。40 个 record×lag 的共同支持通道数分布：1个通道 2行、2个 4行、3个 16行、4个 18行。每个 channel loss 是 late-window mean 预测误差的平方；先对该 record×lag 的共同支持 channels 求平均，再对 animal×AN 中所有预期重复 records 的 record losses 等权平均。缺失标签没有被补值或静默删行。

## 两个独立 paired contrasts

正值含义：`D_persistence = L_persistence − L_affine_window_mean > 0` 表示 affine mapping 优于 persistence；`D_donor_mean = L_donor_weighted_mean − L_affine_window_mean > 0` 表示校准条件 predictor 优于忽略目标校准的 donor-mean baseline。下表为 animal×AN 层级的中位数、范围和正/负/零计数；完整逐动物值与 model losses 在 `results.json`。

| AN | lag | n | `D_persistence`: median [range], +/−/0 | `D_donor_mean`: median [range], +/−/0 |
|---|---:|---:|---|---|
| AN0 | 1 | 11 | −0.00892604 [−0.703373, 0.330094], 5/6/0 | −0.00232052 [−0.593278, 0.0233702], 5/6/0 |
| AN0 | 5 | 11 | 0.126539 [−0.0466131, 0.319264], 9/2/0 | 0.00409989 [−0.103390, 0.115027], 6/5/0 |
| AN1 | 1 | 8 | −0.104400 [−0.437460, 0.216333], 1/7/0 | −0.0632957 [−1.52487, 0.133829], 2/6/0 |
| AN1 | 5 | 8 | 0.00853477 [−0.627251, 1.07599], 4/4/0 | −0.0491692 [−0.513031, 0.172649], 2/6/0 |

- Prior E5 是此前项目存档的同 cohort 结果，且在本轮分析前已暴露；本轮未重算：recent-calibration gain 改善 AN0 9/11、AN1 7/8；positive-Δ mean-dominant AN0 6/11、AN1 7/8；AN0 有3/11 center-dominant 且异质性大；centered gain-vs-phase recency mixed。
- Full 结果仍只是已暴露同队列的描述性比较，不是 p-values、population CIs、模型总排名或 scientific acceptance。负比较仅削弱这一个声明的 `affine_window_mean` predictor 对相应 baseline 的表现。

## 输出契约示例

以下为实际 `results.json` 中的 `record_rows[0]`；完整结构和字段定义见 `result_schema.json`，完整逐 channel/source/animal 数据见 JSON 输出。

```json
{
  "record_id": "1",
  "animal": "1",
  "anesthesia": 0,
  "lag_cycles": 1,
  "calibration_frames": [4574, 5069],
  "late_frames": [5316, 5811],
  "common_channels": ["ASER", "BAGL", "BAGR"],
  "n_common_channels": 3,
  "status": "scored",
  "losses": {
    "affine_window_mean": 0.06724240347460446,
    "persistence": 0.0389574044087838,
    "donor_weighted_mean": 0.057246629494899746
  },
  "contrasts": {
    "D_persistence": -0.02828499906582066,
    "D_donor_mean": -0.009995773979704713
  }
}
```

## 数据边界、审计与限制

- 只使用当前 configured `calcium/{id}.npy` 的 stored `float32 Y[channel,frame]` 与同 ID 的 literal `calcium_ids`；不做新归一化。窗口均值、预测和损失直接使用现有 stored Y。样本1当前材料化为50个 literal rows，旧 E5 为78个 canonical rows；旧数据只提供队列与 frozen frame geometry，不复用其 Y、覆盖率、拟合或 loss。新结果是 stored-Y² 的 late-window-mean loss，不与旧 prefix-normalized full-trace MSE 数值比较。
- 使用冻结 `window_plan.json` 的 ell1/ell5 exact half-open frame intervals；cycles/fps nominal row clock 已足够。legacy pre-stimulus prefix normalizer 与四周期 operational warm-up 均未用于本分析。
- 已知：现有 stored Y 已经过 whole-series detrend 和 per-trace full-series mean/std normalization；这些操作使用整个 trace，必然引入相对较早 cal/late 块的 future-sample dependence。本实验只作 retrospective processed-signal prediction，不试图撤销这些变换。未知：median/fill/filter 的精确 temporal support 与 edge handling。跨动物 source holdout 不证明因果或 online forecast；斜率不是 neural gain/F，也不识别唯一机制。
- 不读取、请求或重建 raw YFP/CFP movies；不需要新 acquisition、physical clock 或 E6。E6 仅为未来可选方案。
- Prior E5 是此前项目存档且本轮分析前已暴露的同 cohort 结果，本轮未重算；因此这是 exploratory follow-up，不是 blind/preregistered replication。Independent numerical audit 使用 abs/rel `1e-10`、语义 membership/count/status/frame bounds exact，并已在 revision 2 通过。此复核只说明数值复现，不是科学验收。失败与修订历史见 `RUN_NOTES.zh-CN.md`。

## 工件身份

- Corrected full result SHA-256：`b0f425038bbceaf98089fe40176bf7c231982b8724dc174a73fca6de3085d369`
- Corrected smoke result SHA-256：`d3f9844179ea79692143229f19ba05a314c7dbfe61b2e07117fa67dd0e2266fc`
- Full result provenance 绑定 protocol `99d315e038a03c6c3bf4f87ce0ce3bc8f17140c1083eefb249047183397d1b6c`、result schema `ed257d03b3b9e7b46dcf1b59cd02cbba2a3125f85883f06d04e393773d7cb3aa`、source manifest `14bfe6f349371bb053ccdba08b4e44f6d81854b8263ad4f52383ac5c24c25ff3`、data contract `c84315955a73fd9d38e5034e203429a69d22c16b1a3f01d902b019d19cefa82e` 与 window plan `2232e8e800e803ef85acc36a7cba4d0720ec785320922af5664f1018a2cfb0a7`。
- Post-audit technical-correction receipt：`post_audit_bugfix_receipt.json`，SHA-256 `94717e19163300ea4be0209fe21e2ee0cd7525781fb7e3ace6024ad4e57fe2e7`。此前失败的 independent audit 与完整 pre-fix 快照保存在 `audit_archive/pre_weight_schema_fix/`；初始 audit receipt SHA-256 `976f27d4368fead3c718a072ad60f7708536c9240175b3ec7493188ab5bbb012`。
- Final independent numerical audit：`independent/AUDIT_RECEIPT_REVISION2.json`（SHA-256 `8609abab97db5e2b41d5f5248ed9a8212b85f059c7b0f647c0e9b8ab8c6a18a0`）。Smoke 7,519 checks、full 39,579 checks，零 errors；独立重提取20条 Y 并验证20条 source-hash records。初始失败 receipt 与 pre-fix 快照仍保存在 `audit_archive/pre_weight_schema_fix/`（initial receipt SHA-256 `976f27d4368fead3c718a072ad60f7708536c9240175b3ec7493188ab5bbb012`）。
- Schema-only validation 对 hash-bound schema `ed257d03b3b9e7b46dcf1b59cd02cbba2a3125f85883f06d04e393773d7cb3aa` 做直接声明比对：smoke 817 objects、full 4,926 objects，零 errors。由于 `jsonschema` 和 `fastjsonschema` 均不可用，这是 targeted required-key/additionalProperties/type/item/enum/const/range-oneOf 验证；不声称通用 Draft 2020-12 validator 已运行。
- 下列独立审计命令只读现有输出；producer 对已存在的生成结果拒绝覆盖。

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_observable_state/independent/verify_output.py experiments/toyoshima_observable_state/smoke_results.json
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_observable_state/independent/verify_output.py experiments/toyoshima_observable_state/results.json
```
