# 现有 processed neuronal signals：full20 结果

## 最小结论与假设修订

`affine_window_mean` 在这个已暴露同队列中有**异质、依 AN/lag 而变**的 past-window→late-window-mean 预测表现，不支持单一总体胜者。它相对 persistence 的正差异在 AN0、ell5 较常见（9/11），但相对 donor-weighted mean 的正差异较少（6/11）；AN1 中两项比较多数或一半不利于该 affine predictor。修订后的解释是：某些 animal×AN 条件下，目标校准值与 donor 学得的映射有预测用途，但这不是已识别的 state-transition dynamics、内在 F、neural gain 或因果时序效应。已知 whole-series detrend 与 per-trace full-series mean/std normalization 使用完整 trace，因此对较早校准块有确定的 future-sample dependence；filter/median/fill 的 temporal support 与 edge handling 仍需另行辨明。stable traits、colored residuals 与这些 preprocessing effects 均可解释表观迁移。两项 baseline 比较分开报告，没有 combined acceptance/winner。

## 执行与支持

- Parent 授权 full20；实际命令退出码 0，输出 `results.json`，状态 `FULL_COMPLETED`。
- Primary20 的 20 个 current records 均逐条读取；17 animals、19 个 animal×AN units（固定分母 AN0=11、AN1=8）。目标记录：`1,2,4,5,6,7,9,10,11,12,13,14,15,17,18,19,20,22,23,24`。
- 输出：152 个 source-fit rows（152/152 `fitted`、rank 2），160 个 channel rows（130 `scored`、30 `missing_channel_label`），40/40 record×lag rows scored，38/38 固定分母 animal×AN×lag rows scored，4 个 AN×lag summaries。无 target support、finite-window threshold、rank 或 incomplete-repeat outcome failures；30 个 channel 缺失均为 literal label 缺失。
- 每个 source-fit 的完整合格 donor 数：AN0 5–10，AN1 5–7。每条 donor record 的原始拟合权重为 `1/k_h`；未归一化时每个 donor animal 合计为1，按 D 个 retained animals 归一化后的有效总贡献为 `1/D`。JSON 的 `weight`/`total_fit_weight` 展示原始分摊，不应解释成最终归一化比例。strict-support 排除原因均为 literal channel label 缺失（AN0 180、AN1 70 个 animal-fit 排除项；这是跨拟合的重复计数，不是独立动物数）。held-out target 的所有记录跨 AN 排除于 donor pairs，并单独列在 `heldout_record_ids_across_AN`。
- 目标 channel label 支持：ASEL 26 scored/14 missing，ASER 28/12，BAGL 38/2，BAGR 38/2。40 个 record×lag 的共同支持通道数分布：1个通道 2行、2个 4行、3个 16行、4个 18行。每个 channel loss 是 late-window mean 预测误差的平方；先对该 record×lag 的共同支持 channels 求平均，再对 animal×AN 中所有预期重复 records 的 record losses 等权平均。缺失标签没有被补值或静默删行。

## 两个独立 paired contrasts

正值含义：`D_persistence = L_persistence − L_affine_window_mean > 0` 表示 affine mapping 优于 persistence；`D_donor_mean = L_donor_weighted_mean − L_affine_window_mean > 0` 表示校准条件 predictor 优于忽略目标校准的 donor-mean baseline。下表为 animal×AN 层级的中位数、范围和正/负/零计数；完整逐动物值与 model losses 在 `results.json`。

| AN | lag | n | `D_persistence`: median [range], +/−/0 | `D_donor_mean`: median [range], +/−/0 |
|---|---:|---:|---|---|
| AN0 | 1 | 11 | −0.00892603880241849 [−0.7033733242588556, 0.3300939156624768], 5/6/0 | −0.002320522803722802 [−0.5932779467591367, 0.023370225845723066], 5/6/0 |
| AN0 | 5 | 11 | 0.12653880259066838 [−0.04661312237108556, 0.3192635417287659], 9/2/0 | 0.004099885180765726 [−0.10338992795644902, 0.1150271000941458], 6/5/0 |
| AN1 | 1 | 8 | −0.10439999479740503 [−0.4374604265055766, 0.21633326336146888], 1/7/0 | −0.06329566842325497 [−1.5248747619018173, 0.1338293921215717], 2/6/0 |
| AN1 | 5 | 8 | 0.00853477464163203 [−0.6272512145048178, 1.0759918983616068], 4/4/0 | −0.04916920692359151 [−0.513030710142973, 0.17264873569497002], 2/6/0 |

- 已知 prior E5 是同 cohort 的用户报告结果，本轮未重算：recent-calibration gain 改善 AN0 9/11、AN1 7/8；positive-Δ mean-dominant AN0 6/11、AN1 7/8；AN0 有3/11 center-dominant 且异质性大；centered gain-vs-phase recency mixed。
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
- 已知 prior E5 同队列结果令本次为 exploratory follow-up，不是 blind/preregistered replication。Independent checker 对 float 用 abs/rel tolerance `1e-10`，语义 membership/count/status/frame bounds exact；本文件不宣称 checker 已通过。失败和修订历史见 `RUN_NOTES.zh-CN.md`。

## 工件身份

- Full result SHA-256：`c4fcae6149f4b77cba0fcd163e923c2898b4579d1eb2b5e1a9c90d60e2a180c6`
- Smoke result SHA-256：`8d79db731e6a3e4490fbf4514bff6266aff4b82505952938478745bceac98d4e`
- Full result provenance 中绑定的 protocol `80d4104fa3984c2899d31ae34035154f4cbf6796a24260b9df97db6d1e06447b`、source manifest `14bfe6f349371bb053ccdba08b4e44f6d81854b8263ad4f52383ac5c24c25ff3`、data contract `c84315955a73fd9d38e5034e203429a69d22c16b1a3f01d902b019d19cefa82e` 与 window plan `2232e8e800e803ef85acc36a7cba4d0720ec785320922af5664f1018a2cfb0a7`。
