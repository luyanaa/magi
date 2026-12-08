# MAGI-HG M1｜因果均值校准对照

[预锁协议](../results/magi_hg/m1_ibl_mean_calibration_v1_protocol.json)继承 `CSH_ZAD_019` 同探针两区各 20 个单元和 [M1 基线](MAGI_HG_M1_IBL_EXECUTION_ACCEPTANCE.zh-CN.md)的对角 $A$、全 $Q$、训练均值及尺度。与[长窗复核](MAGI_HG_M1_IBL_TEMPORAL_REPLICATION.zh-CN.md)完全不重叠，沿用原版 AP、Bpod／轮／试次门；M0、M1 原版和 Blind-6 不动。

| 窗对 | 校准（会话秒） | 评价（会话秒） |
|---|---|---|
| 1 | [1123,1303) | [1303,1483) |
| 2 | [1543,1723) | [1723,1903) |
| 3 | [1963,2143) | [2143,2323) |

锁定前只查 [IBL 公共排序对象](https://registry.opendata.aws/ibl-brain-wide-map/)的元数据；六窗合计只需 row group 1–3 的 `times/samples/clusters` 三列，预计 41,459,423 B。已知分段哈希沿用 M0 和 M1，窗外行不分箱。每窗 AP 校验 2,048 点；行为仅作覆盖核验。

## 信息集与对照

- **前推：** 对照均值冻结；校准臂在每段校准开头重置为训练均值，按 60 秒半衰期逐箱更新。每个预测起点只消费已结束的箱，未来步长内固定该均值。两臂的 $A$、全 $Q$ 与预测协方差完全相同。沿用 1/5 秒与 15/30 秒两组匹配起点。
- **开环：** 512 条相同的稳态残差路径，分别加训练均值或校准段末均值。评分期观测不进入开环；平移可改善均值或路径能量，但不会改变窗内协方差、ACF、PSD。这是前缀校准后的生成对照，不是自主生成晋升。
- **预锁裁决：** 三个新窗对中至少两对的 30 秒 NLL 改善 ≥0.05 nats／目标箱，且所有窗对的 1 秒 NLL 恶化 ≤0.02，才建议进入独立动物复核。三个窗对同属一鼠，不作独立动物统计。其他指标不替换主判据。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
uv run --offline --no-project --python 3.12.16 --with numpy==2.4.6 --with pyarrow==26.0.1 \
  python -m experiments.magi_hg_round.m1_ibl_mean_calibration --cache "$HOME/Library/Caches/magi-hg/ibl-m0-v1"
```

## 验收记录

待按预锁协议执行。
