# MAGI-HG M1｜因果均值校准：独立动物复核

[预锁协议](../results/magi_hg/m1_ibl_mean_replication_v1_protocol.json)只纳入与 `CSH_ZAD_019` 独立、且已通过 M0 的 `ZFM-01936` 和 `DY_010`。各鼠独立用自己的原 180 秒训练段拟合，固定 `Isocortex`／`TH` 各 20 个原单元、对角 $A$ 与全 $Q$。不使用发现鼠模型、拟合数据或校准状态；本轮不是参数迁移。

| 小鼠 | 本地拟合窗（会话秒） | 三个评价窗（左闭右开） |
|---|---|---|
| `ZFM-01936` | [40,220) | [580,760)、[1000,1180)、[1420,1600) |
| `DY_010` | [10,190) | [550,730)、[970,1150)、[1390,1570) |

每个评价窗之前的 180 秒只用于该窗的校准；新窗与原 M0 全窗至少隔 60 秒，窗对之间也保留 60 秒间隔。预锁前只读 M0 审计和两份已缓存排序文件的页脚，未解码新窗事件。复用 M0 哈希锁定的七份文件／鼠，只在本地解码必要行组和 `times`、`samples`、`clusters`，不发网络请求。每个校准和评价窗各做 2,048 次 AP 对齐核验；行为只核验覆盖。

## 判据

沿用[发现协议](MAGI_HG_M1_IBL_MEAN_CALIBRATION.zh-CN.md)的两臂、60 秒半衰期、共同预测协方差、前缀开环及裁决。每鼠至少两对窗的 30 秒联合 NLL 降低 ≥0.05 nats／目标箱，且三对窗的 1 秒 NLL 恶化均 ≤0.02。只有两只鼠均过门才算本次独立动物复核通过；不因缺窗换鼠，不合并窗或发现鼠来凑胜次。开环只作描述。M0、既有 M1 和 Blind-6 保持原状。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
uv run --offline --no-project --python 3.12.16 --with numpy==2.4.6 --with pyarrow==26.0.1 \
  python -m experiments.magi_hg_round.m1_ibl_mean_replication --cache "$HOME/Library/Caches/magi-hg/ibl-m0-v1"
```

## 验收记录

待按预锁协议执行。
