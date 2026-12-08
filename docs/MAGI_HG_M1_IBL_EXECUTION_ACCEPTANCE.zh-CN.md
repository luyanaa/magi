# MAGI-HG M1｜IBL 单鼠多区预测与自由生成基线

[预锁协议](../results/magi_hg/m1_ibl_v1_protocol.json)只读 [M0 增补归档](../results/magi_hg/m0_ibl_range_v1_results.json)：`CSH_ZAD_019`、`probe00`，同探针 Allen CCF `Isocortex`／`TH` 各 20 个已验收单元，1 s 活动率。沿用原 300 s 窗，不重选单元或动物；前 180 箱拟合、随后 60 箱完全不用、最后 60 箱评分。此窗在 M0 已报告，不是新盲测。用户要求保持 Blind-6 不动，本实验也不重算或修改 M0。

## 比较与信息集

- 预测：每个起点只给当时已完成的两区计数箱，不给行为、未来任务或后续神经观测。1 s／5 s 共用 55 个起点，15 s／30 s 另共用 30 个起点。报告逐区 RMSE、两区联合 NLL 和边际覆盖；不把重叠起点当独立重复。
- 对照：拟合均值（IID/full Q）、持久预测、对角 AR(1) 的独立与相关创新、固定共模／差模参考、范数受限的 ridge VAR(1)。对角两臂 A 和 Q 对角相同，用于区别滞后动力学与同期共享噪声。共模／差模不是已辨识的区域—全局层级；VAR 跨区系数不是有效连接估计。
- 自由生成：以拟合期稳态起始，每臂 512 条 60 s 路径；起始和演化不读取评价窗。将协方差、相关、ACF、低频能量与路径能量分数与同一观测块比较。模拟分位数不是观测置信区间；不裁掉高斯负活动率，单列占比。

工程验收要求重现 M0 的 1 s／5 s RMSE、严格信息集、稳定和有限输出；**不设优劣晋升线**，也不移植斑马鱼生成门槛。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q --import-mode=importlib tests/test_magi_hg_m1_ibl.py
.venv/bin/python -m experiments.magi_hg_round.m1_ibl_regional_baseline
```

## 验收记录

待按预锁协议执行。
