# MAGI-HG P0 PG2｜慢快与有色残差生成

_开发试验。先锁协议，再单次跑分；不作外部确认。_

## 协议与边界

[机器可读协议](../results/magi_hg/pg2_v1_protocol.json)先于评分独立封存。沿用 [PG1 输入锁](../results/magi_hg/pg1_v1_protocol.json)：两条既有 Palieri 温控开发鱼，固定 512 路输入与 512 路独立探针，探针只在训练期参与拟合输出映射与测量噪声。只读这两份 SHA-256 固定的 `traces.h5`；不读取或修改 Blind-6、`salt`、`taxis`，不反调 PG1。

## 匹配对照

| 实验臂 | 64 槽主比较 | 32 槽敏感性 |
| --- | --- | --- |
| 对角 OU | 64 个原始图表得分 | 32 个原始图表得分 |
| 慢快 | 4 慢锚 + 60 快态 | 4 + 28 |
| 慢快 + 白残差 | 4 慢锚 + 44 快态 + 16 白残差 | 4 + 20 + 8 |
| 慢快 + 有色残差 | 4 慢锚 + 44 快态 + 16 有色残差 | 4 + 20 + 8 |

复用 PG1 的对角 OU 均值动力学族及训练图表。在慢快臂中，前四维改为训练尺度上的因果 EWMA 慢锚，其后生成时与快态分别自主滚动。慢锚不是实时去基线；黑窗内没有 EWMA 观测更新。残差取输入 ROI 图表中与宏观块正交的尾部载荷，继承 v1 [低秩时序因子](../decoder/colored_residual.py#L214)思路，不引入其调温网格或逐通道 AR 状态。白版与有色版共享读出、测量方差、因子零时滞协方差及起点信息，只改变因子转移。比较匹配总槽而非宣称完全等计算量；白因子槽无跨帧记忆。

## 评价与门禁

- **主要制度：** 每鱼 16 个锁定非重叠起点，均用当时及过去已可用输入初始化，之后自主生成 27.5 s，不读后续观测。探针初始和未来值均不输入生成器。
- **独立诊断：** 180 s 无观测生成。初值从训练拟合平稳分布抽样；每鱼每臂每预算的一组轨迹与七个完整评价块评分。这不是对这些评价块的条件预测。
- 保留 [v2 的三项生成误差结构](../experiments/zebrafish_v2_round/z1_dimension_scan.py#L86)，在 2 Hz 上约匹配物理时滞，并报告路径能量分数、ACF 与 PSD 误差。不把工程阈值 `0.15 / 0.10 / 0.10` 写成既有 v2 结果复现。主判据要求 64 槽两鱼各过三项绝对门，并至少改善 1% 路径能量分数（vs 匹配对角；有色臂另与白残差比）。有色机制对照和 32 槽、180 s 结果分别记账。
- 若有色臂只改善白残差的时间统计但未过生成门，保留为机制信号，不晋升。不把宏观维数转移到残差报告为总维数下降。

评分口径在跑分前勘误：合成回归查明 v2 的时滞协方差是先保留「时滞 × 探针」数组，再对误差取 RMSE；不能先平均探针后计算误差。独立提交此澄清，保留初始协议提交 `0e43e8e5a8`；未读取开发荧光或改其他设计和门限。

## 执行入口

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q --import-mode=importlib tests/test_magi_hg_pg2.py
uv run --offline --no-project --python 3.12.16 \
  --with numpy==2.4.6 --with scipy==1.17.1 --with h5py==3.16.0 \
  --with hdf5plugin==7.1.0 \
  python -m experiments.zebrafish_v2_round.pg2_slow_fast_generation \
  --cache "$HOME/Library/Caches/magi-zebrafish-crossfish/palieri-10281421"
```

## 验收记录

尚未执行。正式运行后记录逐鱼裁决与产物摘要，不改本页的预跑门禁。
