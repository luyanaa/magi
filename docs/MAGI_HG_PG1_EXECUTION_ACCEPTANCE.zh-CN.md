# MAGI-HG P0 PG1｜执行与验收报告

_双鱼开发试验。协议和本页的验收判据先于跑分独立封存。_

## 试验卡

[机器可读锁定协议](../results/magi_hg/pg1_v1_protocol.json)是切分、候选、超参数和门禁的唯一配置源。PG1 问的是：在相同因果观测接口、训练长度、潜维和扩散预算下，少量耦合或振荡参数能否减少较长开环的隐藏 ROI 误差。不是自由生成、同步恢复、跨鼠／鱼迁移或真实机制辨识实验。

只读 [`Z1-P` 已登记](MAGI_V2_ZEBRAFISH_ARCHITECTURE_AND_PLAN.zh-CN.md#L329)的 `5112020_f0_ok`、`5112020_f1_ok` 两份温控开发 `traces.h5`，先校验 SHA-256。按标称 `Δt=0.5 s` 用 `0:3780 / 3780:5040 / 5040:7560` 三段。沿用历史的训练 ROI 过滤规则、固定抽样顺序及 512 个评分探针；从原设计池取 512 个输入 ROI。输入与评分探针不重叠。Blind-6 的输入、封存制品、协议和策略一律不读、不改；`salt`、`taxis` 不访问。不开启下载或刺激／行为协变量。

## 匹配比较与评分

| 候选 | 生成元 | 漂移参数槽数（64D） |
| --- | --- | ---: |
| 对角 OU | $-D$ | 64 |
| 低秩耗散耦合 OU | $-D-UU^\top$，$\operatorname{rank}(U)\le2$ | 192 |
| 分块振荡 OU | $-D+S$，相邻二元、$S^\top=-S$ | 96 |

`D` 为有界正对角。三臂匹配精确单步离散拟合损失；耦合和振荡使用同一结构范数惩罚。另报历史 Z1-P 矩拟合的对角 OU 在相同输入、起点和探针上的误差；此为额外对角防线，不是重跑 v2 恢复实验。`raw_slow_drift` 仅在训练时用因果慢趋势确定图表；应用时固定训练尺度、基底与读出，不以 EWMA 更新未来基线。每个起点用同一帧输入观测的投影初始化，之后纯开环。共同扩散、共同读出和共同读出残差噪声只用训练估计。主比较 64D，32D 为锁定敏感性，不用于改裁决。

| 项目 | 执行口径 |
| --- | --- |
| 评估 | 同起点、同探针的 4.5、13.5、27.5 s 端点。主终点 27.5 s，汇总各鱼 RMSE（训练 SD）、边际高斯 NLL（nat／探针）和描述性边际 90% 覆盖率。窗口不作独立动物，校准段仅报告，不据其选超参。 |
| 数值门 | 优化成功，连续漂移满足耗散约束；核对 Lyapunov 残差、离散过程协方差 PSD，及变步长下转移和协方差半群。任务读出度量 $W=H^\top H/n_{\rm probe}$ 满秩时报告 $G_L=\max_{1\le j\le55}\|W^{1/2}e^{Fj\Delta t}W^{-1/2}\|_2$；该度量奇异时不声称这一上界。 |
| 开发晋升门 | 在 **两鱼** 64D 上分别通过：27.5 s RMSE 较两种对角参考各改善至少 1%；较匹配对角的 4.5 s RMSE 不恶化超过 1%，27.5 s 边际 NLL 不增加超过 0.02 nat／探针；数值门通过且任务 $G_L\le4$。振荡臂另需每鱼至少一个落在预定频率内带的复特征对。 |
| 边界 | 判据是开发筛选，不是统计非劣效、外部确认或真实生物振荡证据。边际评分条件于共同点初值，未传播起点估计不确定性。即使通过也只能进入新数据的锁定检验。 |

## 执行入口与证据保全

依次运行定向单测、一次锁定的真实开发试验。单测覆盖受控耦合／振荡转移、离散协方差、预测信息集、ROI／时间边界和逐鱼合取门；直接记录数值失败，不按测试结果换阈值。结果只写新 PG1 名字空间，已存在的主结果拒绝重写。

单测使用项目 `.venv`（共享 pytest bootstrap 需要既有 PyTorch）；评分使用独立 HDF5 环境。这是执行环境更正，不改变协议或验收项。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q --import-mode=importlib \
  tests/test_magi_hg_pg1.py \
  tests/test_v2_b0_continuous_time.py::test_van_loan_semigroup_and_quadrature
uv run --offline --no-project --python 3.12.16 \
  --with numpy==2.4.6 --with scipy==1.17.1 --with h5py==3.16.0 \
  --with hdf5plugin==7.1.0 \
  python -m experiments.zebrafish_v2_round.pg1_structured_ou \
  --cache "$HOME/Library/Caches/magi-zebrafish-crossfish/palieri-10281421"
```

## 验收记录

未执行：本节在协议封存时不含结果。正式跑分后记录协议与执行源码摘要、逐鱼各臂的评分、数值门和晋升裁决。负结果保留。
