# MAGI-HG H0｜名义 TR 纵向重放：全库日期审计

**H0-Offline 已单独立协议，不再要求在线到达时钟。公开日期证据仍不足，K=0/1/2/4 未评分。** 没有新队列进入原始百区核验；没有下载 BOLD 或事件文件。原 H0 固定双记录、历史结论及在线门不改。

## 先锁口径，再查全库

[离线协议](../results/magi_hg/h0_hcptrt_offline_longitudinal_v1_protocol.json)于 `ee63d5c09e` 提交，早于网络查阅扫描表；执行器 `07a1314a83`。仅在 [CNeuroMod 的公开同意范围](https://docs.cneuromod.ca/contents/access.html)内使用公开 Git/CONP 源。覆盖 [hcptrt 原始冻结修订](https://github.com/courtois-neuromod/hcptrt/tree/e5e6a21c93f1dff5dd4955add6a7b1279d721641)的 5 人、51 个 BIDS 会话和 555 个规范 BOLD 条目。用 `_scans.tsv` 的 `filename` 精确匹配会话相对路径，要求唯一完整的 ISO `acq_time`，在同一发布版内按人和采集日去重。不用会话编号、Git 日期、只含钟点的侧车或不同发布的混合行补轴。归档只留受试者内日期序号和来源摘要，不留绝对采集日期。

[历史补证协议](../results/magi_hg/h0_hcptrt_offline_historic_v1_protocol.json)也在历史请求前提交（`0983d69769`；执行器 `ddbbd06368`）。逐个比对两份既有公开 CONP 修订的 51 个会话；只有与主发布规范路径、Git blob 和文件模式相同的原始 BOLD 才可入旧发布轴。两份旧版各有 555 个一致的 BOLD 对象。12 个与主版本 404 对象相同的扫描表指针不重试；其余在预锁 K 支持筛查后逐一查询。两个旧发布不视作独立复现。

## 验收：不存在可核验的两日对，更无完整 K 队列

| 发布轴 | 实查扫描表 | 可读 | 实测 404 | 与主发布相同的已知缺失、未重试 | 同人同任务最多可核验采集日 |
|---|---:|---:|---:|---:|---:|
| 主发布 2026.12 固定修订 | 51 | 1 | 50 | 0 | 1 |
| [CONP 2022](https://github.com/conpdatasets/cneuromod/tree/09627ffdeaeffc86dbc0447fecbea73d1807c69f) | 39 | 1 | 38 | 12 | 1 |
| [CONP 2020](https://github.com/conpdatasets/cneuromod/tree/39b26cabd49f8d81c3c4f5b0c47591b278616d04) | 39 | 1 | 38 | 12 | 1 |

主发布唯一读到的是 `sub-01/ses-001`，匹配到 5 个规范 BOLD 全时间戳条目；多个 run 不算多个日。两份历史轴的扫描表与可绑定支持见[逐会话账本](../results/magi_hg/h0_hcptrt_offline_historic_v1_results.json)，主发布见[全库审计账本](../results/magi_hg/h0_hcptrt_offline_longitudinal_v1_census.json)。404 只说明在本次公开、固定路径上拿不到证据，不证明两记录同日或发布方没有日期。旧固定配对的原始百区覆盖仍是 98/100 和 100/100；该结果没有替代新队列的空间资格。

## 离线与在线分流

- **Offline。** 完整 K 网格需同人同任务至少六个可核验日（四个历史、两个目标）。随后先冻结精确原始对象、真实时间跨度、100/100 区与原始入口的截断、后缀及不可用帧扰动核验。按 `(体积下标+1)×TR` 放行，正 K 总历史量相同、两目标日校准预算相同；仅神经历史与固定任务锁相残差分开计分。残差模板用目标日校准前缀拟合，不把未来任务信息作为预测特征。不为通过而改成 98 区或事后缩小 K。本次没有 BOLD 预测、生成、HRF 或跨日得分。
- **Online。** 实测接收端时钟、迟到/丢帧、空间与运动校正的前瞻证据仍是独立门；名义 TR 不为它提供证据。
- **最小补证。** 请发布方提供一个任务下六条精确 BOLD 的同轴脱敏采集日序号，绑定发布路径和对象摘要，不需要真实日期或实时到达日志。数据发布前若另开同 run 时间留出，应另锁、另报，不能补写纵向结果。

## 复现与验证

隔离 Python 3.12.16，NumPy 2.4.6、SciPy 1.17.1、Nibabel 5.4.2。运行 `python -m experiments.magi_hg_round.h0_hcptrt_offline_longitudinal`，再按独立锁运行 `python -m experiments.magi_hg_round.h0_hcptrt_offline_historic`；只在没有既有新账本的副本执行。主发布共 152 次静态 GET、14,725 字节响应体；历史每版 116 次扫描元数据 GET、12,349 字节响应体，另共用 3 次 Git tree API 调用。不存原始表内容及日期值。

`test_magi_hg_h0_hcptrt_offline_historic.py`、`test_magi_hg_h0_hcptrt_offline_longitudinal.py`、`test_magi_hg_h0_hcptrt_feasibility.py`、`test_magi_hg_longitudinal_inventory.py` 的定向 `pytest` 共 26 项通过。另从账本独立复核 51 会话、555 规范路径、主/历史传输回执、逐轴 K 支持和不可评分门。Blind-6 未读取、未重跑、未修改。
