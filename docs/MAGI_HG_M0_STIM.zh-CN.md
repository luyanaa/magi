# MAGI-HG｜M0-Stim 离线刺激响应复核

先单独提交 [冻结协议](../results/magi_hg/m0_stim_v1_protocol.json)，再从 DANDI 000458 发布版读取评分片段。只用一只小鼠的一份 NWB；不接入 Blind-6，也不做任何实机刺激。[^data][^paper]

## 执行口径

- 锁定清醒期、深层 MOs、60 µA 的前 48 条发布有效脉冲。按时间划分 28 条拟合、4 条隔离、16 条测试。同一脉冲后移 1 秒为时移对照，不是真实 sham。
- 仅截取 EEG、MOs 和 VAL 已排序单元的同钟刺激窗；使用发布转换与时间戳，屏蔽近刺激伪迹区，不以反应峰选择延迟、通道或试次。`is_running` 的定义包含刺激之后的观测，不作为模型输入。
- 固定剂量的条件响应核只拟合训练窗。与刺激前持续、训练常数和时移核分别比较，另测真实核对伪时点的假阳性；数据可用性与各读出是否通过响应门分别裁决。

[^data]: Claar 等，DANDI 000458，版本 `0.230317.0039`：[10.48324/dandi.000458/0.230317.0039](https://doi.org/10.48324/dandi.000458/0.230317.0039)，CC BY 4.0。
[^paper]: Claar、Rembado 等，*Cortico-thalamo-cortical interactions modulate electrically evoked EEG responses in mice*，[eLife 84630](https://elifesciences.org/articles/84630)。
