# H0-L｜MSC02 日序溯源与不依赖争议顺序的前向设计

**已经定位版本冲突，尚不能裁定实际采集先后。** 同一静息影像在初版 `00001` 的日期支持 09 → 10；`00002` 和 `1.0.4` 的扫描表支持 10 → 09。当前会话表仍支持 09 → 10。原[人类纵向方案](MAGI_HG_H0_L_MSC_DESIGN.zh-CN.md)维持 HOLD。不能把初版日期贴到新版，或拿两个相同的修订表作两票。

## 同一批对象，版本间元数据发生变化

- [当前版绑定](../results/magi_hg/h0_l_msc_provenance_v1_results.json)：官方 `1.0.4` 解析到 `727a0a4e25ec3f7bea1a20c955ea860206b31e77`。24 份文本与 [H0-L 元数据清单](MAGI_HG_H0_L_MSC_METADATA.zh-CN.md) 的 SHA-256 和 Git blob 一致。20 个静息影像的 Git 附件键为 MD5E，长度和摘要分别与原 HEAD 长度和 ETag 匹配；没有重新读取影像或验证影像正文 SHA-256。
- [跨版本协议](../results/magi_hg/h0_l_msc_original_v1_protocol.json)与[逐对象结果](../results/magi_hg/h0_l_msc_original_v1_results.json)：三个标签中，逐路径 20/20 个影像链接的 Git blob ID 相同。争议 `MSC02/func09` 对应的链接在三版均为 `eb1125e828b3067897c4972ccfbb9af96e54a497`。Git 链接 ID 证明链接内容相同，不是对影像正文重新哈希。
- 初版按自身 `PDDL` 声明核验。两人各 10 个可排序的不同静息日，与各自会话日逐一一致，都是 01 到 10。初版与 `1.0.4` 的 22 张会话、扫描 TSV 中，仅 `sub-MSC02/ses-func09/sub-MSC02_ses-func09_scans.tsv` 的内容不同。初版可用于**另立、明确标注版本的复现设计**；它不是独立采集日志。若修订意在纠正初始标签，仅使用旧版仍可能泄漏未来信息。

## 为什么不是单纯的会话编号问题

按 [OpenNeuro 官方发布仓库](https://github.com/OpenNeuroDatasets/ds000224) 的不可变提交，复查 MSC02 会话表、末三次扫描表和当前其余七次扫描表。三版共 19 个文本响应、10,206 字节。仅在内存按精确静息文件名匹配时间；其他行只统计日期一致性，不保留原始日期或时间。当前 11 张表同时核对上次匿名对象清单的 SHA-256。

| 发布标签 | 09 扫描表行数 | 与会话日同日的行 | 静息行按采集日排的末三次 |
|---|---:|---:|---|
| [00001](https://github.com/OpenNeuroDatasets/ds000224/tree/00070e2891945a74f5c4b3dc9537d469648584ae) | 1 | 1 | 08 → 09 → 10 |
| [00002](https://github.com/OpenNeuroDatasets/ds000224/tree/7d509bb1a311fee5a0f8eb8b38fc03cd45ab05bc) | 8 | 0 | 08 → 10 → 09 |
| [1.0.4](https://github.com/OpenNeuroDatasets/ds000224/tree/727a0a4e25ec3f7bea1a20c955ea860206b31e77) | 8 | 0 | 08 → 10 → 09 |

三个版本的会话表对末三次的时间取值不变，08 和 10 的静息时间也未变。**变化定位到 09 号扫描表**：初版只有静息一行；下一版八行都落在另一个自然日，静息在前，八行总跨度不超过两小时。后两版这张表的 SHA-256 完全相同。不是只有一条孤立的错误时间戳，也不能把八行当成八份独立证据。[变更说明](https://github.com/OpenNeuroDatasets/ds000224/blob/727a0a4e25ec3f7bea1a20c955ea860206b31e77/CHANGES) 没有给出这两次静息的先后裁决。记录修订的先后不是采集的先后。

[历史审计协议](../results/magi_hg/h0_l_msc_provenance_v1_protocol.json) · [时间比较实现](../experiments/magi_hg_round/h0_l_msc_chronology.py) · [逐版回执、两种排名和历史集合](../results/magi_hg/h0_l_msc_chronology_v1_results.json)。

## 对 H0-L 前向切分的影响

按对象路径而非名次对齐，枚举每人 6 个目标、4 种 K。MSC01 全部目标和 MSC02 的 05–08，在两种排序下都取相同历史。MSC02 的 09/10 只有 K=0 历史相同。因此 48 个目标×K 中 42 个历史集合不变，乘以四档 T 得 **168/192 个预算格**。这只是集合比较，不是已放行的样本量；身份不同的跨版对象不能互换。

| MSC02 目标 | 会话表下最近四次 | 当前静息扫描表下最近四次 | 两种日序都严格在前的最近四次 |
|---|---|---|---|
| 09 | 05、06、07、08 | 06、07、08、10 | 05、06、07、08 |
| 10 | 06、07、08、09 | 05、06、07、08 | 05、06、07、08 |

若另立偏序敏感性分析，两次争议目标均只使用 08 以前（含 08）的已完成记录，彼此隔离；K=1 取 08，K=2 取 07、08，K=4 取 05–08。禁止用第一个完成评分的争议日更新另一个。这是“最近可证实在前”的估计量，不是原协议的“实际最近 K 日”。不能把敏感性分析冒充原主分析，不能通过预测得分反选日序。

## 推荐处置

1. 将[共同历史清单](../results/magi_hg/h0_l_msc_common_history_v1.json)作为独立设计候选。每个目标与 K 明列允许的历史；只有前置目标所有评分完成后才可入史。任何拟合、归一化、模型选择与跨日状态都受同一清单限制。每个目标仍有 1/2/5/10 分钟适应窗，按人汇总；不是新增独立样本。清单仅在两个候选日序下安全，并非对其他潜在日期错误的保证。未授权影像读取或评分。
2. 原最近 K 日方案仍需要发布方将原始采集先后绑定到具体的两个静息对象。可经 [OpenfMRI 数据页的项目联系人](https://www.openfmri.org/dataset/ds000224/) 核实，**未代发**。只需顺序或勘误，不需要受试者日期。

> For ds000224, sub-MSC02, did the resting-state BOLD acquisition in ses-func09 precede or follow ses-func10? The rest annex links are identical across tags 00001, 00002 and 1.0.4, but the func09 rest acquisition timestamp changed when the scans table expanded from one to eight rows. The sessions table did not change. Can you confirm which ordering applies to the resting runs, preferably with a versioned correction or anonymized ordinal record? No absolute dates are needed.

## 可复核性

[快照绑定](../experiments/magi_hg_round/h0_l_msc_snapshot.py)与[跨版实现](../experiments/magi_hg_round/h0_l_msc_original.py)按 `81f085b0` 执行，未跟随影像链接。两个新 JSON 的结束符从字面量反斜线加 n 规范化为合法结尾，原 JSON 正文逐字节不变，源指纹保留执行时版本。离线回写复核和 39 项测试通过。核对三版对象、候选日序、误入未来历史与缺日拒绝；影像正文 0 字节、无目标评分。研究背景：[Gordon 等，Neuron (2017)](https://doi.org/10.1016/j.neuron.2017.07.011)。
