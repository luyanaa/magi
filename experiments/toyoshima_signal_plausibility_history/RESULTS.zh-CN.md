# 综合结果：真实已处理信号审阅、复现与边界

_2026-11-02。本文只汇总本轮来源恢复后的真实审阅与复现；不重算或改写任何历史 loss。_

## 结论先行

1. **来源已恢复，且是同一版本**：20 条 record 的 20 个 signal 与 20 个 label 文件 SHA-256 全部等于冻结 `source_plan.json` 的 pin（40/40），`plan`/`contract` 各自的 pin 也一致。恢复的是同一批已处理数组，不是替换数据。
2. **真实信号审阅**：4 个具名神经元（ASEL / ASER / BAGL / BAGR）共 **65 条**已处理轨迹（80 个 record×neuron 槽位中 65 present、15 missing）在静态图面上总体连续、动态多样、**视觉上大体合理**。这是有边界的描述：记录 20 的多条具名轨迹在同一段出现负尖峰、记录 22 的 ASEL 有一处窄正峰、记录 24 的 BAGR 有一处深负尖峰，均**仅记录，不排除**，也不构成失败标签或自动 QC 规则。
3. **旧 conditional 结果保持历史快照**：三个 contrast 的 animal 等权 mean / median / 改善比例并列如下（直接读 `conditional_results.json`，未新 fit、未 reweight、未挑指标）。17 只 animal 全部保留；评分域仍是旧的 62 scored + 14 `unsupported_target_unit`。
4. **边界**：不要求每只 animal 或每个层级都“赢”，不作统一的科学 PASS/FAIL，也不把任何单只 animal 当作否决。当前 BH 整体收益未获点估计支持，**不等于**系统无记忆或无可推广动力学。
5. **范围**：本轮只补真实信号审阅与复现，不是新数据上的独立 replication，也不是新的模型拟合。
6. **AI 审图不证明**原始 YFP/CFP 荧光、ratio 构造、追踪身份或任何生理因果。

## 来源与版本

| 项 | 值 |
|---|---|
| 源文件 pin | 40/40 与 `source_plan.json` 一致（20 signal + 20 label） |
| plan / contract SHA-256 | `9500b98e…dbafe` / `c8431595…fa82e`，均与 pin 一致 |
| records / animals / animal-AN units | 20 / 17 / 19 |
| unit 行 / 旧评分域 | 76 行；62 scored + 14 `unsupported_target_unit` |
| literal 标签槽位 | 65 present / 15 missing（共 80） |
| signal 实际字节合计 | 31,706,560 B（30.238 MiB；float32 payload + npy header） |
| 恢复后输入 manifest | `receipts/input_manifest_recovered.json`，SHA-256 `86cfe468…a77b7b0` |
| figure manifest | `figures/figure_manifest.json`，SHA-256 `8a45758c…f977edc` |

missing 只表示该 record×neuron 槽位没有字面标签、因此没有对应具名轨迹可画；它既不是 0 值，也不是信号读取失败，更不等同于旧评分域里的 `unsupported_target_unit`（两者的判定层面不同）。

## 真实信号审阅（已冻结）

审阅按冻结顺序逐张进行，覆盖全部 20 张真实 PNG 与 65 条已处理轨迹：

- 记录与结论：[`review/VISUAL_REVIEW.zh-CN.md`](review/VISUAL_REVIEW.zh-CN.md)（SHA-256 `2675a3fa…9b9aee`）
- 机器可读明细：[`review/visual_review.json`](review/visual_review.json)（SHA-256 `8fa658bc…0816ff`）
- 图册入口：[`gallery.md`](gallery.md)；每图 SHA-256 与尺寸见 `figures/figure_manifest.json`

总体可见特征：大多轨迹呈连续的全程线形，包含重复振荡、密集不规则起伏、较慢基线变化、平台样阶段与短促尖峰；没有普遍性整段空白或全部具名信号平坦的现象。需要注意的局部现象已如实保留（记录 20 多条同段的负尖峰、记录 22 ASEL 的窄正峰、记录 24 BAGR 的深负尖峰），但本报告不据此删样本、不据此重定义评分域，也不把它们解释成处理故障或真实活动的因果证据。

审阅限制（须与结论一起读）：

- 图上是已处理、已缩放的 YC2.60 ratio：上游已包含 median/outlier 处理与填补、线性去趋势、逐迹线均值扣除与标准差缩放；精确时间支持与边缘处理未知。
- 横轴是存储样本索引 0–5999，不是已验证的物理时钟；未做刺激对齐，因此不判断刺激响应或状态对应关系。
- 静态 PNG 不能验证原始荧光、ratio 构造、追踪身份或生理机制；每个面板使用独立 y 轴，不能跨面板比较显示幅度。

## 旧 conditional 结果（历史快照，原样保留）

这里比较的是既有预测任务的 loss 差，负值表示 BH 更有利，正值表示 BH 损失更高。每 animal×AN 内对 available scored neuron units 等权 → animal 内对 available AN 等权 → animal 等权；14 个 unsupported 保留 null 不补零/不入均值，17 animal 均有可用 D。

下表的数值来自 `conditional_results.json`（机器读结果），三列并列、不作“最优指标”选择：

| contrast | 定义 / 角色 | animal 等权 mean | median | + / − animals | 改善比例 | effective animals |
|---|---|---:|---:|---:|---:|---:|
| `H_noP` | BH − B1（primary） | 0.003432993 | 0.000560387 | 9 / 8 | 0.470588 | 17 |
| `H_vs_Q` | BH − BQ（secondary non-nested substitute） | 3.285388e-06 | 0.000400387 | 10 / 7 | 0.411765 | 17 |
| `BH_minus_B0` | BH − B0（B0 为当前 sign-onehot 设置） | 0.003454429 | 0.001188641 | 9 / 8 | 0.470588 | 17 |

读法边界：

- 三列的 animal 构成相同（17 只、无排除）；mean、median 与改善比例并列展示。`H_vs_Q` 的 mean 接近 0、median 仍为正；这不证明等价，也未显示 BH 整体有利，三摘要不挑选。
- 不把 animal 等权差除以 unit 等权 model mean loss 求相对改善；独立算术对账是预先给定 abs/rel 1e-12 容差内一致，非逐 bit 全等。
- 该 JSON 的 `visual_status` / `visual_status_note`（`NOT_VERIFIED_SIGNAL_CONTENT_UNAVAILABLE`）是当时信息，保留未改；当前真实审阅不追溯修改它，也不把它当作当前状态。

## 复现与证据

- 20 张真实图：`figures/record01_sample1_traces.png` … `record20_sample24_traces.png`（1000×880），逐图 SHA-256 见 `figures/figure_manifest.json`。
- 图册：`gallery.md`（链接指向 `figures/…`，20/20 可解析）；逐 record×neuron 统计：`receipts/trace_summary.csv`（80 行，65 present / 15 missing）。
- 证据链：
  - 恢复前 probe 与文件状态：`receipts/recovery_probe.json`、`receipts/recovery_probe_detail.json`、`receipts/recovery_probe_file_state.json`、`receipts/recovery_probe_salt_ready.json`
  - 40 文件预检：`receipts/recovery_preflight_run.json`（B）
  - canonical 首次真实绘图：`receipts/recovery_render_run.json`（C）
  - 覆盖保护与 20/20 字节复现：`receipts/recovery_reproduction_run.json`
  - renderer 路径元数据修复与双路径验证：`receipts/renderer_path_fix.json`
  - README 图像复现 block 的执行记录：`receipts/readme_repro_run.json`；早期失败证据保留在 `receipts/doc_repro_run.json`
- 复现命令与注意事项见 [`README.md`](README.md) 的“复现”一节。正式真实输出默认拒绝覆盖，不要用 `--force`；复现写入新临时目录，并在核对后删除。
- 当前 renderer 的 20 图复现与 canonical 图 **20/20 字节相同**（SHA-256 与 1000×880 尺寸逐一匹配）；这是文件级复现证据，不是对上游处理或生理意义的额外证明。

## 边界与未做

- 未新增模型拟合、未新增 mask、未重算或改写任何损失、未改动 cohort 或评分域；62+14 与 17 animals 原样保留。
- 未把本轮结果当作新数据上的独立 replication；也没有跨 animal 或跨层级的统一胜负门槛。
- 未读取或修改 Drive / 离线 / 账户 / 同步设置；文件可读性只以 pin 与读取结果记录，`dataless` 属于文件状态观测，不是对客户端设置的推断。
- 旧 `CARD.zh-CN.md`、`CONDITIONAL_RESULTS.zh-CN.md`、`conditional_results.json` 及其时间点原样保留，仅供追溯当时信息。
