# Metadata preflight 独立技术审查

_审查范围：metadata-only Stage A/B 预检实现、纯 metadata helper 输出及其实际运行收据；protocol 仍为 DRAFT，日期 2026-11-03。_

---

## 🔍 审查范围与方法

本审查独立检查 `preflight.py`、`test_preflight.py`、`inventory.json`、`metadata_preflight.json` 与 `verification_receipt.json`。参考表由 `source_plan.json`、20 个原始 `calcium_ids/{sample_id}.txt` 标签文本和名义 manifest 直接构造；共同可见集合、same-record panel、物理动物/AN roster、权重和每条 canonical window boundary 均独立计算。生产 helper 的输出作为被审对象，与该参考表逐项对照；没有用生产 `check` / validate 结果生成参考值。

本轮未运行 CLI 或 tests，也未打开任何 `.npy` signal 文件。仅执行了纯 metadata helper 来读取待审 helper 输出；没有读取响应、提取特征、fit、CV、预测或科学评分。因此，本报告的结论仅针对技术 metadata consistency，不构成 scientific acceptance 或模型效果判断。

## 📊 独立 oracle 结果

| 检查 | 独立对照结果 |
|---|---|
| 两步 panel 规则 | physical-animal union→intersection 为 `RID/RIMR/RMDVR/RMED`；animal×AN union→intersection 为 `RIMR/RMED`；随后逐 record 验证同一记录 joint panel，19/20 支持。 |
| Literal 行映射 | 20 个 inventory 有序 label list 与 raw 文本逐行一致；19 个支持 record 的 RIMR/RMED 行映射均一致。Record 23 行号为 RIMR=49、RMED=54；record 24 仅有 RMED（第25行），缺 RIMR。19 个 animal×AN unit 都有至少一个同-record joint 支持。 |
| Canonical geometry | 用源计划 `frames/first_frame/half_period_frames` 独立按 binary64 `floor(float(first_frame)+((24+j)*float(P))/3.0)` 计算，并与纯 helper 全表对照：20 条 boundary 向量、1,370 个 boundary 值、1,350 个半开窗口、1,230 个潜在 prediction origin 全部一致。每个 target 紧接当前窗口且无 frame 重叠。 |
| 登记支持与机会 | 19 个支持 records 共 1,176 registered target rows、1,290 windows；20 个 record 的全部 geometry 为 1,350 windows。Record 24 为 N=14、L=60、T=54，但 registered rows=0；record 23 仍有 54 个登记 target rows。receipt 正确使用 `registered_target_rows`，不称这些计划行已评分。 |
| Outer/inner roster | 19 个 target unit 的完整 source 列表与 nested cross-fit 列表逐项对照：AN0 每个 target 有10个同AN outer donors，AN1有7个；166个 outer training-G CF set、166个 inner validation fold、1,326个 inner-training-G CF set；最少 inner-G donor 数为5。target、training、validation physical animal 的排除与各层 record partition 均一致。 |
| Target weights | 对完整 1,176 行独立展开 `1/(17*U_a*R_u*T_r)`，与 19 条实际 record-level helper weight map 对照，零不匹配，总权重为1且17个 physical animal 各合计 `1/17`。Record 24 在支持定义前排除，故 record 23 所属 unit 的 R=1，record 23 每行权重为 `1/(17*1*54)`。 |
| Manifest/时钟 | 24 行 manifest 中固定 source-plan 的20个 record 均能映射；额外 sample ID 3/8/16/21 未混入固定 cohort。first-frame 与 half-period 在名义 rounding tolerance 内匹配；fps 未用于重建窗口。 |

完整 roster、helper boundary 与 target-weight 对照在本审查的临时内存 oracle 中完成；未添加第二份永久实现。`metadata_preflight.json` 本身只保存 geometry 摘要端点与数量，没有完整 nested rosters/window table/row map，故上述独立 helper 对照补足了对全表与全 CF 集的审查。

## 🔐 代码、哈希与运行边界

- `read_npy_header`（`preflight.py:94–130`）只读取 `.npy` magic/version/header 长度和 header bytes，随后通过 `stat` 取得文件大小；数组 data 区未读取。静态审查的 `sha256_file` 调用仅覆盖合同、manifest、label text、source plan、protocol 和 metadata inventory，没有将 signal `.npy` 路径传给整文件 hash 函数。
- Stage A/B 的 header/size 字段与 20 条 source-plan 形状、dtype、label 行数及 `data_offset + array_nbytes` 均相符。每条 signal SHA 只携带 source-plan 声明值；`payload_sha256_recomputed=false`。未来分析前的协议策略是核验含 header 与 data 的完整 processed `.npy` 文件 SHA；本轮没有做该核验。
- `validate_sha256_pins`（`preflight.py:1024–1052`）要求四个固定 pin 名称集合精确匹配且非空，缺少/额外/空 pin 都不能通过；与当前 protocol 四项实际 SHA 对照一致。协议 SHA 作为 `protocol.actual_sha256` 记录，已删除把 inventory hash 错标为 protocol declared pin 的字段。`metadata_preflight.json` 不再硬编码 synthetic-test 已运行证据；tests 的实际运行记录在独立 `verification_receipt.json`。
- 计划 target rows 在 Stage B summary 中统一称 `registered_target_rows`；record 24 是0登记行、54个潜在机会。`summary` 没有把计划行称为 scientific scored rows。
- 实际运行收据记录 Fast 运行了15个 synthetic tests（exit 0）及 metadata `validate`（exit 0，24 checks、0 failures）。当前 `metadata_preflight.json` 正确 pin DRAFT protocol SHA `b0a4634b…`；该 PASS 仅表示 metadata 技术一致性，receipt 也明确不是 scientific/effect acceptance。

## ✅ 结论与非阻塞事项

**没有发现未解决的 material code/helper-output/metadata-preflight defect。** 审查中提出的四项 producer 收据问题已在最终 DRAFT checkpoint 修复：移除 validate 中硬编码 tests 结果、移除错归属的 protocol SHA 字段、把计划行字段更名为 `registered_target_rows`，以及让固定 SHA pin 集合对缺失/额外/空值 fail closed。当前 synthetic test 包含缺 pin 回归用例。

有一项非阻塞的冻结收尾事项：`verification_receipt.json` 的 captured README digest 是 `a0fca767…`；随后仅将 README 状态行的测试数由14更正为15，当前 README digest 为 `cb34600e…`。已捕获的命令运行记录仍准确描述当时的15-test/24-check运行，但该 DRAFT receipt 尚不是对当前全部文档的最新 pin。Parent 已安排在 protocol 状态/日期冻结后做一次最终 tests+validate closing；该运行应更新 `metadata_preflight.json` 与 `verification_receipt.json`，并将最终 README hash纳入收据。

## 🔗 审查文件与证据

| 文件 | SHA-256 / 状态 |
|---|---|
| `preflight.py` | `69578f65…` |
| `test_preflight.py` | `8da69361…` |
| `protocol.json` | `b0a4634b…`（DRAFT） |
| `inventory.json` | `ce5a1030…` |
| `metadata_preflight.json` | `0713ddb9…` |
| `verification_receipt.json` | `ef7669c0…`（captured run；README 后续仅文档修正） |
| 当前 `README.zh-CN.md` | `cb34600e…` |

本技术审查不冻结 protocol，也不替代 Parent 后续统一修订与 frozen-protocol closing run。
