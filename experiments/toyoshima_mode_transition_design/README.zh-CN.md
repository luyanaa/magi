# Toyoshima mode-transition design — metadata entry (FROZEN)

本目录是一个 mode-transition 研究设计的 metadata 实现与 preflight 入口。
当前状态为 **FROZEN（metadata-only）**：独立审查后的机械冻结已完成。
study / design 不宣称科学完成，也不宣称模型效果、效应或科学验收。

## 状态

| 项 | 状态 |
|---|---|
| study / design | FROZEN（metadata-only）；无科学完成或 effect claim |
| DESIGN / protocol | FROZEN，入口见下 |
| `inventory`（Stage A） | 已实现并实跑，PASS 19 checks → `inventory.json` |
| `validate`（Stage B metadata preflight） | 已实现并实跑，PASS 24 checks → `metadata_preflight.json` |
| 最终捕获 run | 15 synthetic tests + 24 metadata checks → `verification_receipt.json` |
| freeze ledger | `freeze_manifest.json`（不含自 hash） |
| 科学拟合 / 概率模型性能 | 未运行 |

## 入口

- 设计：[DESIGN.zh-CN.md](DESIGN.zh-CN.md)、[protocol.json](protocol.json)
- 产物：[inventory.json](inventory.json)、[metadata_preflight.json](metadata_preflight.json)、[verification_receipt.json](verification_receipt.json)、[freeze_manifest.json](freeze_manifest.json)
- 审查：
  [review/METADATA_REVIEW.zh-CN.md](review/METADATA_REVIEW.zh-CN.md) /
  [review/metadata_review.json](review/metadata_review.json)；
  [review/SCIENTIFIC_REVIEW.zh-CN.md](review/SCIENTIFIC_REVIEW.zh-CN.md) /
  [review/scientific_review.json](review/scientific_review.json)
- 实现：[preflight.py](preflight.py)、[test_preflight.py](test_preflight.py)

两个 review pair 保留为历史 DRAFT 审查记录及其窄 read/follow-up 范围，不重写
其 scope，也不代表一次新的全 FROZEN 复审。

## 当前范围

只存在 metadata 实现与 preflight：标签/cohort 清点、canonical 帧几何、
固定 panel/support、same-AN outer source 与嵌套 cross-fit rosters、固定
target-row weights，以及 SHA-256 pin 检查。最终捕获 run 记录 15 个
synthetic tests 与 24 个 metadata checks；科学拟合、预测或概率模型性能
均未运行。

现有 processed ratio 是未来预期的输入；本 scope 不需要 raw YFP/CFP 或
新采集。本阶段仍未读取 response payload：`.npy` 只访问 header 与文件
长度，signal payload SHA 保持 declared-carried-not-recomputed。

## 历史命令与结果

仓库根目录下（create-only，默认拒绝覆写；`--overwrite` 需显式使用）：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B \
  experiments/toyoshima_mode_transition_design/preflight.py inventory

PYTHONDONTWRITEBYTECODE=1 python3 -B \
  experiments/toyoshima_mode_transition_design/preflight.py validate
```

- `inventory` → `inventory.json`，PASS 19 checks。
- `validate` → `metadata_preflight.json`，PASS 24 checks。
- 最终捕获结果：panel `[RIMR, RMED]`；19 supported records、1,176
  registered target rows、17 animals、19 animal×AN units；record 24 保留
  60 windows / 54 potential opportunities，但 registered target rows 为 0
  （unsupported）；AN0/AN1 outer donors 10/7；min cross-fit donor 5。
- 这些是技术 metadata 结果，不是科学或 effect 验收。

## 冻结后复验

冻结后用 frozen `inventory.json` 作为输入，把新的验证写到新路径，例如：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B \
  experiments/toyoshima_mode_transition_design/preflight.py validate \
  --inventory experiments/toyoshima_mode_transition_design/inventory.json \
  --output experiments/toyoshima_mode_transition_design/metadata_preflight.rerun.json
```

不要覆写 `metadata_preflight.json`，也不要用新时间戳的 inventory 替换
frozen `inventory.json` 再声称是同一 protocol。最终 frozen verification 已
pin 当时的 README、code、protocol 与 receipt；仅修改本 README 不需要重跑
CLI 或 tests。

## 测试

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
  experiments.toyoshima_mode_transition_design.test_preflight -v
```

15 个 synthetic consumer tests（最终捕获 run 为 OK）：panel marginal vs
joint、partial panel unsupported、fractional boundary floor、窗口相邻与
current/future 隔离、每 record 单份 geometry、same-AN source 与 physical
animal 全 records/AN 排除、双 AN 交叉验证、outer/inner CF 不返流、缺 AN
unit 时 primary weights 为 `None`、source/target weight 层级与 row weight、
缺 pin 时 SHA 检查失败而非空通过，以及 `.npy` v1/v2 header 边界与
malformed/truncated 拒绝。真实样本固定 counts 不作永久测试 pin；
`validate` 是这些 metadata 的实跑证据。
