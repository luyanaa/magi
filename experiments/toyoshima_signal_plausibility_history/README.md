# toyoshima_signal_plausibility_history

**当前状态（2026-11-02 来源恢复后）：40 个源文件全部 pin 通过（20 signal + 20 labels；20 records，65 present / 15 missing literal 标签槽）；20 张真实图、`figures/figure_manifest.json`、根目录 `gallery.md` 与 `receipts/trace_summary.csv` 均已生成；独立 loss-blind 审阅记录在 [`review/VISUAL_REVIEW.zh-CN.md`](review/VISUAL_REVIEW.zh-CN.md)。**

**当前结果入口：[`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)（结论先行；本 README 只作文档与复现入口）。**

`CARD.zh-CN.md`、`CONDITIONAL_RESULTS.zh-CN.md` 与 `conditional_results.json` 仍是来源访问阻断时期的历史快照：其中的 `NOT_VERIFIED` 类字段描述的是当时状态，不是当前状态；这些文件的内容与时间戳均未改动。评分口径也未重挑：posthoc / 原评分 62 + 14 `unsupported_target_unit`、17 只 animal 的说明原样保留；本轮没有 new fit、没有新增 mask、没有重算或改写任何 loss。

## 目录

| 路径 | 内容 |
|---|---|
| `RESULTS.zh-CN.md` | 当前综合结果（结论先行：来源恢复、真实信号审阅边界、历史 conditional 数值与证据入口） |
| `CARD.zh-CN.md` | 冻结的输入、图规格、读取/变换清单、汇总口径与算术控制（历史文件，未改） |
| `CONDITIONAL_RESULTS.zh-CN.md` | conditional 整体收益的人读报告（来源阻断时期快照） |
| `conditional_results.json` | conditional 机器读结果（同上；唯一 loss 输入 = support_stability/results.json） |
| `gallery.md` | 20 张真实图的图册；表格链接指向 `figures/record*.png`，图注给出每图 sha256 |
| `figures/` | 20 张真实 PNG（1000×880）+ `figure_manifest.json`（逐图 sha256、尺寸、present/missing） |
| `review/VISUAL_REVIEW.zh-CN.md` | 独立 loss-blind 审阅记录；审阅结论以其自身文件为准 |
| `receipts/input_manifest.json` | 历史 manifest：来源阻断期 40 次 `Errno 60` 的实际错误（不可覆盖） |
| `receipts/input_manifest_recovered.json` | 恢复后 40 文件 pin 复核：20 records、65 present / 15 missing |
| `receipts/recovery_probe*.json` | 恢复过程证据：record 1 有界 probe、逐文件失败定位、只读文件状态、误启动 bulk 的中断日志 |
| `receipts/recovery_preflight_run.json` | B：一次受控 preflight 实际运行（exit 0，40 项逐项核对） |
| `receipts/recovery_render_run.json` | C：canonical 首次真实绘图（renderer `76ea…`）与 20/20 输出核对 |
| `receipts/recovery_reproduction_run.json` | 覆盖保护 gap 的 before/after 受控实验 + 20/20 字节复现（当前 renderer `2f0…` 时代） |
| `receipts/renderer_path_fix.json` | renderer 元数据路径根修复（before `2f0…` / after `0653…`）：relative 20 ID 全量复现与 study 外绝对路径单 record 验证 |
| `receipts/doc_repro_run.json` | 早期 README 图像 block 的执行记录（含首次相对路径失败与当时的修正后 20/20；历史证据） |
| `receipts/readme_repro_run.json` | 当前 README 图像 block 的原样执行记录（relative 临时目录，20/20 SHA 与尺寸、非零失败闸门） |
| `receipts/trace_summary.csv` | 80 行（65 present / 15 missing）逐 record × neuron 统计 |
| `receipts/data_unavailability.json` | 不可用判定、逐候选 archive 的否决理由、环境状态（历史） |
| `receipts/conditional_selfcheck.json` | A/B/C 手工算术控制（11/11，历史） |
| `receipts/conditional_run_receipt.json` | conditional 正式运行与复现的命令/env/exit/stdout、各 SHA（exit 1 是修正前的真实历史） |
| `receipts/cli_path_fix.json` | `--out` 打印限制的单行修正：before/after code SHA、精确 patch、修正后 exit 0 的外部路径实跑与 payload 全等证明 |
| `receipts/conditional_reference_comparison.json` | 与独立 driver 的逐项对账（PASS） |
| `receipts/smoke/` | renderer 的 v1 synthetic 证明（历史，保留） |
| `receipts/smoke_v2/` | renderer 的 v2 synthetic 证明（历史，保留） |
| `scripts/preflight_read.py` | 40 文件 sha/shape/label 一对一预检；`--out` 指定新 manifest；目标已存在即拒绝写入 |
| `scripts/make_traces.py` | 真实绘图；真实 run 的目标 PNG 已存在即拒绝（exit 3） |
| `scripts/produce_conditional.py` | 标准库 conditional producer（未改） |
| `scripts/compare_conditional.py` | 与独立 driver 的数值对账（未改） |
| `audit/conditional_reference_results.json` | 独立 driver 的 stdout 存档（未改） |

## 复现

正式真实证据（canonical `figures/`、`figure_manifest.json`、`gallery.md`、`trace_summary.csv` 以及正式 receipts）默认拒绝覆盖，也**不要**用 `--force` 覆盖既有证据；synthetic smoke 是 renderer 的技术证明，不是生物信号证据，其历史版本仍保留、不覆盖，新 smoke 另建目录。real outputs 的代码防覆盖保证与这份保留政策是两件事。复现写入新的临时目录，而不是 canonical 路径。

### 图像（20 张真实图）

真实 run 一律拒绝覆盖：full run 会检查 `figures/figure_manifest.json`、`gallery.md`、`receipts/trace_summary.csv`，而任何 real run（full / `--sample-ids` / `--limit`）都会检查本次要写的每个 PNG 是否已存在。因此这里用 `--sample-ids` 显式列出原 20 个 ID：既保证仍是全部 20 条 record，又不会写 canonical 的 manifest/gallery/summary；输出目录用 study 内的新临时目录。

`--out-dir` 支持通用路径：relative（按执行目录解析）、study 内绝对路径或 study 外绝对路径均可；renderer 在元数据里用相对 study 的路径记录图（`os.path.relpath`），不再要求输出目录位于 study 内。下面的 block 特意使用 study `receipts/` 下的**相对**临时目录，以直接覆盖这一路径修复；它从仓库根目录执行，`set -euo pipefail` 保证失败中止，SHA/尺寸比对在出现任一不匹配时以非零状态退出。

```bash
set -euo pipefail
TMP=$(mktemp -d experiments/toyoshima_signal_plausibility_history/receipts/readme_repro.XXXXXX)
echo "tmp_out=$TMP"
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    .venv/bin/python -B -m experiments.toyoshima_signal_plausibility_history.scripts.make_traces \
    --manifest experiments/toyoshima_signal_plausibility_history/receipts/input_manifest_recovered.json \
    --sample-ids 1 2 4 5 6 7 9 10 11 12 13 14 15 17 18 19 20 22 23 24 \
    --out-dir "$TMP"
env PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B - "$TMP" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path('experiments/toyoshima_signal_plausibility_history')
tmp = pathlib.Path(sys.argv[1])
figs = json.loads((root / 'figures' / 'figure_manifest.json').read_text())['figures']
match = dims_ok = 0
bad = []
for f in figs:
    p = tmp / pathlib.Path(f['figure']).name
    if not p.is_file():
        bad.append(f['sample_id'] + ':missing')
        continue
    if hashlib.sha256(p.read_bytes()).hexdigest() == f['sha256']:
        match += 1
    else:
        bad.append(f['sample_id'] + ':sha')
    with open(p, 'rb') as fh:
        head = fh.read(24)
    if int.from_bytes(head[16:20], 'big') == f['pixel_width'] and int.from_bytes(head[20:24], 'big') == f['pixel_height']:
        dims_ok += 1
    else:
        bad.append(f['sample_id'] + ':dims')
print(f'sha_matches={match}/{len(figs)} dims={dims_ok}/{len(figs)}')
if bad or len(figs) != 20 or match != len(figs):
    print('bad:', bad[:5])
    sys.exit(1)
PY
rm -rf "$TMP"
```

该 block 已于 2026-11-02 从仓库根目录原样执行（relative 临时目录）：renderer exit 0，`sha_matches=20/20 dims=20/20`，与 canonical `figure_manifest.json` 逐一相同，随后仅删除本次临时目录。执行记录见 `receipts/readme_repro_run.json`；路径修复的双路径验证（relative 20 ID 全量 + study 外绝对路径单 record）见 `receipts/renderer_path_fix.json`。早期失败证据保留在 `receipts/doc_repro_run.json`：那次的 shell 因缺少 `set -e` 在 renderer 已失败后仍返回 0，不能当作 renderer 成功。

### 统计（conditional）

```bash
TMP=$(mktemp -d)
env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    .venv/bin/python -B -m experiments.toyoshima_signal_plausibility_history.scripts.produce_conditional \
    --out "$TMP/conditional_repro.json"
```

与 canonical 对账（忽略 `created_utc`、`run`、`code.sha256` 三个必然的 provenance 字段）：

```bash
env PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B - "$TMP/conditional_repro.json" <<'EOF'
import json, sys
a = json.load(open('experiments/toyoshima_signal_plausibility_history/conditional_results.json'))
b = json.load(open(sys.argv[1]))
for d in (a, b):
    d.pop('created_utc', None); d.pop('run', None); d.get('code', {}).pop('sha256', None)
print('payload_equal:', a == b)
EOF
rm -rf "$TMP"
```

需注意：canonical `conditional_results.json` 是历史快照，其中的 `code.sha256` 绑定当时的 producer 版本；这个对账忽略该字段，不代表当前磁盘脚本与历史代码相同。

A/B/C 手工控制的结果已固化在 `receipts/conditional_selfcheck.json`（11/11）。该文件同样是 create-only，重跑会拒绝覆盖，属于历史证据，不是日常复现步骤；不要为了重跑而 `--force`。

`--out` 支持仓库内外任意路径。曾有一版最终打印写作 `out.relative_to(REPO_ROOT)`，指向仓库外会在结果写完后 exit 1；该单行限制已修正（`receipts/cli_path_fix.json`，含 before/after SHA 与反向可还原说明）。`receipts/conditional_run_receipt.json` 里记录的 exit 1 是修正前的真实历史，未倒改。

### 来源与代码 pin 绑定

| 绑定 | SHA | 证据 |
|---|---|---|
| `scripts/preflight_read.py`（当前） | `39af2568c8439a7bddc816bb085e0b243261a646b1f05e9947c051df05b5454a` | `receipts/recovery_preflight_run.json`（B） |
| `scripts/make_traces.py`（canonical 首次 render） | `76ea5bc22fde6422a6a2026ae7de304e62cf63ddd8c606cdf3ac1e4ffa8ac47f` | `receipts/recovery_render_run.json`（C） |
| `scripts/make_traces.py`（保护作用域修正后、pathfix 前） | `2f0f6eb91658ffdccc81d5b02401521ee8e9b793bd871af5e7b31da3a5d48957` | `receipts/recovery_reproduction_run.json` |
| `scripts/make_traces.py`（当前，含路径元数据修复） | `065308f5fe412c27d0ba8a8e2ef8d57ce617058191df3ad452c54b291dbf39fd` | `receipts/renderer_path_fix.json` |

这些绑定不重写旧的 code pin；`receipts/input_manifest.json`、`receipts/conditional_run_receipt.json`、`CARD.zh-CN.md` 等历史文件保持原样。`2f0…` 相对 `76ea…` 只改真实输出的覆盖保护作用域；当前 `0653…` 相对 `2f0…` 只把图元数据路径改成通用相对表示，绘图与统计路径不变——pathfix 运行产物 20/20 与 canonical 图字节相同。

### 输出保护

- `preflight_read.py --out`：目标已存在时 exit 2，且不会写入（早期检查 + 独占创建）；默认路径的旧 manifest 也因 create-only 无法被覆写。
- `make_traces.py`：full / `--sample-ids` / `--limit` 等任何 real run，只要本次要写的某个 PNG 已存在就 exit 3，不写；只有 full run 额外检查 `figure_manifest.json`、`gallery.md`、`trace_summary.csv`。
- `--out-dir` 现支持 relative、study 内绝对与 study 外绝对路径（`receipts/renderer_path_fix.json`）；保护规则不因路径放宽——目标 PNG 已存在时仍 exit 3。
- 本次受控实验中，修正前的 guard 只在 full real 模式检查目标，subset/limit real run 未受保护、能够覆盖已存在的 PNG（own sentinel 复现，before 证据见 `receipts/recovery_reproduction_run.json` 的 `guard_gap_before_fix`）；修正后同一 sentinel 场景 exit 3 且字节不变。数值、图像与 canonical 产物均未因此改变。

## Renderer 表面修正（不涉及统计或预处理）

- v1（`receipts/smoke/`）保留为历史证明。
- v2（`receipts/smoke_v2/`）只改呈现：每个子图标题直接写出 literal 神经元名（ASEL / ASER / BAGL / BAGR），缺标签子图标题带 `— label missing`；synthetic 运行时图首显式打出 `SYNTHETIC renderer smoke — not biological data`。真实数据图不带该横幅。
- 真实 20 图按同一 v2 规格生成：6000 个存储采样点全画、literal 名称、每面板独立 y 轴（该行有限值 min/max 再留 4% span）、缺失标签为灰色说明面板且不补 0。
- 该改动不改变 y 轴定义（stored scaled YC2.60 ratio）、不改变 missing 面板语义、不改变任何统计口径；Card 与既有 receipt 未改动。

## 口径注意：coverage 缺口不等于"所有 record 都没有该标签"

报告第 3 节列出的"unit 未评分"沿用旧 study 的评分域（62 scored / 14 `unsupported_target_unit`），不是本轮按标签重新判定。unit 未评分与 record 是否带 literal 标签是两个层面的记录，不是同一个判定：同一 animal 的一条 record 带该标签，该 unit 在冻结评分域里仍可能是 unsupported；这不推断上游评分策略的原因。例如 record 23 的 ASER 在标签文件第 11 行记为 present（见 `source_plan.json` 的 `literal_primary_rows`），record 24 的 ASER 是 `missing_label`，而 `animal=23|AN=0|neuron=ASER` 在旧 loss 源里仍是 unsupported_target_unit；record 级的标签存在与 unit 级的 frozen unsupported 状态可以并存。因此"9 只动物未达各自 expected coverage"不能统一解释成 literal 标签缺失，62/14 与所有权重也不因此改变。

## 范围与未做

- 本轮只做来源恢复、真实绘图与输出保护修正；不重算或改写任何历史 loss，不新增 fit、mask、测试框架或依赖。
- 未读取、也未修改 Drive / 离线（Always offline）/ 账户 / 同步设置；本目录只记录文件可读性与 pin 状态（`receipts/recovery_probe_file_state.json` 的 `dataless` 观测属于文件状态，不是对客户端设置的推断）。
- canonical `figures/`、`figure_manifest.json`、`gallery.md`、`trace_summary.csv` 是当前交付物；复现输出只写入临时目录并在核对后删除。
