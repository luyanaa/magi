# RUN CARD — 连续 RIMR/RMED 模式转移密度（执行侧）

_状态（2026-11-03）：Stage A 已完成；Gate 1 已通过独立数值/管线审查并获执行放行。full LOAO 已完成（2026-11-03T10:17Z，exit 0）；Gate 2 独立结果复算已通过技术审查（review/PHASE_B_REVIEW.zh-CN.md、review/phase_b_review.json）。技术通过不等于科学 PASS。窗口/行状态 `observed` 仅表示输入可用，不等于 density 评分；`scored` 只保留给成功的密度 log score。_

## 0. 权威与只读边界

- 冻结设计：`experiments/toyoshima_mode_transition_design/`，protocol SHA-256 `68375a5cdb915399c7b609a0732fcd680a105783549a3ca76a7989ecd3a46c49`，design SHA-256 `e3e4bcb9cabfcefa04f32a8bd64b5065d9e75d239e94d4b79fa1cc8ce1e3a5ff`。
- 冻结内容一律只读：不写 `protocol.json` / `DESIGN.zh-CN.md` / `preflight.py` / `inventory.json` / `metadata_preflight.json` / `verification_receipt.json` / `review/`。
- 观测/面板/几何/roster/权重规则全部复用 frozen `preflight.py` 的 pure functions（本目录以 `exec(compile(...))` 载入源码，不产生 `__pycache__`）。
- 输入仅限 `source_plan.records[].signal.path` 指向的已处理 `calcium/{sample_id}.npy` 与 `calcium_ids/{sample_id}.txt`；不打开 raw movie / YFP / CFP；不做新采集；不联网、不安装。
- 任何响应解释或特征提取前，必须对 20 个完整 `.npy` 文件字节（header+array data）计算 SHA-256 并对照 `source_plan.records[].signal.sha256`；本管线的 `extract_states` 未获 `inputs_verified=True` 会直接拒绝 `np.load`。
- 历史 metadata 的 “signal not read / np_load not called” 记录保持原样，本目录 receipt 另记实际 full-file hash。

## 1. 环境（实测）

| 项目 | 值 |
|---|---|
| 主机 | Darwin arm64 |
| Python | `.venv/bin/python` 3.11.17 |
| NumPy / SciPy | 2.4.6 / 1.17.1 |
| 逻辑核 | 6（未观测到 cgroup 约束；affinity 未知、无 psutil；effective 估计 6，但不保证不存在其它限制） |
| 内存 | host total 8 GiB；available 未知（不做 allocation probe）；无 cgroup cap |
| 磁盘 | ~15.6 GiB free，可写 |
| 加速器 | 未探测（`--skip-accelerators`），runtime usability 未知 |

执行约束：`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=VECLIB_MAXIMUM_THREADS=NUMEXPR_NUM_THREADS=1`；进程数上限 2（不把 8 GiB 全视为可用）。所有命令追加 `PYTHONDONTWRITEBYTECODE=1`（Python 侧另有 `-B` / `sys.dont_write_bytecode`）。

## 2. 阶段命令

```bash
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=.venv/bin/python

$PY -B experiments/toyoshima_mode_transition_round/runner.py design
$PY -B experiments/toyoshima_mode_transition_round/runner.py inputs
$PY -B experiments/toyoshima_mode_transition_round/runner.py extract
$PY -B experiments/toyoshima_mode_transition_round/runner.py jobs
# 仅当调用方已实际获得 gate 1 放行时（显式声明）：
$PY -B experiments/toyoshima_mode_transition_round/runner.py fit --gate1
```

`--gate1` 是调用方对“已获 Gate 1 独立审查与执行放行”的显式声明；代码只做 `if not args.gate1: raise`，不读取或推断外部审查状态。不带该 flag 的实际行为是拒绝并退出（exit 2），不产生结果。

产物（全部 create-only，重跑需显式 `--overwrite`，只覆盖本目录自身产物）：

| 命令 | 产物 |
|---|---|
| `design` | `receipts/design_verification.json`（12 个 manifest 文件 + 4 个 metadata pin） |
| `inputs` | `receipts/input_receipt.json`（20 signal + 20 label full-file SHA） |
| `extract` | `cache/features.npz`、`receipts/extraction_receipt.json` |
| `jobs` | `receipts/fit_plan.json`（83 inner pools + 19 outer pools，2962 jobs，keys SHA） |
| `fit --gate1` | `results.json`、`receipts/fit_receipt.json`、`cache/fits/**` |

## 3. Stage A 验收（已完成）

- 冻结 manifest：12/12 文件 hash 匹配；4/4 metadata pin 匹配；protocol/design 固定 SHA 匹配。manifest 自身的 completion/closure 元数据可被外部 owner 更新：每次执行以当时读取的 manifest 字节计算 SHA 并记入 `design_verification.json`；只要 12 个 artifact pins、protocol SHA 与 scientific-core 比较不变即接受。旧 receipt 保留其当时版本事实，不回写。
- 输入：20/20 `.npy` full-file SHA 匹配（合计 31,706,560 bytes）；20/20 label SHA + 行数/唯一性匹配。
- 几何：19 个 panel-supported records；1290 states；1176 target rows；row status 全 `observed`（输入窗口可用，尚未 density-score）；record 24 `unsupported_joint_panel_missing_RIMR`（不建 Z、不生成行）。
- 权重：`target_aggregation_weights` complete，`sum_target_row_weight ≈ 1`，1176 行；roster 19 units。
- 永久测试与端到端 synthetic numeric smoke 的实际 argv/stdout/stderr/exit/UTC、当时 4 个 numeric code SHA 与测试 SHA、实际 collected count 均保存在 `receipts/phase_a_verification.json`；以该 receipt 为准，不在文档手写过期计数。smoke 覆盖 inner CV 选择 + outer fit + 聚合，要求 JSON 无 NaN/Inf 且 cache 序列化回读一致。

## 4. 独立审查 Gate

| Gate | 内容 | 当前 |
|---|---|---|
| Gate 1 | 独立数值/管线审查 numeric/core recipe 与 pipeline smoke：几何/前缀因果、source-only scaler、K=2 shrinkage-EM 与条件密度、P 的 `shift=g+rho*d` 单次回译、G cross-fit、权重与失败 ledger | **PASSED（独立审查无剩余 material；core/math 与 pipeline batch 均关闭）** |
| Gate 2 | 独立结果复算：结果可复算、source 边界（无 target 泄漏、无跨 AN、无 record 24 稀释）、fixed weights/1,176 支持、解释边界 | **PASSED（技术复算；无 material/blocked findings）** |
| 执行放行 | 独立 Gate 1 审查通过后由研究负责人放行 | **已放行 full LOAO** |

Gate 1 已通过且执行放行已获得；当前允许执行真实 full LOAO 与 held-target 评分。真实 run 产物是 Gate 2 的 replay 对象；Gate 2 完成前不发布任何经审查的科学结论。两个独立 review（Gate 1 方法/管线、Gate 2 结果）均保留。本卡是对已冻结设计的执行，不是新 cohort preregistration；不修改任何旧 metadata 的 not-read/未执行 flags。

## 5. 拟合与缓存契约

- 真值规模：83 个唯一 two-held-out pools（AN0 C(11,2)=55，AN1 C(8,2)=28），每 pool 35 个 grid cell（5 Mb + 5 Mt + 25 P）= 2905 次 inner fit；19 个 outer pool × 3 个选中模型 = 57 次 outer fit。
- 每 pool：G 在 pool 全体动物上拟合一次（供 validation 特征）；每个 training animal 的 `g,d` 来自 **剔除该动物全部 records** 的 `G^{-a}`；source 权重 `1/(D_s·R_a·T_r)`；Mb/Mt 共用同一 source-only target scaler；P 使用独立残差 scaler。
- Cache key = `SHA256(kind, AN, sorted pool animals, exact ordered source-record tuple, model, rho, eta, input_identity, code_identity(data.py/runner.py/background.py/density.py))`；record tuple 的顺序就是真实训练顺序（frozen cohort 顺序），不是排序后的集合。input_identity 覆盖全 cohort 文件 checksum 仅作 invalidation token；这些 checksum 不进入 features、RNG、拟合或选择。序列化使用 core 的 `to_json_dict()` / `from_json_dict()`，不复制内部参数构造。
- 失败 cell 以 `status` + `context` + `params=null` 原样留存，选择时按 `+inf` 处理；不丢 cell、不改 grid、不加 fallback。
- `--workers` 当前未启用；若启用，进程数 ≤2，每个进程 native threads=1。

## 6. 聚合与报告规则（不可重归一化）

- 主分数 `NLL_2 = -log q(Y|X)/2`（raw 坐标），只在 17 animals / 19 units / 19 records / 1176 行全部成对可评分时给出 `delta_mode`；任一技术缺行 → `unavailable_full_support`，另报 exploratory paired 均值时必须标明变化后的 support/权重/分母。
- 行状态分层：`prefix_status` 只由窗口 `0..j` 决定，`target_status` 只由未来标签窗 `j+1` 决定。未来标签缺失使该行分数 unavailable，但不改变同 origin 的 `X/g/forecast`，也不删除行。更晚窗口的 prefix 失败只使实际消费它的 origin 失效（`_block` 返回 valid indices + `invalid_rows[].reason`），不会反向删除仍可预测的较早 origin；这些行在结果里保持 NA。source 训练/validation 必须所有预定 row 的 prefix+target 都可用，否则该 fit/candidate 显式失败，不在 subset 上悄悄拟合或改权重。
- Coverage 指标未构造（未评分/未计算 interval）保持 NA，不当 0 也不当 1；任何 registered indicator 缺失或未知 → 该 density 的 full-support coverage unavailable，不影响已有效的 primary NLPD。
- 只捕获预期的 `BackgroundError` / `DensityError` / `LinAlgError` / `FloatingPointError`；程序或契约 bug（TypeError/AttributeError 等）直接抛出，不伪装成科学失败 cell。
- target 行权重固定 `1/(17·U_a·R_u·T_r)`；动物等权；缺记录不重分配。record 24 在定义 `U/R/T` 前排除；record 23 的权重不被稀释。
- 次要：`P−Mb`、`Mt−P`（各自 paired support）、`ΔMSE_2`、六相位 NLL、每 channel central-50/90 coverage（同一固定权重 pooled）。
- coverage 输出不只有 pooled 值：每个 model × channel × 50/90 还报告 `by_animal` / `by_unit` 的 `required_count`、`valid_count`、`covered_count`、`missing_count` 与逐行 `missing_rows[].reason`；未构造指标保持 NA，绝不按 bool/0 处理。
- `results.json` 的 `record_ledger` 覆盖全部 20 个 record slots：`panel_status`、`U_a`、`R_u`、`T_r`、`target_row_weight` 与其分母乘积、`prediction_rows`、缺失 `missing_reason`；record 24 的 unsupported 与 record 23 的真实 `R_u=1` 权重可直接核对，不由总数反推。
- `results.json` 的 `selected_models` 逐 unit × model 给出 outer `cache_key`、`cache_file`、AN、source pool animals/records、选中的 `rho`/`eta`；`linked_receipts` 给出 design/input/extraction/fit_plan receipt 的路径与 SHA，Gate 2 可按 key 直接找到 `cache/fits/**` 的 JSON model，不需要 glob 排序猜测。
- 不做 p 值/CI/bootstrap/permutation/等效性/效果阈值/全局 PASS；不因 P 失败缩 primary；不删有限极差分数。

## 7. 实际执行记录（Gate 1 放行后）

```bash
REPO="/Users/yanlu/Library/CloudStorage/GoogleDrive-arkw.hideki@gmail.com/マイドライブ/brain_moe_pinn"
"$REPO/.venv/bin/python" -B "$REPO/experiments/toyoshima_mode_transition_round/runner.py" fit --gate1
# cwd: $REPO
```

- 2026-11-03T10:03:57Z → 10:17:07Z，exit 0，789.401 s；单进程 + 各 native threads=1；运行前后 4 个计算文件与 frozen protocol/design/manifest hash 未变。
- 完整 argv/env/UTC/exit/log hash 见 `receipts/full_fit_execution.json`；stdout/stderr 见 `receipts/fit_run.{stdout,stderr}.log`；统计见 `receipts/report_stats.json`；模型与结果见 `results.json` + `cache/fits/`。
- 完成数：2,905 inner + 57 selected outer unit-family fits 全部 `ok`；57 个模型集合产出三个 family 各 1,176 行（共 3,528 row-model predictions）；`record 24` unsupported、`record 23` 保留（权重与分母见 `record_ledger`）。Gate 2 技术复算通过；不宣布科学 PASS 或统计显著性。

## 8. 复查入口

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest experiments.toyoshima_mode_transition_round.test_pipeline
.venv/bin/python -B -c "from experiments.toyoshima_mode_transition_round import data; data.verify_frozen_design()"
```

`data.verify_frozen_design()` 会重新核对冻结 manifest、protocol/design SHA 与 4 个 metadata pin；`verify_inputs()` 会重新核对 20 个 signal/label full-file hash。二者失败即停止，不做任何“修复”。
