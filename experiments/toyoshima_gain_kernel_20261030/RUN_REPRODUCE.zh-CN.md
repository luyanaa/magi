# 复现、证据绑定与执行时间线

本文件说明封存计算如何重放、当前哈希绑定、历史技术重启及已知派生汇总缺陷。科学解释与主要效应量见 `RESULTS.zh-CN.md`。本文件不提供假说自动判定、科学全局通过、因果或机制结论。

> 本轮计算复现与独立数值审计均使用同一封存数据。重放/数值一致性不是独立动物队列、独立实验室复现或独立人类作者批准。

---

## 1. 当前封存产物与绑定

| 产物 | 字节 | SHA-256 |
|---|---:|---|
| `evidence_v2.tar` | 753,070,080 | `9b77fbc23e6a22290a3d0981ac52f09d96ba68ec4f0d265b77482e38cef7a031` |
| `run_manifest.json`（外部成员索引 138 项） | 24,092 | `47f0179298712d720419de9178f673c3ba8a01190faa01e1395b14a098d07be7` |
| `freeze_manifest_v2.json` | 3,496 | `b6e3fb8cee43c1ad0d021b34ec977b682380caac4e33fa3e25a77f6f284d4e1d` |
| `inputs_v2.tar` | 87,572,480 | `3fe4cfa598ce4131b2a2b31d19a21b571bd5628c068812444b66dd07209c56d0` |
| `input_archive_manifest_v2.json` | 12,066 | `22854ed2581f11521dae4423a9589b4c8bfe3387f93ceba1092abb6881ff605e` |
| `gain_experiment.py`（执行码） | — | `b4ddefeedf3c0e39c5cb262d95ca29f764190d9b00d720cf168bc49231dd5dda` |
| `pure_core.py` | 6,641 | `545efd88c30db27d0b35112b6d1011292c33dcdc437b4d271e358e8a1278cef3` |
| `protocol.json` | 30,217 | `94a4d0cd8419432ea6fa670ab899083991cd2a540f51ea3b46ea80716ea289ce` |

从封存归档按成员字节抽取并与 `run_manifest.json` 成员索引双向核对的报告文件：

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `reports/results.json` | 11,688,603 | `95b3267f073c278d79db6f0db45a0e0c512105756d75b7e2442a44dcf1f0bacd` |
| `reports/case_index.json` | 18,401 | `b04167207b28c2a6ac36ed1a80b5ffa1649d6aed0027ae448221d131dd42ec5b` |
| `reports/animal_level_summary_by_anesthesia.json` | — | `20e698d7eb028d104f6c8aedf150ca249ec6641047fde062852841c126c43491` |

封存证据为 44 个计算案例：`primary20` 20 案、`row_clock_all24_far_only` 24 案；计数不是 44 只动物。两个分析集的适用边界见 `RESULTS.zh-CN.md`。

---

## 2. 在当前已封存根目录重放

### 2.1 可执行的只读重放/派生后处理步骤

以下是针对现有根目录的命令记录；不要重复拟合。`prepare-inputs`、`preflight` 与 `freeze` 在产物已存在的根目录会拒绝执行。

```bash
cd <repo>/experiments/toyoshima_gain_kernel_20261030
PY=<repo>/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

# 1) 对封存 evidence 做无重拟合 replay；已执行 44/44 案，实测 maximum_prediction_difference = 0.0
$PY gain_experiment.py recompute --evidence evidence_v2.tar

# 2) 在隔离 portable_replay 副本内重放；已执行，44/44，预期同样为 0.0
(cd portable_replay && $PY gain_experiment.py recompute --evidence evidence_v2.tar)

# 3) 只读 reports/results.json，生成/校验派生的分层汇总
$PY reports/derived_stratified_summary.py
$PY -c "import json;d=json.load(open('reports/stratified_validation.json'));print(d['status'],d['cell_count'])"
```

现有根目录的历史全建链不可重复执行：

```text
prepare-inputs -> preflight -> freeze -> audit-design -> smoke -> run -> recompute -> portable
```

该链只作为 `history/attempt_*/` 中的历史记录。当前根目录已封存且产物不可变；`prepare-inputs` / `preflight` / `freeze` 不是当前重放步骤。

### 2.2 Freeze 哈希守卫范围

- `audit-design`、`smoke`、`run`、`recompute`、`portable` 入口调用 `verify_protocol_and_freeze()`，校验 protocol、implementation、pure_core、runtime descriptor、input archive、archive index、metadata、prefit audit、prefit repair record 与 superseded freeze 的哈希绑定。
- `prepare-inputs`、`preflight`、`freeze` 本身不调用该 freeze 校验；`preflight` 以 `allow_unfrozen=True` 读取协议，属于冻结前准备。
- 因此准确说法是“拟合与重放入口受 freeze 哈希守卫”，不是“每条命令都校验”。

---

## 3. 已完成的计算重放与数值复核

### 3.1 封存回放

- 主 evidence replay：44/44 案，`maximum_prediction_difference = 0.0`，状态 `recomputed_without_refitting`。
- `portable_replay/` 内独立路径回放：退出码 0，44/44 案，`maximum_prediction_difference = 0.0`，不依赖原始目录树。
- attempt D、attempt E 与当前根目录的完整 evidence archive 字节一致，SHA-256 均为 `9b77fbc2…`。R7/R8 是只影响 portable 打包/文件清单的修订，不改变 sealed 计算结果；这不是独立科学重复。
- 当前 freeze 下完整 smoke `smoke_final_evidence.tar` 有 3 案并保存指标，状态 COMPLETE、recompute 差 0；SHA-256 `523861170fd131093d94ac053cf5cc4cbb5182481a161ee00eb91e286095b922`，manifest SHA-256 `4261e86a8e23814e7645e6d30fbf1c9a5c1fc0a59f94fc53d92a4c4cb49ca921`。

### 3.2 独立数值审计

独立脚本 `independent/real_data_audit.py` SHA-256 `5a5fbd0893ffeb6c57dd5c0664ad46b71cab0d6134250780ab048954f72ea3eb`；实测回执 `independent/real_data_audit.json` SHA-256 `f9f14a3fb32f6971c3ccc50f6b38ca8b917ded19d62ce55be1bd55fe1f8014db`。复核使用独立实现从同一封存数据重建数值，不重跑主模型或改写协议。

- 覆盖 44/44 案、7 个预选神经元级案例、21 次 raw-source weighted augmented least-squares 源拟合、153 个预测块；最终 0 failures。
- truth、前缀 mean/scale、次任务数组最大差 0；17 个公共特征最大差 `4.44e-16`。
- 逐通道 MSE/MAE 最大差 `8.73e-11`；源拟合参数 `3.40e-12`；目标校准参数 `9.22e-12`；预测 `4.75e-12`；缓存矩 `8.88e-16`；canonical 64 单元最大差 `3.64e-12`。独立审计由数组重新构建全部 recency 数值与覆盖，不依赖 canonical 复用 `.arms`；上述均在**原定且未放宽**容差内。
- 所有 80 个 recency coverage min/max 数值字段均逐项比对，0 差异；剩余 200 个 canonical-only 字段均为纯文本，未忽略数值字段。声明为 fitted 且有效支持上的非有限预测为 0；1176 个 unsupported all-NaN 臂×通道块保留，不填零。
- 这是数值一致性，不是逐位精确的深度源拟合复现、独立动物/实验室复制或假说接受。完整方法、逐项限制、历史更正及回归记录见 `INDEPENDENT_REAL_DATA.zh-CN.md`。

### 3.3 数值审计验证器的已更正缺陷

旧版 `_mdiff` 将 `np.isnan(a)==np.isnan(b)` 错用作共同 NaN 掩码，导致任意有限元素的真实差异可能被误置为 0。旧版所有依赖该比较的“0.0”结论已撤回；历史原样保存在 `independent/audit_history/` 和 `independent/audit_history/ERRATUM_MDIFF_FIX.json`。修正后 10 项回归通过，完整审计重跑成功，原始容差未放宽。另通过 `independent/audit_history/ERRATUM_COVERAGE_COMPARE.json` 补齐此前未递归比较的 80 个 recency 数值覆盖字段。不要引用修正前的回执或旧“0.0”结论。

---

## 4. 真实结果暴露与技术重启时间线

| 代号 | 产物/状态 | 保存内容 | 结果暴露 |
|---|---|---|---|
| A | `history/attempt_A_…/smoke_evidence.tar`；INVALID TAR（1,024 B，缺终止零块） | 首次重复权重审计 `KeyError: 'sample_id'`，759.8 ms；未保存案例 | 0 个完成案例/指标 |
| B | `history/attempt_B_…/smoke_v2_evidence.tar`；7,680 B 部分归档 | 首案预测赋值 `KeyError: 'pred_recent_near'`；未保存完成案例 | 0 个完成案例/指标 |
| C | `history/attempt_C_…/smoke_v3_evidence.tar`；COMPLETE，3 案 | `primary20` sample_1、sample_9，`row_clock_all24_far_only` sample_3；含案例、报告与指标 | **真实 smoke 指标在正式 44 案前已暴露** |
| D | `history/attempt_D_…/evidence_v2.tar`；COMPLETE，44 案 | 完整证据 | 与最终 archive 字节一致 |
| E | `history/attempt_E_…/evidence_v2.tar`；COMPLETE，44 案 | 完整证据 | 与最终 archive 字节一致 |
| G | `history/attempt_G_…/smoke_v4_evidence.tar`；COMPLETE，3 案 | 3 案指标 | R8 前 freeze；后由当前 freeze smoke 取代，计算字节相同 |
| 当前 | root `evidence_v2.tar`；COMPLETE，44 案 | 完整最终证据 | 当前封存 |

独立审计选案计划于 02:40 冻结，C 于 04:58 运行，所以选案不可能由 C 的结果驱动；sample_3 是预先计划的 S1，sample_1 与 sample_9 不在选案计划中。C 的结果暴露仍应如实保留。`prefit_repair_record.json` 的过宽 no-outcomes 措辞以 `ERRATUM_POSTRUN_EXPOSURE_SCOPE.json` 追加更正；该冻结文件字节绑定，不改动。

A/B 之后的技术重启及 attempt C 之后修复均属打包、校验、数组长度或键名修复；未更改 alpha、tau 字典、窗口、模型臂、判据、队列、掩码或聚合规则。历史 R1–R8 详见 `prefit_repair_record.json`。不将 attempt C 描述成“无完成案例/无指标”。

---

## 5. 拟合/供体与数值支持规则

- 目标动物所有跨层记录均从供体池排除；供体最低数按至少 3 个不同 `animal` 值计算。
- 供体通道依据该字面神经元名和 `count_10 >= 140`；不以“ASE”泛称、ASEL/ASER 并集、响应/ACF、拟合基或事后结果筛选。
- 供体权重 `wrow = 1/(donorAnimals · R_a · validRowsInRecord)`；`R_a` 是该通道实际贡献的供体记录数。重复记录先在动物内合并等权，再按动物等权。
- `np.isfinite` 仅用于声明有效支持；不支持位置的 NaN 是预期状态，计为 unsupported/unestimable，不补零、不插补。
- 麻醉层用于观测分层，不是随机化因果比较；本轮没有测试跨 AN 的共享核迁移。

---

## 6. 分层汇总键缺陷、canonical 与 provenance

### 6.1 历史主运行器缺陷与派生更正

`gain_experiment.py` 历史实现中的 animal-level 汇总键没有包含麻醉层，却在分层循环内使用；后一个 AN1 单元覆盖前一个 AN0 单元。影响是 28 个非 recency roll-up 单元（primary20 20 个、all24 8 个）丢失 AN0。逐案 arrays、逐案 metadata、`record_results` 逐记录指标、原本带层键的 `recency_paired_far`、D4 与重复加权审计未受影响。

- 保持历史执行代码及 `evidence_v2.tar` 不变，不为此重拟合，也不重写归档。
- canonical 修正文件：`reports/animal_level_summary_by_anesthesia.json`，64 单元；primary20 AN0/AN1 分别 11/8 只动物，all24 分别 14/9 只动物。an1 surviving 单元与归档匹配，AN0 由保存的记录级结果恢复。
- **准确 provenance**：非 recency 的动物级损失与对比由 `reports/results.json` 的 `record_results` 重新汇总；recency 的 `.arms` 是从未受汇总键覆盖影响的封存 `animal_level_summary` 原样复制。因而 canonical 是派生更正而非全部从单一来源重算；summary JSON 内“record_results only”的历史说明过于宽泛，canonical 自身及哈希不修改。
- 读者用分层数字时必须读取上述 canonical；原始 `reports/results.json` 的未分层 `animal_level_summary` 仅作为历史归档引用，不是权威分层汇总。

### 6.2 当前执行码绑定，不沿用过期快照

| 快照 | 执行码 SHA（前 16 位） | evidence SHA（前 16 位） | 说明 |
|---|---|---|---|
| attempt D | `efd3847e0b247b89` | `9b77fbc23e6a2229` | R7 之前历史快照 |
| attempt E | `87d3894c3d1c940a` | `9b77fbc23e6a2229` | R8 之前历史快照 |
| 当前 | `b4ddefeedf3c0e39` | `9b77fbc23e6a2229` | run manifest、freeze、输入归档中的执行代码相互一致 |

早期口头提到的 `b600…` / `af16…` 亦为过期尝试绑定。当前 input archive SHA-256 为 `3fe4cfa598ce4131b2a2b31d19a21b571bd5628c068812444b66dd07209c56d0`。

---

## 7. 范围与最终状态

- 本轮科学框架复核更新 `RESULTS.zh-CN.md` 与本文件；随后仅更正 `INDEPENDENT_REAL_DATA.zh-CN.md` 中 `inputs_v2.tar` 哈希的缩写显示（权威值见 `run_manifest.json`）。该数值审计文档其余内容、脚本、回执、封存数据、主实现与协议均未改动；未运行模型、调参、测试、网络查询或新增分析。
- 历史计算工作流的写入隔离记录见各 attempt 和 manifest；不得把它解释成本次文档复核修改过执行代码或数据。
- 封存证据可重放，派生 canonical 汇总已修复并有验证，独立数值审计已完成；当前不存在“等待独立数值审计”的状态。复现和数值一致性不提供全局科学通过或因果结论。
- 主要结果、暴露限定、实验卡与科学解释见 `RESULTS.zh-CN.md`；独立复核细节见 `INDEPENDENT_REAL_DATA.zh-CN.md`；冻结实验设计仍以 `protocol.json` 为准。
