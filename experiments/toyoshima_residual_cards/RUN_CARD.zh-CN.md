# RUN_CARD — H_mean 与 H_shape 分卡真实执行及 Gate 1–4 审计完成

_状态：两张设计均在任何新 held-target score 前冻结；H_mean 先执行并完成 Gate 1/2，随后 H_shape 经 Main Gate 3 release 后单独执行并完成 Gate 4。两张卡分别报告、分别受限；无统一科学 PASS。_

## 当前可运行内容

| 命令 | 作用 | 是否允许现在运行 |
|---|---|---|
| `check` | 校验冻结设计与全部输入文件 SHA | 允许（只读） |
| `jobs` | 旧 P 覆盖率枚举 | 允许（只读、无拟合） |
| `smoke` / `smoke-capture` | 共享层 synthetic 证据（历史） | 允许（合成数据） |
| `mean-plan` | H_mean 作业清单（无拟合） | 允许（只读） |
| `mean-smoke` | H_mean synthetic 端到端（source OOF、两臂、缺失路径） | 允许（合成数据） |
| `verification` | pytest + `mean-smoke` + 旧基线只读身份审计证据 | 允许（无真实拟合） |
| `mean --execute` | 真实 H_mean 计算与打分 | 已完成并审计；不重跑 |
| `shape-plan` | H_shape exact job/source 枚举，不拟合/预测/打分 | 允许（只读） |
| `shape-smoke` / `shape-smoke-capture` | H_shape synthetic full-path evidence | 允许（合成数据） |
| `shape --execute` | H_shape 全 cohort fit/predict/score | 已按 Main Gate 3 release 执行并完成 Gate 4 审计；不重跑 |

统一环境：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python -B -m experiments.toyoshima_residual_cards.runner <command>
```

单进程串行、native threads=1。旧实验树只读。

## 实现结构

- `baseline.py`：共享 `Ppolicy(Q)`（冻结 `_fit_pool`/`_validation_scores`/
  `_select_candidate`）、纯 P 单元、OOF 预测、`CompositeCache`（新根写、旧根只读）。
- `mean/model.py`：固定 λ=0.1 的加权多输出 ridge（未惩罚截距、source 加权标准化、
  零方差保留维度、Cholesky 解惩罚正规方程）。
- `mean/run.py`：
  - `load_outer_baseline`：按旧 `results.selected_models` 的 P 条目重算旧
    `_fit_job` key，核对 `cache_file`、payload 身份、ordered `source_records`、
    ρ/η，再从 S 的 moment estimate 重建 G；
  - `build_stack`：对每个 source animal `a` 使用完整 `Ppolicy(S\{a})` 生成
    `u_a=Y_a-m_P^{S\a}(a)`、`X_b`、`d`，权重 `1/(D_s R_a T_r)` 再归一为 1；
  - `compute_unit`：`m_P`（旧 selected full-P 解析混合均值）+ 两臂 ridge 修正，
    逐行 `MSE_2`；
  - `compute_contrasts`：固定 1,176 行权重下的三个配对 contrast；任一 registered
    primary pair 不可用则整条 contrast `unavailable`，不做重归一化；
  - `plan`：无拟合的全量作业清单（19 units / 83 policies / 221 fold pools /
    5,525 cells / 38 ridge fits / 0 λ cells）；
  - `verify_prior_baselines`：19 个旧 selected P 模型的只读身份审计。


- `shape/run.py`：两臂共用 original full-P 均值、source-OOF errors/weights/RMS；
  shape η 在 source-only LOAO 上选择。记录 304 Ppolicy、830 unique inner shape fits
  与 1,660 directed validation score cells 的 source/fit/score lineage；单元 failures
  隔离，完整注册支持缺失时 contrast 为 `null`，不重归一化。
- `runner shape-plan` 只读枚举原始 P anchors/jobs；`shape-smoke-capture` 用实际 Python 子进程跑 synthetic nested source/forecast/score 边界。H_shape 已执行并完成独立结果审计；历史 Gate 3 release 见 `review/gate3_shape_main_disposition.json`，Gate 4 结论与数值见 `shape/RESULTS.zh-CN.md` 及 `review/gate4_shape_main_disposition.json`。

## 两卡真实运行产物

| 产物 | 位置 |
|---|---|
| 结果（逐行预测/权重/单位状态/contrast/ledger） | `mean/results_mean.json`（sha256 2b6101e3…） |
| Ppolicy 选择证据（每 policy、每 fold 的 25 个 job key、候选分数、typed failure） | `mean/selection_mean.json`（sha256 a30981ac…） |
| 执行 receipt（argv/env/UTC/exit/wall time、计数、contrast、cache stats） | `receipts/mean_execution.json`（sha256 8831b893…） |
| 作业清单 receipt | `receipts/mean_plan.json` |
| 实现验证 receipt（pytest + smoke + 旧基线审计） | `receipts/mean_implementation_verification_r2.json`（当前；33 项版为历史） |
| 独立数值对照 | `review/main_mean_numeric_probe.json` |
| 真实结果独立复算 | `review/gate2_mean_replay.json`（335 项检查全 pass，最大差异 2.2e-15） |
| 密度数学 preflight | `review/gate2_density_preflight.json` |
| 汇总修复后的合成 capture（当前代码） | `receipts/mean_smoke_inner_after_summary_fix.json` |
| H_shape 结果（逐行预测/权重/支持/primary） | `shape/results_shape.json`（sha256 `a4ad3c0654b1374d2e907560fc5a9fd0ae92b7ea993bf7e414086501c0c1216a`） |
| H_shape 选择证据 | `shape/selection_shape.json`（sha256 `e6a293bf9f19f05ce159631d38047ba24e9186945c7c164d88b63be85b7d1f59`） |
| H_shape 执行 receipt/process | `receipts/shape_execution.json` / `receipts/shape_run_process.json`；PTY 合并 stdout/stderr，空 stderr 占位不是无 stderr 证据 |
| H_shape Gate 4 rowwise replay | `review/gate4_shape_replay.json`（core match；其旧 AN 描述已被下列 refresh 取代） |
| H_shape 正确 AN 行分区与摘要 | `review/gate4_shape_an_partition_refresh.json`（720/456 行、质量 10/17 与 7/17、总质量 1） |
| H_shape Main disposition | `review/gate4_shape_main_disposition.json` |

Gate 2 独立重算所需信息全部落在结果文件里：`rows[]` 含 `index/animal/unit/
record_id/target/Y/m_P/m_B/m_Bd/mse_*/weight/status`，`unit_status[]` 含旧基线
job key、ρ/η、source records、每 source animal 的 policy identity/refit key/selected、
stack 权重与 `per_animal_weight_totals`、两臂 ridge 的完整 JSON 参数，
`record_ledger` 记录 20 槽、17 动物、19 units、19 records。

## 结果 schema 要点

- `counts`：rows=1,176、record_slots=20、supported_records=19、animals=17、
  units=19、ridge_fits=38。
- `contrasts`：`delta_mean_vs_P`（主）、`delta_mean_d_vs_B`（d 特异性）、
  `delta_mean_B_vs_P`（校准诊断）；`status` 为 `available` 时三者均为固定权重
  加权值；否则为 `unavailable` 且数值为 `null`，`reasons` 列出缺失类别。
- `rows[].status`：`scored` / `scored_partial` 或具体原因（如
  `target_label_unavailable`、`nonfinite_window`、`unavailable_<stage_status>`）；
  有限极端分数不裁剪；标签不可用的行仍保留 `m_P/m_B/m_Bd`，只有 `mse_*` 为 `null`。
- 描述统计（schema v2）：`unit_status.*.mse.<P|B|Bd>` 仅在该模型覆盖全部该 unit
  registered rows 时给出加权均值，否则 `null` 并附 `<model>_support`
  （`status/required_rows/valid_rows/missing_rows`）；`animal_summary[animal].models`
  同规则。任何单个 arm/模型失败都不改变其它模型的均值，也不做 partial 重归一化。
- `contrasts.<name>` 各自独立判定：`value` 只在所需两个模型都覆盖全部 registered
  rows 时非空，否则 `null` + `missing_rows/missing_row_indices/reasons`。
- 不做 λ CV、不做四重排除池、不做非线性/滞后/新族、不做推断统计或阈值判定。

## 门与边界

1. **Gate 1（H_mean 实现 + 数值隔离）**：Main 已完成独立复核并记录于
   `review/gate1_mean_main_disposition.json`；证据包括独立 WLS/KKT 参考、
   指定版本的 focused tests 与 synthetic/provider 边界。该技术 gate 不代表科学 PASS。
2. **Gate 2（H_mean 结果独立审计）**：已由 Main 完成；主 contrast 为
   `delta_mean_vs_P = +0.00198314`，有限 ridge 均值策略未改善注册 MSE2。
3. **Gate 3（H_shape 实现 + 数值与 source/CLI 边界）**：Main 已审阅并释放 H_shape 单独执行；数值证明、producer/synthetic evidence 与原冻结协议不变。
4. **Gate 4（H_shape 实际结果独立审计）**：完整 1,176-row replay 与 corrected AN partition 均 `match`、0 failures；primary `delta_shape_d_vs_prefix = −0.010256022794`。这是固定 finite shape-policy 结果，不是科学 PASS 或 noise/mean 机制判定。

不得声称：在线/因果/内在神经/Markov/物理噪声/独立复现/总体效应；λ=0.1 不是最优；
P 用 NLL2 选参与 ridge 用 MSE2 拟合的目标不匹配、粗 ρ 网格、OOF 基线少一个 donor
都是必须同时说明的竞争解释。

H_shape 的 X1−X0 log-score 差不得解读为纯噪声收益：对 `e=Y−m_P`，`E[ee'|X]=Cov(Y|X)+b(X)b(X)'`，其中 `b(X)=E[Y|X]−m_P`。H_mean 固定 ridge 未改善亦不证明 `b=0`。AN/animal 描述均不是 veto；未来更窄候选仅为先检查 AN 条件迁移/匹配正则化的 d 增量与风险模式，不构成第三实验授权。
