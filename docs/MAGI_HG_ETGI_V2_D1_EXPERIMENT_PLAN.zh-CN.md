# MAGI-HG ETGI v2 D1 合成恢复实验计划（冻结稿）

## 0. 执行顺序

1. **预检**：确认 git 工作区状态、P0 冻结文件 SHA、P0 score/validation、v1 冻结 pin 全部符合 `docs/MAGI_HG_ETGI_V2_D1_DESIGN.zh-CN.md`。
2. **冻结 D1 协议**：运行 D1 冻结脚本，写入 `results/magi_hg/etgi_v2_d1_protocol.json`，记录 D1 design/plan SHA、P0 冻结集合 SHA 与状态、D1 常量/种子命名空间/输出路径；冻结后不再修改协议或阈值。
3. **执行 D1 正式合成恢复**：按 `<module> formal` 运行全部 90 个拟合及配套 FD、矩/NLL 恢复与可辨识性诊断，输出 `results/magi_hg/etgi_v2_d1_synthetic.json`。
4. **独立验证**：检查协议/设计文档 SHA、P0/v1 未变、90 条记录完整唯一、记录字段/门/组摘要/有限性一致、无非 P1/P2/no-promotion 违规；输出 `results/magi_hg/etgi_v2_d1_validation.json`。
5. **评分与归档**：在验证产物基础上生成 `results/magi_hg/etgi_v2_d1_score.json`，只提交 D1 新文件并推送分支。
6. **停止**：D1 完成后不进入 P1/P2、C2-v2/E/F/G、真实面板联合拟合或 promotion。

## 1. 正式命令模板

所有正式命令从仓库根目录运行，统一使用：

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.<module> <mode>
```

正式步骤：

```bash
# 1) 冻结 D1 协议（脚本无 mode；直接运行）
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  scripts/magi_hg_etgi_v2_d1_freeze_protocol.py

# 2) 冻结 D1 正式实验
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_d1_synthetic formal

# 3) 验证
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_d1_validation formal

# 4) 评分
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_d1_score formal
```

## 2. 输入与不可变前提

- 必须先存在且仅使用冻结的 `results/magi_hg/etgi_v2_d1_protocol.json`；缺失或校验失败时 D1 正式运行不得开始。
- P0 必须全部通过（`gate_pass=true`、`all_p0_gates_pass=true`、`all_gates_true=true`、`failed_gates=[]`、`errors=[]`、`all_finite=true`、validation `all_checks_pass=true`）；否则 D1 输出 `blocked_by_p0=true` 文档且不拟合任何记录。
- v1 与 P0 的冻结文件 SHA 在 D1 运行前后必须完全一致；不得覆盖 `results/magi_hg/etgi_v2_protocol.json`、`etgi_v2_p0_score.json`、`etgi_v2_validation.json` 或任何 v1 结果。
- 本阶段不得读取或拟合真实面板数据；D1 只使用 `d1.init/d1.synth/d1.test/d1.perturb/d1.fd/d1.ident` 命名空间生成的合成数据。

## 3. D1 记录清单（每记录固定项）

90 条记录：`6 truths × 3 dims × 5 seeds`，每条记录必须含：

- 标识：`truth_name, link, family, d, seed`；
- `truth_params`、`Y_shape=[200,3]`、`fit_flags`；
- `fit_init`：初值扰动摘要（`raw_truth`/`raw0` 维度与扰动范数、`n_clipped`、有限性）；
- `fd`：objective、紧模式信息、3 方向 × 3 ε、每方向与全局最大相对误差、`ok`、`all_finite`、`error`；
- `fit`：L-BFGS 报告字段、独立紧模式最终评估字段（objective、mode、KKT、grad、iteration 等）、失败信息与运行时间；
- `numeric_checks`（`fd_ok, final_eval_ok, mode_converged, mode_max_grad_ok, optimizer_gtol_reached, kkt_ok, result_all_finite, params_finite, fd_all_finite`）及 `numeric_ok`；
- `recovery`：`init`/`stationary` 的真值与拟合均值/方差/协方差、相对误差与最大误差；
- `test_nll`：`nll_true, nll_fit, abs_gap, ok, all_finite, error`；
- `identifiability`：3 方向明细、总最大相对差、`all_finite`、`error`；
- `recovery_ok`、`recovery_pass`、`fit_params`、`all_finite`、`runtime_seconds`。

所有非有限值以 `null` 写入（JSON 禁止 NaN/Infinity），并同时由布尔量明确失败状态；不得以默认值替代。

## 4. 组摘要与总门

- 18 个组键 `truth_name|d`；每组统计 `n_records`、`n_recovery_pass`、`recovery_fraction`、`min_pass_required=ceil(0.8*5)=4`、`all_fit_numeric_ok`、`all_seed_recovery_pass`、`all_finite`。
- 总门集合与定义见设计文档第 7 节；结果文档的 `gates`、`d1_gate`、`group_gates` 必须与记录/摘要独立复算一致。
- 通过与否是结果，不是运行目标：失败记录必须保留，`all_ok=false` 时验证/评分文档仍须写出并如实报告 `gate_pass=false`。

## 5. 验证与评分要求

- D1 验证模块必须校验：D1 协议 schema/canonical body SHA/文件 SHA、D1 design/plan SHA、P0 文件 SHA 与 P0 score/validation 状态、v1 pin、90 条记录完整唯一且与 grid 一一对应、每条记录结构与数值门/恢复门一致性、组摘要/总门复算一致、递归 JSON 无 NaN/Infinity、所有合规标志（`scored=false`、`promotion="none"`、P1/P2/真实面板联合拟合全 false、`v1_preserved_failed=true`）、写入前输入 SHA 未变。
- 验证结论不要求科学门通过；但若门与记录不一致、文件被改写、记录缺失或非有限污染，验证必须失败。
- D1 评分模块在验证通过后写出，逐项列出 `V1-PRESERVE`、`P0-PRESERVE`、`D1-PROTOCOL`、`D1-COMPLETE`、`D1-NUMERIC`、`D1-RECOVERY-FRACTION`、`D1-VALIDATION` 等门；只有全部为真、`errors=[]` 且 `all_finite=true` 时 `gate_pass=true`。评分不得改写结果或验证记录。
- 提交前清理临时脚本；仅提交 D1 文档、冻结脚本、D1 模块、D1 协议、结果、验证、评分文件；不得提交 `.npz`、临时文件、`__pycache__`。

## 6. 停止条件

完成 D1 冻结、运行、验证、评分、提交与推送后立即停止。下一步任何工作（P1/P2、C2-v2、E、F、G、真实面板联合拟合、promotion）都必须等待新的明确授权与独立冻结协议。
