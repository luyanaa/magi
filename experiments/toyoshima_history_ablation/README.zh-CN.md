# Toyoshima history ablation（BH）— README

**当前状态：真实 full 已执行；独立 Fraction/QR 技术核对已完成，smoke revision 2 与 full 均为 `INDEPENDENT_REFERENCE_MATCH`（0 mismatch、0 warning、lineage findings 空）。** 这是技术核对，不是统一科学验收；没有 p/CI/global winner 或自动科学 accept/reject。科学合同 CARD/protocol/input_plan 保持冻结，不改历史状态。

## 研究范围

在既有 current-sign + `ψ_C` 基础上补齐 P/H 2×2 的缺失格 **BH = current+H、无 P**。B0 是 `onehot(s_C)` 的当前-sign 饱和 baseline，不是 factorial cell，也不是无状态常数；B1/B2/B3 的 fits/predictions/losses 继承旧冻结 snapshot，BH 为新增真实 WLS。比较量是同一 common complete-estimable domain 上的 finite-OLS held-out MSE 对照，不是机制或因果识别。

“BH 无 P”只表示 predictor 列不含 `ψ_P`；P/H/C/F 完整支持仍进入 donor eligibility 与 common-domain gate。

本轮不读取原始 `.npy`、YFP/CFP movies、pixels 或 calcium label 值；状态值来自冻结 snapshot 的 block rows 与 canonical episode metadata/`block_refs`。

## 文件与冻结 pins

| 角色 | 路径 | SHA-256 |
|---|---|---|
| 科学合同 CARD | `CARD.zh-CN.md` | `539e499922381afaba645372d577a93e6b8c971bf5f29512c06e31ed6f792a49` |
| 输入合同 | `input_plan.json` | `efbc16d52e06fd3feddbdb4b6a30f160ddd4daf29af184e8c567ab7c1c5053d1` |
| 科学 protocol | `protocol.json` | `80b705dd0686e315cff95c3e06a954a978193b6a470f19a5d2c0e28d9bb21148` |
| 结果 | `results.json` | `580c394829b39991e7fd9568b2d5d138d30c8c10c3ca85dae7cd2f253222eb72` |
| Full receipt | `run_receipt.json` | `45ff3ba9666d1f24e24908af61c834646cc57c00746d77136a803c975e9d3d9e` |
| Smoke result | `smoke_results.json` | `5af7469b493587d0db67ecf9e0f8dec2ba657f7a8df4506239b24b0ad459e258` |
| Smoke receipt | `smoke_receipt.json` | `523043bb4762ccc6348c5be7fbc90d09506eb35f940dd09b4bcd8d462842c471` |
| Full QR receipt | `audit/numerics/full_qr_receipt.json` | `d03595db37a958096f7a1f7c7ade374192577136c3df12d8bb48a400c09c5b67` |
| Smoke QR receipt r2 | `audit/numerics/smoke_qr_receipt_revision_2.json` | `95b2656a691ba5cbd85c89c4686f46653833dbc0c557e96c23bb6c0655b79898` |
| 首失败 smoke QR receipt（保留） | `audit/numerics/smoke_qr_receipt.json` | `cf5e65ecfe37ff12ba89e58b023d3d34fc20da95ac83171265a63051936ecaa8` |
| 首失败 attempt1 timing stderr | `audit/numerics/smoke_qr_attempt1_stderr.txt` | `93a7108fb1b9add02ecf896b9b8b372cfb3e7374409a3d978f7e618c9d98370d` |
| 技术执行 note | `TECHNICAL_EXECUTION_NOTE_20261101.json` | `1040b2975f6e16e82d85dce88372a56ceceec852228d3dc7cd78c32c74c5f915` |
| Code pin manifest | `code_pins.json` | `440ad91f8fa3f30ae4aa2f41a774580735026cd9bc28611324eac15b9dad48f8` |

当前 producer code pins：`history_core.py` `cedd610a505fe839b295361fad96ea0f5119927c1c37f25a3bc73836164c15fd`；`runner.py` `1b21ffc754ae3cdfe5b26debfb0c08abca70fc55cf827b0589a9181720836762`；`result_schema.json` `7c50b0e6f63375535fd92d8eda528d33ed69528acef284b226ee78c0dafacb8b`；`synthetic_fixture.py` `536227342b660d322e5ff107c02a81f2d99828cfb2f1ea0f85efd73c97a3dcd7`；`test_history_ablation_snapshot_e2e.py` `026bec61ed0e1d7bf7646b6b688cb7d9feb75ae934214b7d6948ac967a181090`。

当前 full 输出：860 block / 260 episode / 76 fold / 80 record / 76 unit / 8 stratum；76 requested，62 scored + 14 `unsupported_target_unit`；207/260 个 anchor×neuron episodes 与 64/80 个 record×neuron 条目计分（不是 64 次独立采集）；BH 76/76 full_rank，rank 4、p 4、K 2；继承 B0–B3 304/304 full_rank。实际 common mask 62/76，逐 stratum complete 与旧域一致；reference common unit ID set 与旧 scored set 完全相同（62/62，双向差集空）。

## 复现

### 默认：只读独立核对（不覆盖 producer artifacts）

真实 full 已存在，**不要**用 `runner --phase full` 再跑生产者来“复现”；该 CLI 为 create-only，会拒绝覆盖现有 `results.json`/`run_receipt.json`。默认复现是下面这条 auditor package CLI，**已实际运行**，不含 `--receipt`，只写 stdout、不写文件。

```bash
/usr/bin/time -p env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m experiments.toyoshima_history_ablation.audit.numerics.cli \
  --phase full --go \
  --expected-input-sha efbc16d52e06fd3feddbdb4b6a30f160ddd4daf29af184e8c567ab7c1c5053d1 \
  --result experiments/toyoshima_history_ablation/results.json
```

实际结果：exit 0；`INDEPENDENT_REFERENCE_MATCH`；mismatch 0、warning 0、lineage findings 空；checked = 860 block / 260 episode / 76 fold / 80 record / 76 unit / 8 stratum；timing real 0.27s、user 0.15s、sys 0.03s。运行前后 `results.json`、`run_receipt.json`、smoke results/receipt、full/smoke QR receipts 的 SHA-256 均未改变。

### 已实际执行的 producer 命令（历史记录，不用于覆盖复现）

```bash
/usr/bin/time -p env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m experiments.toyoshima_history_ablation.runner --phase full
```

### 合成回归

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -m unittest -v experiments.toyoshima_history_ablation.test_history_ablation_snapshot_e2e
```

合成 fixture 通过同一 production loader → canonical metadata → `block_refs` → BH WLS fit/predict/loss/aggregate 路径；不读取真实 snapshot 数值。最近一次为 7 tests OK。独立 audit 侧的最小 controlled suite 为 5 tests OK（known QR beta/pred/leverage 1.09375、zero-norm、missing-state-safe、CLI match/tamper、lineage exit）。

## 变更记录

1. **Gate1 合同冻结**：CARD `539e…`、input_plan `efbc…`、protocol `80b…`；旧 state-sufficiency study 与 `audit/DESIGN_REVIEW` 保持只读历史。
2. **真实 producer smoke**：首个命令在计数预检阶段因真实 input_plan 的 `record_neuron_rows` 键失败（尚未 BH fit、未写 output）。随后生产者在**未获 Parent 再次 GO** 的情况下自行修复并重跑 smoke；该授权偏差、实际错误摘要、619 修复 diff 与 old/new SHA 保存在 `TECHNICAL_EXECUTION_NOTE_20261101.json`（`1040…`），不叙述为预先批准。
3. **canonical 计数修复**：manifest 计数接口收敛为唯一 `record_neuron_rows`；synthetic fixture 的 manifest 同步使用该键，snapshot/result rows 仍为 `record_rows`。当前 core 为 `cedd…`。
4. **FULL GO 后的首次 full**：使用 `cedd…` core 与 `440…` code pins，create-only 生成 `results.json`/`run_receipt.json`；未再跑第二次 full，未覆盖 smoke。
5. **audit ownership 与技术执行**：`HistoryAblationNumerics` 独立会话未完成并中止，原会话没有产生真实 receipt；`audit/DESIGN_REVIEW` 作为历史只读保留。Parent 完成独立数学推导与源码审阅，既有执行会话负责机械恢复/运行独立 QR 路径。这不声称独立第三方 worker 审计完成。
6. **QR 首轮失败与修复**：首个真实 smoke QR 为 316 条差异，全部是 fold `animal` 公共字段映射与 record `animal/AN/neuron` metadata 适配（无数值/权重/域/lineage 差异）；receipt `cf5e65…` 永久保留，attempt1 timing stderr 另存 `audit/numerics/smoke_qr_attempt1_stderr.txt`。Parent 授权精确 metadata repair 后，smoke revision 2 首次运行即 MATCH，随后首次 full 也 MATCH；科学合同、数值协议与样本域未改。
7. **只读复现**：上面的默认命令已实际运行并返回 0 differences；没有新增或覆盖任何 producer/audit receipt。

科学合同三文件在此记录之后未改；CARD 的历史状态文字不改。

## 边界

- 独立 QR 技术核对为 smoke revision 2 / full MATCH；这不是统一科学验收，计算一致性不等同机制确证。
- QR 比较在 abs/rel `1e-10` 内 0 differences；没有单独记录 scalar BH 最大误差，故不声称存在该 scalar。
- 本文件不把任何 MSE 方向解释为 Bayes conditional information、memory、Markov closure、控制律、causal gain 或 online forecast；unknown physical input/clock 仍限制控制律识别。
- 唯一未来候选（未执行）：`BQ = onehot(s_C) + ψ_C + ψ_C²`，与 BH/B0 在相同 source/weights/whole-animal holdout/common mask（BQ 实际 full-rank 为 gate）下比较；仅检验一个固定 nonlinear current 基函数是否能解释有限 H 收益，不预设 B1 已被证明错设，同列数不等于相同 effective complexity/估计方差；不扫描阶数/窗/正则。即使 BH 优于 BQ 也不证明 memory/Markov。
