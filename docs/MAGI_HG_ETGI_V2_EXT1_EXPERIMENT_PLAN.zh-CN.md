# MAGI-HG ETGI v2 独立 6 鼠外部复现 (`etgi_v2_ext1`) 实验计划

## 1. 文件清单（零历史修改）

- 数据封存（已执行完毕）：
  - `scripts/magi_hg_etgi_v2_ext1_prepare_data.py`
  - `artifacts/magi_hg/etgi_v2_ext1/manifest.json`（`SHA-256 = ab3b0082904863693d85606e3c605dddacbf65b19f4c7b8ee7f063dfb811508d`）及 18 个 `{animal}_phase{0,1,2}_counts.npy`
- 文档（3）：
  - `docs/MAGI_HG_ETGI_V2_EXT1_DESIGN.zh-CN.md`
  - `docs/MAGI_HG_ETGI_V2_EXT1_EXPERIMENT_PLAN.zh-CN.md`
  - `docs/MAGI_HG_ETGI_V2_EXT1_RESULTS.zh-CN.md`（执行完毕后编写）
- 代码（5）：
  - `experiments/magi_hg_round/etgi_v2_ext1_common.py`
  - `experiments/magi_hg_round/etgi_v2_ext1_runner.py`
  - `experiments/magi_hg_round/etgi_v2_ext1_validation.py`
  - `experiments/magi_hg_round/etgi_v2_ext1_score.py`
  - `scripts/magi_hg_etgi_v2_ext1_freeze_protocol.py`
- 冻结产物与结果 JSON（4）：
  - `results/magi_hg/etgi_v2_ext1_protocol.json`
  - `results/magi_hg/etgi_v2_ext1_results.json`
  - `results/magi_hg/etgi_v2_ext1_validation.json`
  - `results/magi_hg/etgi_v2_ext1_score.json`

## 2. 执行步骤

1. **离线冒烟测试（`ZM_2240` + `EXT1_ORACLE`）**：在沙盒内离线运行 `etgi_v2_ext1_runner --smoke`（`1` start, `P=512/1024`, `3` CRN seeds, `N_roll=20`），验证 `EXT1_ORACLE` 及 `12/12` 模型收敛且零异常。
2. **冻结协议**：运行 `scripts/magi_hg_etgi_v2_ext1_freeze_protocol.py` 锁定 11 层历史链、4 个 `M3/P1` pins、外部清单与 18 个 `.npy` SHA、设计/计划文档及 6 个代码文件。
3. **正式全量运行**：`4` 个 `spawn` 工作进程离线完成 `6` 鼠 × `3` 条件 × `4` 维 × `2` 起点（`144` 拟合、`72` 主评估 + `24` `+240 s` 压力评估 = `96` 防御混合 SMC 评估）。
4. **独立验证**：`etgi_v2_ext1_validation.py` 复核 11 层与外部 pins、协议 SHA、严格有限 JSON、全部 `144` 次拟合与 Mode 证书、`96/96` SMC 稳定性 `<= 0.01`，以及 6 只外部小鼠各 1 个实际拟合端点的独立 PyTorch `float64` AD（`<= 1e-10`）。
5. **评分汇总**：`etgi_v2_ext1_score.py` 输出 `G1–G7` 硬门控、`d ∈ {0,1,2,4,8}` 双 Scaling 表、`E1–E4` 端点汇总、CRN 配对差值与 7 鼠开发队列并排对照。
6. **报告与停止边界**：编写 `docs/MAGI_HG_ETGI_V2_EXT1_RESULTS.zh-CN.md`，执行 `git diff --stat`（须为空）与 `git status -s` 核验。**在用户审阅报告前不提交、不推送 `etgi_v2_ext1*`。**

## 3. 容差约束（零放宽）

| 检查项 | 冻结阈值 |
| --- | --- |
| 独立稠密 PyTorch `float64` AD（Oracle 与 6 个实际拟合端点） | `<= 1.0e-10` |
| 防御混合 SMC 对 1D Grid 参考偏差 | `<= 1.0e-3` |
| 全量 96 个模型防御混合 SMC 1 步稳定性 `\|4096 - mean2048\|` | `<= 0.01` |
| 正计数边际对数似然异常数 | `0` |
| 统一速率上限 `SMC_LOG_RATE_CAP` | `20.0` |
