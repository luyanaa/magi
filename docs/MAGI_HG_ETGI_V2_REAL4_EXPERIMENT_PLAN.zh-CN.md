# MAGI-HG ETGI v2 Real-Mouse Phase 4 (`etgi_v2_real4`) 实验计划

## 1. 文件清单（零历史改动）

- 文档（3）：
  - `docs/MAGI_HG_ETGI_V2_REAL4_DESIGN.zh-CN.md`
  - `docs/MAGI_HG_ETGI_V2_REAL4_EXPERIMENT_PLAN.zh-CN.md`
  - `docs/MAGI_HG_ETGI_V2_REAL4_RESULTS.zh-CN.md`（执行完成后生成）
- 代码（7）：
  - `experiments/magi_hg_round/etgi_v2_real4_common.py`
  - `experiments/magi_hg_round/etgi_v2_real4_engine.py`
  - `experiments/magi_hg_round/etgi_v2_real4_eval.py`
  - `experiments/magi_hg_round/etgi_v2_real4_runner.py`
  - `experiments/magi_hg_round/etgi_v2_real4_validation.py`
  - `experiments/magi_hg_round/etgi_v2_real4_score.py`
  - `scripts/magi_hg_etgi_v2_real4_freeze_protocol.py`
- 冻结产物与结果 JSON（4）：
  - `results/magi_hg/etgi_v2_real4_protocol.json`
  - `results/magi_hg/etgi_v2_real4_results.json`
  - `results/magi_hg/etgi_v2_real4_validation.json`
  - `results/magi_hg/etgi_v2_real4_score.json`

## 2. 执行步骤

1. **前置归档确认**：Phase 3（14 文件）已提交并推送至 `origin/exp/magi-v2-sync-objective`（`2da2f11`），工作树干净。
2. **冒烟测试（`PL050` + 双 `P4_ORACLE`）**：
   - 运行 `etgi_v2_real4_runner --smoke`（启用 `-W error::RuntimeWarning` 与单线程 BLAS）。
   - 核验 `P4_ORACLE_NB_STAB`（50 位 `mpmath` 真实相对误差 `<= 1e-11`，Phase 2 高 `r` 与漂移 `K=4` 端点 AD `<= 1e-10`、FD `<= 1e-5`）。
   - 核验 `P4_ORACLE_DEF_SMC`（`DY_009 P2_B_M16_Reg d=1` 对 1D Grid `<= 1e-3`，`d ∈ {1,2,4,8}` 稳定性 `<= 0.005`）。
   - 核验 `PL050` 全部 14 个因子单元格收敛且无 Mode 证书失败或正计数似然异常，并检查 `T880 Drift` 显著缓解非平稳漂移。
3. **冻结协议**：运行 `scripts/magi_hg_etgi_v2_real4_freeze_protocol.py` 锁定 10 层历史 SHA-256、设计/计划文档及全部 7 个代码文件。
4. **正式全量运行**：`4` 个 `spawn` 工作进程并行完成 7 只小鼠 × `14` 单元格 × `2` 起点（`196` 拟合、`98` 评估）及 `56` 个冻结 Phase 3 获胜模型防御混合 SMC 重评（共 `154` 个评估模型）。
5. **独立验证**：`etgi_v2_real4_validation.py` 复核 10 层 SHA 链、协议 SHA、严格有限 JSON 原始 token、全部 `196` 次拟合与 Mode 证书、`154/154` 防御混合 SMC 稳定性 `<= 0.01`，并对 7 个实际 Phase 4 拟合端点（含 `CSH_ZAD_025`、`PL050` 与 `DY_009` 漂移/非漂移 `T=24` 切片）执行独立 PyTorch `float64` AD 核验（`<= 1e-10`）。
6. **评分汇总**：`etgi_v2_real4_score.py` 输出 `G1–G7` 硬门控判定、完整 `4 × 4` 因子表（All-7、Wheel-3、Target-Pair、`PL050`）、CRN 配对差值与 5 种子 MC SE、中心化 vs 未中心化偏差表、官方干净防御混合 SMC Phase 3 双 Scaling 曲线（含 `DY_009 P2_B_M16_Reg` 修正前后对比）及 `H=8` 路径 ESS / 截断计数汇总。
7. **报告与停止边界**：编写 `docs/MAGI_HG_ETGI_V2_REAL4_RESULTS.zh-CN.md`，执行 `git diff --stat`（须为空）与 `git status -s`（仅 14 个未跟踪 `etgi_v2_real4_*` 文件）核验。**在用户审阅报告前不提交、不推送 Phase 4。**

## 3. 容差与冻结约束（严禁事后放宽）

| 检查项 | 冻结阈值 |
| --- | --- |
| 50 位 `mpmath` NLL / `dlogr` 绝对误差与项尺度相对误差 | `<= 1.0e-12` |
| 50 位 `mpmath` boxed `dlogr` 非零交叉点（`\|(y-λ)^2-y\|>1e-6`）真实相对误差 | `<= 1.0e-11` |
| 独立稠密 PyTorch `float64` AD 相对误差（Oracle 与实际拟合端点） | `<= 1.0e-10` |
| 中心有限差分相对误差 | `<= 1.0e-5` |
| 正则与 Sobolev 惩罚梯度 FD 相对误差 | `<= 1.0e-7` |
| Lyapunov 稳态方程残差 | `<= 1.0e-14` |
| 防御混合 SMC 对 1D Grid / BPF 参考偏差 | `<= 1.0e-3` |
| 防御混合 SMC Oracle 稳定性（`\|4096 - mean2048\|`） | `<= 0.005` |
| 全量 154 个模型防御混合 SMC 1 步稳定性（`\|4096 - mean2048\|`） | `<= 0.01` |
| 正计数边际对数似然异常数 | `0` |
| 统一速率上限 `SMC_LOG_RATE_CAP` | `20.0` |
