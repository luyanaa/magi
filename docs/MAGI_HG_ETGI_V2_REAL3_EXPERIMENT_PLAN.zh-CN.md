# MAGI-HG ETGI v2 Real-Mouse Phase 3 (`etgi_v2_real3`) 实验执行计划

1. **基线锁定**：Phase 2（`etgi_v2_real2_*`，14 文件）已提交并推送为第 9 层不可变历史基线（`8a8f733`）。
2. **代码实现**（7 个新增模块，零历史修改）：
   - `experiments/magi_hg_round/etgi_v2_real3_common.py`：9 层哈希链、多窗口 `M in {8, 16}` 盲选加载器、一般 $d$ 正则项、静态 `H0_NB (d=0)` 评估。
   - `experiments/magi_hg_round/etgi_v2_real3_engine.py`：无抵消 NB 核、Cayley $P_\infty=I_d$ 规范、一般 $d$ 精确 $O(T d^4)$ `Laplace-2` 反向梯度引擎、`torch_dense_lap2_grad_nd`、`P3_ORACLE_HIGH_R` / `P3_ORACLE_ND_GRAD` / `P3_RUNTIME_BENCH`。
   - `experiments/magi_hg_round/etgi_v2_real3_eval.py`：共享 Hessian Laplace-Proposal SMC、多步 `H=1,4,8`、闭式平稳矩、`N=200` 自由生成回滚、PIT、零率/尾概率、`P3_ORACLE_SMC`。
   - `experiments/magi_hg_round/etgi_v2_real3_runner.py`：支持 `--smoke` 与全量运行。
   - `experiments/magi_hg_round/etgi_v2_real3_validation.py`：独立哈希、拟合完整性、SMC 稳定性及真实高 $r$ / 多维终点 PyTorch AD 复核。
   - `experiments/magi_hg_round/etgi_v2_real3_score.py`：硬门 `G1–G7`、双 Scaling 曲线汇总、逐鼠 $d^\star_{\mathrm{pred}}$ vs $d^\star_{\mathrm{gen}}$、`PL050 T880` 对照。
   - `scripts/magi_hg_etgi_v2_real3_freeze_protocol.py`：冻结 `results/magi_hg/etgi_v2_real3_protocol.json`。
3. **冒烟验证（`--smoke`）**：在 `-W error::RuntimeWarning` 下运行 `P3_ORACLE` 全部检查与单鼠冒烟（`/tmp/etgi_v2_real3_smoke.json`），确保冻结前零缺陷。
4. **协议冻结**：执行 `scripts/magi_hg_etgi_v2_real3_freeze_protocol.py`，固化文档、代码、9 层历史与 36 个 M8 文件哈希。
5. **全量运行、验证与评分**：顺序执行 `runner -> validation -> score`，要求硬门 `G1–G7` 严格按冻结容差评估（禁止事后放宽）。
6. **结果报告与清洁核查**：撰写 `docs/MAGI_HG_ETGI_V2_REAL3_RESULTS.zh-CN.md`，核查 `git diff --stat` 为空且仅新增 `etgi_v2_real3_*` 文件；**在提交与推送前等待用户审阅**。
