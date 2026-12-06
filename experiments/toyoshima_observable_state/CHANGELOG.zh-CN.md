# 更新记录

## Existing-signal full20 完成

- 用当前 processed neuronal `Y` 和 literal paired IDs 完成固定 full20 `affine_window_mean` 预测分析；未请求、读取或重建 raw YFP/CFP movies，也未增加新 acquisition、physical-clock 或 E6 prerequisite。
- Full CLI 成功退出（0），输出 `results.json`：152/152 source fits fitted，130/160 channel rows scored，40/40 record×lag 和 38/38 animal×AN×lag rows defined；完整逐动物对比、支持和缺失标签见 `RESULTS.zh-CN.md` 与 JSON。
- Smoke/full 都保留两个分开的 signed contrasts；未添加 p-values、population CIs、winner 或科学 acceptance gate。预测结构不解释为状态转移、内在 F、neural gain 或因果结果。
- 每条 included donor record 的拟合/报告权重为 `1/(D*k_h)`，故每个 donor animal 总贡献 `1/D`。逐 channel 的 squared late-window-mean error 先在 record 内平均，再对 animal×AN 内所有重复 record 等权平均。
- Stored Y already includes whole-series detrending and per-trace full-series mean/std normalization, so early windows are retrospectively dependent on future samples; median/fill/filter temporal support and edge handling remain unknown. No attempt was made to undo processing or request raw data.
- 更正了 source manifest 的 record-23 literal-label SHA-256；修复 smoke summary 对 `lag` 字段的适配；并修正输出中 held-out animal 被误列为 donor support exclusion 的 bookkeeping。详细命令/失败/归档结果见 `RUN_NOTES.zh-CN.md`；所有修改保持既定模型、窗口与聚合规则不变。
- Independent audit revision 2 passed for corrected smoke/full outputs; initial singular-value/schema failure remains preserved with the pre-fix snapshot at `audit_archive/pre_weight_schema_fix/initial_AUDIT_RECEIPT.json`. Final receipt: `independent/AUDIT_RECEIPT_REVISION2.json` (SHA-256 `8609abab97db5e2b41d5f5248ed9a8212b85f059c7b0f647c0e9b8ab8c6a18a0`).

## Post-audit contract correction and replay

- 在 `audit_archive/pre_weight_schema_fix/` 保存失败的初始 audit receipt 与完整 pre-fix 快照。其余数值、支持和聚合均通过原定 `1e-10` 复现比较；失败仅为未归一化的 singular diagnostics 和过时的输出字段名。
- 将拟合与报告权重统一为 `1/(D*k_h)`、每个 donor animal 总权重 `1/D`，并在同一归一化设计上计算 SVD diagnostics；这是共同缩放的数值/报告更正，不改变 OLS 目标、预测或 scientific design。测试覆盖归一化矩阵 trace 不变量 `13/4`。
- 按 producer 实际字段与 smoke/full statuses 更新 `result_schema.json`；post-score `post_audit_bugfix_receipt.json` 程序化绑定代码、协议、schema、旧审计快照和当前输入。更正后 smoke/full20 CLI 均退出0；新旧输出 52,874 项比较无差异。
- Revision 2 independent numerical audit: smoke 7,519 checks and full 39,579 checks, zero errors; independently re-extracted all20 Y records and verified all20 source-hash records. Targeted schema-only declaration checks covered 817 smoke and 4,926 full objects with zero errors; `jsonschema`/`fastjsonschema` were unavailable, so this is not a claim of general Draft 2020-12 validation. Exact read-only audit commands are in `README.md` and `RESULTS.zh-CN.md`.
