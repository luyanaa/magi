# 更新记录

## Existing-signal full20 完成

- 用当前 processed neuronal `Y` 和 literal paired IDs 完成固定 full20 `affine_window_mean` 预测分析；未请求、读取或重建 raw YFP/CFP movies，也未增加新 acquisition、physical-clock 或 E6 prerequisite。
- Full CLI 成功退出（0），输出 `results.json`：152/152 source fits fitted，130/160 channel rows scored，40/40 record×lag 和 38/38 animal×AN×lag rows defined；完整逐动物对比、支持和缺失标签见 `RESULTS.zh-CN.md` 与 JSON。
- Smoke/full 都保留两个分开的 signed contrasts；未添加 p-values、population CIs、winner 或科学 acceptance gate。预测结构不解释为状态转移、内在 F、neural gain 或因果结果。
- Donor record raw weights `1/k_h` split repeated records; the effective normalized animal contribution is `1/D`. Channel squared late-window-mean errors are averaged within record, then repeated record losses equally within animal×AN.
- Stored Y already includes whole-series detrending and per-trace full-series mean/std normalization, so early windows are retrospectively dependent on future samples; median/fill/filter temporal support and edge handling remain unknown. No attempt was made to undo processing or request raw data.
- 更正了 source manifest 的 record-23 literal-label SHA-256；修复 smoke summary 对 `lag` 字段的适配；并修正输出中 held-out animal 被误列为 donor support exclusion 的 bookkeeping。详细命令/失败/归档结果见 `RUN_NOTES.zh-CN.md`；所有修改保持既定模型、窗口与聚合规则不变。
- focused scalar boundary tests：7 passed。独立数值审计由 parent checker 单独执行；本记录不预先声称通过。
