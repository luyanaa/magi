# 变更记录

## 当前冻结分析与结果

- 建立 `P(S2 | S1,S0)` 对比 `P(S2 | S1)` 的固定晚期条件增量实验，冻结 card/protocol/schema/runner/合成测试和输入收据；输入绑定 SHA-256 为 `d7c7baa2f3a48edcc63a10986ff0a047d4bed7d3b3e7d2f2edb10d0d85473f9e`。
- 10 个聚焦合成用例通过，JSON 与 Python AST 解析通过；审阅、元数据冻结、smoke GO 和 full GO 均按明确门控完成。
- Smoke 输出 `smoke_results.json`（4 个 target animal；24 个来源折、216 个 pair cells）；full 输出 `results.json`（80 record slots、76 unit slots、8 strata、76 个来源折、684 个 pair cells）。直接 current 与 prior 的缓存 parity 计数见 [`RESULTS.zh-CN.md`](RESULTS.zh-CN.md)。
- Full primary mean `ΔBS` 在 AN0/ASEL、AN0/BAGR 为负，在 AN1/ASEL 为零，其他五层为正；这只是各层等单位风险描述，无跨层合并、performance gate 或 score-based 改动。缺失重复与未定义 pair 均保留并单独报告。
- 固定晚期 conditional-increment probe 不识别/验证二阶齐次 Markov dynamics，不作时间顺序或因果 `F` 主张；静态动物/背景/测量上下文及有限估计仍是竞争解释。
- `ConditionalHistoryAudit` 的 smoke/full 独立审计均通过且无 mismatch；full receipt：`audit/full_independent_receipt.json`（SHA-256 `c0b68973bbeaa284700f7f3e4edcb2d30ed8969f4757e6d39b42878e3df6a360`），重建 76 个缓存 `J` 折并检查 684 个 pair 行、80 个记录行、76 个单位行及 8 个分层汇总。
- 解释细化：AN0/ASEL 的 paired 观测全为 `S2=+1`，唯一 `-1` 单位因 unseen pair 排除；AN0/ASER、AN1/BAGL 的多数改善不改变正均值结论；AN0/BAGR 保持为局部候选。下一 LOCAL 问题可用既有 triples/贡献元数据提出 source-animal sensitivity probe，尚未执行且不能证明任一解释；无自动高阶扩展、平滑/fallback 或新数据要求。
