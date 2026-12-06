# 更新记录

## 2026-10-30 — Toyoshima E5 精确 recency-MSE 核算完成

- 依照已审阅的冻结计划，仅对现有 E5 portable evidence archive 中的 late \(\ell=1\) vs \(\ell=5\) 保存预测向量进行 finite-mask MSE 恒等式核算；无模型重拟合、预测生成、Y 归一化变化、其他窗口或其他身份组。
- smoke（9、1、23、24）通过，输出 SHA-256 `d1b5d3eb62eab6cb738f4a02431885a8715600d4f0b26cbdd086d446fff5447f`；随后全队列 20 条记录、60 个主要 arm cases 和 20 个 gain E5-R bridge pairs 成功完成，输出 SHA-256 `6096f4cb831f4bf571a3791c7a57f135886eaa8094abb8844c2350b047297cc5`。
- 在 \(\Delta L>0\) 动物中，严格 \(|C_{mean}|\) vs \(|C_{center}|\) 的绝对幅度排序为 gain AN0 6/9、AN1 7/7；phase AN0 6/9、AN1 7/8；AN0 各有 3 个 centered-dominant 个体。它不是 pooled loss benefit 的比例，不能说总体 loss gain 主要由 mean 解释。配对 \(B=C_{center,gain}-C_{center,phase}\) 仍正负并存（AN0 2+/9−，AN1 4+/4−），只作逐动物描述，不作统计 bias–variance、噪声、物理 gain、机制或因果归因。
- E6 未执行或被替代：当前检查过的项目材料未提供可执行 E6 记录/采集包，外部 data-ladder 根目录未扫描；冻结的 N、pilot、timing-QC 仍未填写且 `collection_ready=false`。这不是“全局无记录”的断言。
- 本次同 cohort E5 诊断不检验下一步前瞻性有界迁移假设 \(H\)；它只界定后续时序/泛化问题。在同步测量与质量门槛合格时，若预先声明的预测器未保留效用，只削弱该预测器，不支持对其他 \(F\) 或 input laws 作机制结论。
- 冻结的 CARD、protocol、runner、schema、tests、独立审计计划和源数据均未修改。独立 checker SHA-256 `7bc8400e999a28eb7d4fafab35793aa17840fc049d1eae7824b5a8b502e7147b`；最终 smoke receipt SHA `761ad3afd039927888d856eced8bcaad55c758e4171caa52d5c72bd8b36b5016`，full receipt SHA `b49d0cb5124d8d2b30fac912e492ad5435b9afe846b6c1afbbba2f27f5851c13`。Full `PASS_NUMERICAL_AUDIT` 覆盖 20 records / 60 cases / 20 bridge pairs，6,968 checks 无失败；技术失败收据与修订链见 `independent/INDEPENDENT.zh-CN.md`。详见 `RESULTS.zh-CN.md` 与 `REPRO_COMMANDS.zh-CN.md`。
