# 更新记录

## 首次实现

- 新增 CH-1 单步、native 3D paired-head pipeline 与独立 CLI，按冻结 origin、fit-prefix chart、candidate grid、temperature selection 和任务失败规则运行。
- 新增独立的 metadata/source preflight、确定性 oracle/仿射 chart 验证、恰好两个完整 NONPRODUCTION fixture 流程，以及要求独立新授权的 4-task real runner。
- 逐周期保存每个 outer fold 的两个头 NLL 与 `Δ_CH`；不跨记录/折叠合并，不采样预测，也不把 synthetic fixture 解释为 finite-fit 校准或真实数据 readiness。
- 在 real-run gate 中要求双 fixture receipt、readiness 与 deterministic proof 的路径/hash及完整任务证据链；real payload 解码审计逐记录如实保留部分成功，任务进度区分已启动、完成与未启动。
- 窄行为验证覆盖未来帧不进入两头输入、full-channel 合约、非正交 chart density/Jacobian 及旧授权边界。

## CH-1 四个实际 record-fold task

- 最终源 `719edc61e99b13710d2d8bb10923a08dd94dfea8e6a43de1a4d0d03ba62202ca` 下，6 个窄测试、metadata preflight、deterministic verify、两项完整 NONPRODUCTION fixture 与 fixture-gate smoke 均通过。工程复验使用原两条冻结 trajectory，不是新统计 replicate 或 FPR 校准。
- 按新独立 CH-1 授权（SHA `4793adad7967fbb623849fdbbb946c18347eadb037b334cd54b577568ab30d1f`；旧 CAL 授权未迁移），运行 `ch1_real_four_tasks_001`，顺序为 4/fold1、4/fold2、6/fold1、6/fold2；4/4 成功、0 失败、0 synthetic task。
- 命名服务 `ch1_real_four_tasks_719edc61`（PID 63332）exit 0；run 产物在 `runs/ch1_real_four_tasks_001/`。逐周期 `Δ_CH`、逐折 cycle-equal 汇总、所选模型与边界/迭代诊断见 `RESULTS.zh-CN.md`。
- 结论仅限这四个冻结任务中的探索性 native-3D 预测评分；不做跨记录/折 pooling、p 值、CI/CMI、物理记忆、闭合性或迁移主张。
