# B1 pipeline 准备性核对

_只读检查当前 pipeline/data 源码；不是正式 Gate 1，不运行 pipeline、真实预检或训练。_

---

## ❌ 阻断性源码问题

`pipeline.py#D9EB` 的 `run_fold` 在 `for head in FIT_HEAD_IDS:`（824 行）后，825–827 行出现 12 空格缩进的失败分支，但其前没有控制条件；828 行的 `try` 又回到 8 空格。静态读到的完整局部片段中没有 `if head not in selected_configs:`（对 `selected_configs` 的搜索也没有该守卫）。这段缩进结构无法解析为合法 Python suite，因此当前 pipeline 无法导入/执行；需修复后再进行任何 pipeline synthetic 验证。没有运行编译器或测试。

## 📋 其余静态契约核对

- **阶段隔离与权重：** `_build_stage` 用 stage 的 fit-cycle frame 区间拟合 PCA chart；fit/cal/val 或 fit/cal/test origins 分片分离。GMM/Ridge grid 仅以 fit slice 拟合，cal slice 选 native 温度，validation 选模型配置，final fit 重拟并用 final calibration 重选温度。`cycle_balanced_weights` 按每个 fit cycle 等总权重。PCA chart 随后 transform 全帧，但拟合参数仍只来自 fit frames。
- **候选网格：** `production_profile` 从冻结协议构建完整 `K={1,2}`、5 个 `η`、9 个 Ridge `λ`、81 个温度及 8×16 sampling profile；synthetic profile 明确缩减并标记 `synthetic_only`。GMM selection tie key 为更小 K、再更大 η；Ridge 精确并列取更大 λ。实际 pipeline 执行尚未验证。
- **输出/参考与组合：** `target_2h` 明确为 `(x₂,x₁)`；full-Y GMM/Ridge 用 `Y_t + D_2h`，nested GMM 用 `[Y_t,x₋] + D_2h`，没有把 `x₀` 重复加入。一步 composed NLL 是两个已校准 native kernel 的链式 log density；抽样先出 `x₁`，再以 `(x₁,x₀,D_later)` 预测 `x₂`，复用一步温度，不见 composed 6D covariance 或 2h temperature。
- **失败与跨折部分量：** candidate 与 per-head 错误均留 audit/status；单个候选可失败而其它预注册格仍参与选择。`_fold_failure_outputs` 区分无起点与数值失败并产生 null 指标；`_aggregate_risk` 报告实际 denominator，并把不完整汇总标为 `partial_valid_only_descriptive`。这些是静态路径观察，未执行故障注入。
- **Replay：** `replay_fold` 从参数 JSON 重建模型、读取保存的 held-out stage arrays，再调用评分路径；代码不拟合或重新校准。真实 replay 的确定性和产物写/读流程尚未运行。
- **数据边界：** `data.py#F36A` 的 `inspect_record` 对完整文件做 SHA-256、用 `np.load(..., mmap_mode="r")` 读取 NPY header、读 labels/manifest/trial metadata；未索引或转换神经/刺激数值。它声明不解码 numeric payload。`load_real_arrays` 重新核对当前 metadata 与预期 preflight 后才对 signal/stimulus 调 `np.load` 解码。当前 round 源码搜索只找到 loader 定义，CLI 调用者/授权顺序尚未落地；loader 自身没有 execution-release/readiness 判断，必须由未来 CLI 在调用前强制 affirmative manifest/release guard。此处未调用 inspect 或 loader。

## 🔒 结论边界

本轮只保留上述源码事实；未重读旧 research roots，未触碰 Main 已报的 PIT/log-weight 缺陷，也未执行 synthetic pipeline、CLI、metadata preflight 或真实 payload 读取。先修复 Python 解析阻断，并待完整 CLI/合成证据后统一 Gate 1。