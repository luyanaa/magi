# B1 状态闭合区分校准设计

_状态：`DESIGN_ONLY_NOT_RUN`；用于区分有限估计/正则化带来的评分差异与真实局部状态闭合，不是执行授权。_

---

## 📋 设计范围

本目录仅新增两张按序执行的合成方法校准卡及其机器可读协议。当前 `execution_release=false`：不生成轨迹、不拟合、不解码真实数据、不 replay、不做实验；不改动既有科学根目录、数据、代码、readiness 或参数。本设计只读取 stimulus 身份元数据，不加载任何 stimulus 数值 payload；设计不是预注册，也没有任何控制结果已观测的含义。

已完成 B1 真实比较的 `state_composed_2h` 和 `state_direct_2h` 都条件化于同一候选状态 `S_t=(x_t,x_(t−29))`。因此已有 composed−direct 的 held-out 分数差不是 older-history 消融；较优分数也不意味着分布相等或半群/CK 等式成立。这里的目标是先用已知真值校准这类分数差能否由估计、正则化、温度校准及候选选择产生，再用一个单独构造的隐藏旧历史对照检查诊断灵敏度。[B1 结果与解释边界](../toyoshima_state_kernel_b1_round/RESULTS.zh-CN.md)

```mermaid
flowchart LR
    accTitle: B1 calibration sequence
    accDescr: Two ordered synthetic controls distinguish finite-estimator score gaps under exact closure from score gaps caused by a deliberately omitted older lag; neither result alone decides real-data closure.

    card_one[🧪 B1-CAL-1 closed positive control] --> gate{🔍 Oracle identity verified?}
    gate -->|Yes, after separate release| card_two[🧪 B1-CAL-2 older-lag negative control]
    gate -->|No| stop_node([🛑 Stop; preserve failure])
    card_two --> report[📊 Report per-template simulation distributions]
```

## 🎯 两张卡回答的问题

| 顺序 | 卡片 | 受控真值 | 主要区分 |
|---|---|---|---|
| 1 | `B1-CAL-1` | 由四个已保存 `state_h` K1 模型各自构成的稳定、受驱动 VAR(2) 宏步 DGM | oracle 两步 composition 与 direct truth 完全相同；固定 `η=0.05` 的总体矩估计/期望校准偏差与有限样本原始主配对选择流程分开报告 |
| 2 | `B1-CAL-2` | 29 个交错链上的 lag-3 残差过程，`λ∈{0,0.5}` | 两臂的一步 `S_t` 条件律与 `S_t` 边际相同；`λ=0.5` 的两步 direct truth 依赖 `x_(t−29)`，因此 oracle composition 有解析可算的正风险差；另有只比较随机 6D target 的纯解析增广 9D 真状态恢复检查 |

两个卡片都只覆盖预先声明的合成 DGM、观测映射、输入路径、四种记录/折几何和候选主配对。它们不包括完整 B1 七头比较，也不替代 full-current-channel、state-plus-current-channel、Ridge 或 clock 强参考；不能从合成弱参考推导真实历史收益或生物状态闭合。结果按模板、记录、外折和测试周期保留，不跨记录/动物合并，不设“一项通过即全局通过”或“所有指标必须获胜”的规则。

## ⚙️ 执行边界与来源

- 主配对子程序沿用冻结 B1 的 `state_h`、其派生 `state_composed_2h` 和 `state_direct_2h`：stage-specific train-prefix PCA3、cycle-equal fit weights、原两折 inner/final 几何、共同 stride-1 support、K/η/T 网格、校准、验证选择、final refit、精确 joint NLL、ES/ED 采样及原失败状态。两卡按 record 共用原 B1 已存 stimulus 数组，不以 `sin(φ)` 重建；路径、元数据指针和 SHA-256 见实验卡与机器协议。所有 `ΔNLL=NLL_comp−NLL_direct`。已知输入路径的第二步必须使用 `D(t+29)`，不是重复 `D(t)`；joint-density 第二因子可用 query `x1`，自由生成则必须使用采样的 `x1`。它是明确标记的 **main-pair subprocedure**，不是 full B1。
- 模拟采用 6000 个原生帧、`h=29`、每条记录各自的原 cycle edges；状态递推在 29 条 `r+29k` 交错链上定义，不能把 native-frame VAR(2) 误当成 `(x_t,x_(t−29))` 的闭合模型。全部起点仍是密集 stride 1；6000 帧不是 6000 个独立宏步。
- noiseless `Y=Lx+μ` 仅把三维合成潜变量嵌入 83/58 个通道；`L` 由对应保存 PCA chart 构造且列满秩。合成数组为 float64，重新拟合 PCA 只使用该阶段 fit-prefix。不得对真实数据做平滑、去趋势或额外传感器扩散。
- 四个固定 DGM 模板只读取相应参数 JSON 的 `fit_heads.state_h`、final temperature 和 `pca_chart`；每个模板只配其同编号 outer fold，不跨折复用为另一 DGM。刺激数组身份以 `metadata_preflight.json` 的 `record_preflights["4"|"6"].source_identity.inputs.stimulus` 为权威；未来获准执行时按其 project-root 相对路径及现有 `DATA_ROOT/"stimulus"/f"{record_id}.npy"` 约定读取原数组值，不重建、不插值或重采样；本设计未加载数组。参数源 SHA-256 和 JSON pointers 在[实验卡](EXPERIMENT_CARDS.zh-CN.md)及[`protocol.json`](protocol.json)中列明；全部源文件只读。
- 两个 `K` 设置（`I_29` 与 `0.95^|r−r′|`）只作为宏步索引 residual stationarity/correlation bracket，不能宣称 native one-frame 平稳或等效真实 calcium 相关性。`R=100` 是方法校准重复数，不是生物学 80% power 或尾部精度承诺；完整 synthetic dataset 才是独立重复单位。

## 🚫 判读边界

`B1-CAL-1` 的 oracle 零 gap 是数学实现门，不是科学验收；所有 oracle log-density 检查的绝对浮点容差固定为 `1e−10` nats，不能解释为科学等价界。正则化 K1 的总体期望 excess risk 若非零，是固定收缩/温度流程的非消失总体偏差，不随样本数趋于无穷而消失；population K1 也不替代 finite K1/K2 candidate selection，且不声称严格可加 bias–variance 分解。有限 origin/cycle/replicate 的 excess score 是样本分数差，可为负，不作为逐条非负 KL 门。K2 拟合初始化 seeds 固定沿用 B1 的 `0..7`，每次 fit 不变；card/template/replicate/arm namespace 只用于 DGM generation 与 forecast-MC 流，不重哈希拟合 seeds。C2 对每个匹配 template/fold/K block 固定跨臂 `g=mean_R(ΔNLL_.5)−mean_R(ΔNLL_0)` 及独立臂 MCSE；`R=100` 的最坏 `0.05` 频率 MCSE 仅适用于单臂频率，不套用到跨臂差。跨臂不设统一赢家阈值，且 `g` 不保证等于 oracle 差或仅反映生物状态效应。绝对 NLL 不跨 chart 池化，ES/ED 只作各臂内部诊断。若 C2 任一完整预定 contrast 不可估，标记 `not_estimable`；局部可用子集仅作描述。`B1-CAL-2` 若能分开 oracle 两臂，只证明该诊断在所声明设置下可辨；若分不开，只表示该设置下诊断灵敏度有限，不证明真实记忆不存在。模拟 Monte Carlo 区间只描述模拟方法误差，不是神经科学总体区间。

## 🔗 文件导航

- [数学实验卡与输出/判读约定](EXPERIMENT_CARDS.zh-CN.md)
- [机器可读协议](protocol.json)
- [不可变 B1 模型协议](../toyoshima_state_kernel_b1_design/model_protocol.json)
- [已存 B1 训练/测试结果与解释边界](../toyoshima_state_kernel_b1_round/RESULTS.zh-CN.md)
