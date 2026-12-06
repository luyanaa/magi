# Phase B 独立数值复核

**Gate 2：通过；未发现材料性偏差。** 本审查只核实已完成的冻结拟合与预测分数，不作科学 winner 判断。

## 运行与对象身份

- 审查器解析修正：首次检查误把 cache JSON 的嵌套 `model` 参数对象当成顶层模型名；改为用 family-name 参与重算的 SHA cache key 验证模型身份后，完整只读 oracle 再跑一次。最终探针 `exit_code=0`、`issues=0`；生产代码、cache、拟合及 `results.json` 均未修改。

- 完整拟合：`receipts/full_fit_execution.json` 记录 `exit_code=0`、`status=completed`，运行 `789.401` 秒；使用 repo-root cwd 与绝对 round `runner.py fit --gate1` argv，精确 argv/cwd 见 review JSON。fresh verification 在拟合前执行冻结设计与全文件输入 SHA-256 检查；执行收尾确认 code hashes 未变。
- `results.json` SHA-256：`10e64e0daaf0aad57c7960427e362346e814ca9866b77f4d5d044aef37107544`；fit receipt SHA-256：`6e3a007fedabe8ad9b31e1ea4fb069d0f3c12dac7d52ae8015fa9a1a777ca784`；execution receipt SHA-256：`fc98afeb83048a0f7cb88b770cbaacb688b5677e7736f360a6f33b456eebb60`。
- 协议 SHA-256：`68375a5cdb915399c7b609a0732fcd680a105783549a3ca76a7989ecd3a46c49`；freeze manifest：`16768eee31976a3b3024ba106908b21ab84698356d8078494b5f47ff56f0b625`；design：`e3e4bcb9cabfcefa04f32a8bd64b5065d9e75d239e94d4b79fa1cc8ce1e3a5ff`；input identity：`b6d5cfe7cd179c25a65746dd6fbe93e17bca0da408d8371c2dc0329e592a9536`。
- Gate 2 实际命令（repo root）：`.venv/bin/python -B experiments/toyoshima_mode_transition_round/review/phase_b_oracle_tmp.py`；oracle SHA-256：`4d422a8fefeec3312d56a5d19b69ce39e601c2ce57f8afe8bbd8bf2068044b95`；用时 `480.65 s`；最终 `exit_code=0`、`issues=0`；Python 3.11.17 / NumPy 2.4.6 / SciPy 1.17.1，macOS 27 arm64。该只读进程未拟合、未调用生产评分函数、未联网。

## 独立复算方法与实施

对 20 个记录槽的 20 个 signal `.npy` 与 20 个 `calcium_ids/{id}.txt` 标签文件先核对完整文件哈希，再重建冻结 float64 窗口几何、支持边界、原始 processed-ratio `Z`、prefix `G`、固定源/目标权重及源端 scalers。按 outer unit 加载并检查 `selected_models` 指向的 57 个精确 cache JSON、精确有序 `source_records`、pool/AN、rho/eta、input/code identity 与重算 SHA job key；外层 target animal 未进入训练源池。对 2,905 个 inner cache 单元重建 source scalers/weighted joint LL，并独立重算 665 个 LOAO candidate aggregate scores 与 frozen tie rule。

评分直接由 serialized fitted parameters 进行独立 SciPy Cholesky/solve/logsumexp 复算：conditional posterior log-weights、conditional mean/covariance、原坐标 output Jacobian；`P` 用 `Y-g-rho*d` 并按单位 Jacobian 平移。MSE 用精确 mixture mean。Coverage 用冻结 64-step Gaussian-CDF bisection/brackets，并逐 animal、逐 unit 重算 integer counts。所有 3 模型各 1,176 行均复算，未筛除任何有限极端分数。

## 数值结果

- 全支持：17 animals / 19 animal×AN units / 19 supported records / 1,176 rows；每个模型 NLL2 和 MSE2 均为 1,176/1,176 finite。唯一预先 unsupported 槽是 record 24（缺 RIMR）；record 23 仍支持，animal 23|AN0 的 R=1。20 槽几何、状态与权重分母见 JSON `source_and_support.record_ledger`。
- 主对比按固定全球 17-animal 权重直接复算：`delta_mode = -0.539507963849887`；producer 同值；17 个逐动物均值均通过核对。`delta_MSE2 = -0.30440288912790625`，独立复算与 producer 一致。
- secondary `P−Mb = -0.635734228017104` 与 `Mt−P = 0.096226264167217`；由逐行独立回放验证的分数按同一冻结权重重聚合，与 producer 差异不超过 `1.1e-16`。选中的 P：rho=0.75（10 units）、1.0（9 units），所以 P 本身是动态对照，不是无动态 null。
- 最大绝对数值残差：所有检查 `7.11e-15`；NLL2 行级 `1.33e-15`，MSE2 行级 `1.78e-15`，source scalers `6.22e-15`，inner candidate scores `2.22e-16`，coverage values `3.89e-15`。覆盖率对每个模型×水平×通道均为 1,176/1,176 有效行、0 missing；固定权重覆盖值如下，animal/unit 的全部 exact counts 在 JSON `coverage.exact_by_animal_and_unit_counts`。

| 模型 | central 50% RIMR | central 50% RMED | central 90% RIMR | central 90% RMED |
|---|---:|---:|---:|---:|
| Mb | 0.505075 | 0.499573 | 0.894447 | 0.893339 |
| Mt | 0.645177 | 0.543635 | 0.924731 | 0.895759 |
| P | 0.613909 | 0.547844 | 0.899306 | 0.899547 |

## Cache、CV 与 starts

83 inner pools / 2,905 cache cells / 665 candidate scores / 19 outer pools / 57 selected outer model JSON 全部成功。8 seeds 0–7 × 2,962 fitted cells = 23,696 个已记录 start；533 个在 500-update cap 记为 `not_converged`，0 invalid，23,163 converged。最终迭代仍按协议进入有效性与 source LL / 选种检查；每个 selected seed 符合最大 source weighted joint LL 与 exact-tie lowest-seed 规则。精确外层 JSON 路径、key、AN、pool、ordered source records、rho/eta 逐项列于 JSON `fit_cache_cv_and_starts.selected_outer_json_cache_references`。

## 解读边界与限制

- AN 内描述性表未用于构造全局主对比；不可把 11/19 与 8/19 当作独立分层权重拼接，因为 animal 15、17 同时含两个 AN。全局主结果是直接按 frozen 17-animal weights 从 1,176 行重算。`report_stats.json` 与报告草稿不是评分输入。
- 这些结果只描述冻结 conditional-density 预测策略的 held-animal 表现。没有 p 值、区间、bootstrap、permutation 或 effect threshold；不识别因果、神经机制或真实 unconditional future law。K=2 是统计混合成分数，不是生物 regime。
- cache 记录了每个 start 的 seed/status/iteration/source-LL 与 selected 参数；未记录所有未选 EM start 的参数张量。因此审查核对了所有 start 状态/上限/选种一致性，未独立重拟合每个 EM start。除此限制外，未见 Gate 2 材料问题。
