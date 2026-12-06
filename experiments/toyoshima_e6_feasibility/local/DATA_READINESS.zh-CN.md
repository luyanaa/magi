# DATA_READINESS：E6 本地配置数据盘点

**结论：当前配置的本地 Toyoshima 数据不是 E6 数据，不能直接拟合或验证新的因果输入—输出规律。** 只找到旧的、已处理 YC2.60 比值和由样本级时序表生成的名义周期控制；没有可用的逐图像时间戳、命令事件时间戳、原始相机通道或鼻尖实测浓度。E6 协议本身仍标为 `FUTURE_DESIGN_NOT_COLLECTION_READY`、`animal_N=null`、`collection_ready=false`。本盘点未打开任何 `.npy` 神经数组、未拟合/评分、未做响应分析，也未进行物理采集或动物/硬件操作。

## 实际配置根与内容

`train.py::build_data_loaders` 将相对 `root` 解释为 `profile_path.parent / root`，并非按任意 home/disk 搜索：

| 配置 | 实际根（相对仓库） | 观察到的内容 |
|---|---|---|
| `configs/data/c_elegans_salt.json` | `../data_ladder/c_elegans_salt` | `manifest.csv`（24 条记录）；`calcium/*.npy`、ID 文本、`stimulus/*.npy`、`stimulus_trials/*.json`。源为 `cleandata_smoothened2`。 |
| `configs/data/c_elegans_unified_intervention_toyoshima.json` | `../data_ladder/c_elegans_unified` | 1,056 行统一 manifest、`merge_schema.json`、词表；`materialized=false`，按相对路径引用来源。该配置 `include_sources=["toyoshima_salt"]`，筛出其中 24 条 Toyoshima 记录。 |

Salt manifest 是 **24 条记录 / 21 个动物**；动物 15、17、23 各有重复记录，不能把 24 条当作独立动物或跨训练/held-out 拆分。记录 3、8、16、21 分别只有 3,000、2,450、4,600、3,900 帧，其余 20 条为 6,000 帧。统一 profile 不是 1,056 个同一测定的训练样本；它只选择上述 24 条 Toyoshima 来源行。

## 时钟与输入：记录表不是实测时序

Salt manifest 提供的是**逐记录** `fps`、`stimulus_first_frame`、`stimulus_first_s`、`stimulus_period_frames`、`stimulus_period_s` 等字段：`fps` 范围 3.69–5.720691；首个名义刺激起点为 row-clock 30 s（8 条）或 630 s（16 条），周期切换表值为 30 s。完整 24 行见同目录 `configured_data_inventory.json`。这些是从样本级时序表与帧数派生的 row-clock 元数据，不是每张图像的时间戳，也不是实际的命令跳变时间。

`data/stimulus.py::read_stimulation_timing` 读取的是每个样本的 fps、首个刺激帧、每 N 帧切换、周期数和时长；`data/ingest_c_elegans.py` 据此写出名义 `stimulus` 向量及 frame-index `stimulus_trials`。例如 `stimulus_trials/1.json` 开头是 `[[123,247],[247,370],…]`，它是帧索引区间，不是同步事件日志。统一 manifest 虽有供其他 source 类型使用的 timestamp/event 字段，但 Toyoshima 24 行的 `source_timestamp_start_s`、`source_timestamp_end_s`、`source_stim_event_count`、`source_stim_valid_event_count` 均为空（0/24）。现有 `source_lineage_review.json` 也明确记录没有独立逐帧时间戳、没有鼻尖浓度/递送延迟实测轨迹。

测量层面，`dataset/manifest.json` 与 `source_lineage_review.json` 将现有 Y 定义为已处理 YC2.60 YFP/CFP 比值，并记录中值滤波、异常值处理、线性去趋势、逐迹均值/标准差缩放等既有处理；这不满足 E6 的统一、因果、在线兼容 Y。局部配置根暴露的是派生数组，不是可按 E6 规则重新构造的原始双通道图像。

**时钟特别警告（按用户提供的 provenance 说明）：** 论文内部“6,000 steps ≈ 1,200 s”与“约 4 volumes/s”尚未调和；本工作没有重新审核该远程来源。不可拿论文四舍五入采样率充当实测图像时钟。上述 manifest 的逐记录 fps/帧位置信息也仍只能称作表内/row-clock 元数据。

## 分类与现有检查

- **exact E6-ready：0。** 无因果 Y、同步 image/command-event clock、变量 dwell 观测或可据此作 animal-disjoint source/held-out split。
- **仅凭当前配置根可做 raw/causal reprocessing：0。** 根内没有原始相机通道/图像；不能把旧 processed Y 事后改称因果观测。
- **legacy-only：** 已处理 YC2.60 比值记录；不作为 E6 新因果 Y 或独立复现。
- **nominal schedule only：** 25/50 mM 每 30 s 切换的名义输入、逐记录首帧/周期表值及其帧索引区间；不是鼻尖实测输入或事件时间日志。

已存在的 `command_design_validation.json` 报告 31/31 项**命令/滤波算术**检查通过，`independent_design_validation.json` 报告 31 项独立设计/元数据算术检查；这不是实际记录时钟或生物数据预检。`build_window_plan.py` 明确只构造 E5 的 metadata-only 窗口计划，不是 E6 acquisition/data preflight。此次实际执行的是只读 `.venv/bin/python` 标准库探针：读取两个配置、CSV manifests 及 Toyoshima 时间字段，生成 24 行表并核对统一 manifest 的 timestamp 字段占用；不读数组。一次较宽的递归文件盘点命令在 30 s 超时，随后以有界 manifest-only 探针完成；未重跑已知的 HEAD 403，也没有任何网络请求。

## 最小可运行 E6 计划（仅在前置条件满足后）

1. 先做同 assay、同因果处理管线 pilot：保存原始双通道数据、固定 QC/有效性规则、同步记录每张图像时间戳和每次命令浓度转变时间戳；验证时序、支持、batch/day 波动及前缀到后缀 QC。不能以名义帧率替代时钟同步。
2. 先由人类确定主对比的精度/最小效应与动物数、并行组随机化/batch 可行性及适用的动物/机构 oversight；协议没有可据以自动补出的 N。
3. 每只动物一条连续 960 s 记录：统一周期前缀 420 s（warm-up 0–240 s、仅用 `[240,360)` 做群体均值/SD normalization 与目标校准、guard `[360,420)`），然后一个 540 s suffix。所有 schedule 使用 `protocol.json` E6 冻结数组，不看 held-out 结果改动。
4. 按动物完全隔离 source-training 与 held-out；每只动物只接收一个 suffix。source β 与周期 clock 只用训练动物拟合并冻结；held-out 校准在 suffix 前结束并冻结。依据同步 command events 分段精确积分 `[u,f1,f3,f10,f30]`（τ=1/3/10/30 s，ridge 0.001），滤波状态跨全程连续。
5. 首要只比较 held-out suffix `[0,120)` 的 `input_gain` 与 frozen phase/clock；`[120,540)` 单列为次要长时程描述。`offset_only` 固定 g=1 且含输入，不得称作 no-input。任何实际采集/动物/硬件动作仍需真实接口及适用审批；本次未执行。

机器可读的完整路径、逐记录 fps/首刺激帧/周期表、时钟缺口及分类见 `experiments/toyoshima_e6_feasibility/local/configured_data_inventory.json`。远程 Figshare/PMC 文件清单和原始通道/时间可用性由 public-provenance 工作流另行处理；此报告只结论于实际配置的本地根。
