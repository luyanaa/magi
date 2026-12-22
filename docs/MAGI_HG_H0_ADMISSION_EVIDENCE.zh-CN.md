# MAGI-HG H0｜采集日、个体解剖与体积可用时钟补证

**不进入预测评分。** 沿用 `sub-01` 的 `ses-001` / `ses-002` 两份 `task-motor/run-01`。原生空间前缀门保持通过；原始入口 Schaefer-100 仍只有一份通过（98/100 和 100/100）。本轮没有读取体素、修正配准、重放 BOLD 或改动历史门。Blind-6 未读取、未重跑、未修改。

## 冻结与执行

[主补证协议](../results/magi_hg/h0_hcptrt_admission_evidence_v1_protocol.json)在读取证据前提交为 `2273604a5b`；[主账本](../results/magi_hg/h0_hcptrt_admission_evidence_v1_results.json)保留了所有裁决。`ses-002` 场图目录列出 17 对 EPI 对象与侧车，超过原先每会话 12 份 JSON 的 I/O 上限，主审计没有任选子集。[独立补充协议](../results/magi_hg/h0_hcptrt_admission_evidence_v1_supplement_protocol.json)在读取这些侧车之前提交为 `420054ca54`，只追加全部 17 份 JSON 和两份 BOLD 侧车的日期字段类型核验。主账本、受试者、原始对象、场图关联判据、百区门和预测门均未更改。

## 验收结果

### 采集日：仍不可核实

[官方 2026.12 目录](https://github.com/courtois-neuromod/cneuromod.all/tree/c7836cd0340c47967351fa32c26bffe2b26cef02/hcptrt)仍指向原 `hcptrt` 修订，不是新增日期来源。[CONP 2022](https://github.com/conpdatasets/cneuromod/tree/09627ffdeaeffc86dbc0447fecbea73d1807c69f) 与 [CONP 2020](https://github.com/conpdatasets/cneuromod/tree/39b26cabd49f8d81c3c4f5b0c47591b278616d04) 两个历史目录均能用 annex 大小和 SHA-256 绑定原来两份 BOLD。两版可读 `ses-001` 的精确行；`ses-002` 的历史扫描表对象在两版相同，两个公开布局均返回 `404`。该历史对象不同于[原始入口复验](MAGI_HG_H0_RAW_PREFIX_REPLAY.zh-CN.md)中原发布的缺失对象。两个缺失版本不是两次独立观察。

两份精确 BOLD 侧车都只有钟点格式的 `AcquisitionTime`，没有 `AcquisitionDate` 或 `AcquisitionDateTime`。未将会话编号、Git 日期、钟点、不同版本的时间行或解剖会话日期当作功能采集日。结论是未知，而不是同日或跨日。

### 个体解剖与场图：找到输入，未证明能在预测前使用

两份同人的去面部 T1w 目录项通过固定 Git 指针校验，并且能读取各自精确的 acquisition 行，但这是独立的 [CNeuroMod `anat` 数据集](https://docs.cneuromod.ca/datasets/anat.html)。解剖和功能数据的扫描字典相同，[`acq_time` 定义](https://raw.githubusercontent.com/courtois-neuromod/anat/98c1122f30bdcbc90f236eb92583f42a18281fd8/sub-01/ses-001/sub-01_ses-001_scans.json)只说明字段是采集时间，不证明共同脱敏日期轴，也不证明预测端已收到完成的结构像。[公开 sMRIPrep](https://docs.cneuromod.ca/contents/smriprep.html)用前两次解剖会话的 T1w 和 T2w 配准后平均；没有完整输入先于功能预测起点的证据，故不把该派生图当成因果锚点。

| 固定 run | 已阅 EPI 场图侧车 | 精确链接该 BOLD | 有序并已放行的输入 |
|---|---:|---:|---|
| `ses-001` | 9 | 0 | 未核证 |
| `ses-002` | 17 | 2 | 未核证 |

`ses-002` 的两份精确关联来自 `IntendedFor`，分别是 AP 和 PA 的 SBRef EPI。两份与 BOLD 同相位编码轴，彼此极性相反，且 `TotalReadoutTime` 均为正。扫描表缺失，不知道场图是否在 BOLD 之前完成采集和送达，未据此做畸变校正。`ses-001` 也有反向相位候选，但没有精确关联，不以文件名补配。逐条回执见[补充账本](../results/magi_hg/h0_hcptrt_admission_evidence_v1_supplement_results.json)。

### 体积时钟：确认名义采样，未证实完整体积到达

两份 BOLD 的 `RepetitionTime=1.49 s` 与原始头一致，两份侧车各有 60 个 `SliceTiming` 条目、均无 `VolumeTiming`。主审计在两份冻结会话的目录及功能目录内未找到匹配的时钟日志文件；[项目采集文档](https://docs.cneuromod.ca/contents/mri.html)说明任务和生理设备可记录扫描触发，但扫描触发和层采集时刻都不是接收端收到完整体积的时刻。补充执行中一次附带的 `ses-002/func` 目录请求未成功；时钟目录结论以主审计为准，17 份 EPI 侧车均已独立核证。没有可证的逐体积实时放行、缺帧或延迟日志，既有 `(i+1)TR` 仍只是离线重放制度。

## 解除阻塞所需的最少新证据

1. **采集日：** 需要数据发布方按两份固定 BOLD 路径和对象 SHA-256，提供同一脱敏时间轴下可核验的带方向日差。不需要真实日期，也不需要补其他人的数据。不再重复请求相同的公开 404 路径。
2. **个体几何：** 给出候选 T1w、适用场图及其派生变换的完整输入清单和预测起点前可用性；另锁定前缀配准复验，保留 100 区和每区 10 体素的门，检验个体几何与运动/畸变处理。不用全记录或同人后续结构扫描拟合早期参考。
3. **体积到达时钟：** 给出绑定 BOLD 哈希和原始帧号的接收端单调相对时标：完整体积首次到达、显式未到/迟到标记、与采集时基的同步关系和误差。如果项目没有保存接收日志，严格在线门继续 HOLD；可另立明确标为离线的协议，不能将名义 TR 重放升格为实测在线证据。

## 验证

用 Python 3.12.16、NumPy 2.4.6、SciPy 1.17.1、Nibabel 5.4.2 执行模块 `experiments.magi_hg_round.h0_hcptrt_admission_evidence` 和 `experiments.magi_hg_round.h0_hcptrt_admission_supplement`。H0 的两个新审计测试文件及两个原始入口回归文件共 **24 项通过**。独立核对了两个账本中的对象绑定、完整场图清单、字节回执、不可变旧门和日期字段脱敏；无原始绝对日期或体素留档。
