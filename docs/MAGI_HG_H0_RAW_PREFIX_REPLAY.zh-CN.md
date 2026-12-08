# MAGI-HG H0｜原始 BOLD 前缀复验

_固定原先两份运动任务记录，区分采集日、原始入口因果性和图谱空间质量。_

---

## 📋 冻结协议与数据范围

[协议](../results/magi_hg/h0_hcptrt_raw_prefix_v1_protocol.json)先提交为 `49aaccd644`，[执行代码](../experiments/magi_hg_round/h0_hcptrt_raw_audit.py)提交为 `8bf3616adb`。仍是公开同意的 `sub-01`、`task-motor`、`ses-001` 和 `ses-002` 各 `run-01`；不替换候选，不回填[上一轮账本](../results/magi_hg/h0_hcptrt_feasibility_v1_results.json)。绝对采集日期、原始体素、区域轨迹和中间图像不归档。[^1]

采集日先查原发布的精确 `_scans.tsv` 行；仅当原轴缺失，且 CONP 对照发布的两份原始 BOLD 都与冻结大小及 SHA-256 相同，才核验该对照发布的两条时间行。不跨发布混搭日期、不用 BIDS `ses` 或 Git 日期代填。[^2]

## 🔧 原始入口信息集

整件校验原始 BOLD，并独立匹配上一轮的前 65,536 字节回执。只分析前 40 个体积；用已交付的 `[4,16)` 体积拟合参考和掩码。体积按第 $i$ 帧在 $(i+1)\mathrm{TR}$ 完成的离线制度放行；保留第 7、19 帧不可用，不用它们更新校准或区域读出。

原生控制为校准掩码中的八个固定空间分块。另将独立的 TemplateFlow 人群 T2 和 Schaefer-100 通过**只用已交付校准图像的刚体配准**映射到原生网格。逐体积估计相对于固定参考的整数平移，以无环绕有效掩码读出区域。空间覆盖和掩码 Dice 是工程检查，不是个体解剖准确度证明；本轮不做层时校正、非刚体或磁敏感畸变校正，也不重跑 fMRIPrep。[^3]

分别把送入算子的体积流截断到 24/32 帧、在原始入口把后缀替换为 NaN 或大数、只替换不可用帧。各回放从头重建参考、掩码和 MNI 映射；比对区域值与有效位、运动位移、可用时刻和校准身份。同时要求已交付体积的增益扰动可见，且故意使用整段的非因果均值能被后缀审计检出。

## 📊 实测验收

[带哈希的结果账本](../results/magi_hg/h0_hcptrt_raw_prefix_v1_results.json)记录了两份原始输入。**原生空间的两份前缀均通过；完整 Schaefer-100 只通过一份，跨日资格仍未核实。**

| 冻结验收 | `ses-001` | `ses-002` |
|---|---:|---:|
| 原始 TR / 全记录体积数 | 1.49 s / 144 | 1.49 s / 144 |
| 用于重建各自参考的已交付体积 | 11 | 11 |
| 前 40 帧内完整的校准后原生读出 | 23 | 23 |
| 原生 8 区前缀检查 | 8/8 | 8/8 |
| Schaefer 支持区数 | 98/100 | 100/100 |
| 校准前景与变换后模板掩码 Dice | 0.7775 | 0.7477 |
| 校准后完整的 100 区读出 | 0 | 23 |

所有已比较的有限原生及图谱读出最大差均为 **0**，有效位、校准身份、运动估计及逻辑放行时刻也不变；两种灵敏度对照均有效。`ses-001` 的百区门未过是因为覆盖不足，不是已读出区域发生前缀变化。两份实测探针中，估计出的整数平移全为零；这不证明无真实头动，也不构成非零头动下的鲁棒性证据。

原发布与新增的 CONP 对照发布均可匹配 `ses-001` 时间行；后者的两份 BOLD 对象身份也与冻结版本完全一致。但两版的 `ses-002` 扫描表在允许的匿名路径下仍返回 `404`，没有两个同一日期轴的精确时间行。未认定同日或跨日，未换人、换 task 或换 run。

## 🔄 传输中断与接续

首次进程在 620 秒到时中断，只有 `ses-001` 的控制台摘要，没有可封存的完整数值账本。[接续规则](../results/magi_hg/h0_hcptrt_raw_prefix_v1_transport_continuation.json)先提交为 `44ceee1398`：按既有 URL 重取首份对象；第二份只取缺失的 86,230,055 字节，经 HTTP 206 严格范围检查后与保留前缀拼接。两份 gzip 完整 SHA-256 和原始头部摘要均核验成功，才做原样回放。续跑 26 次 GET，共接收 243,046,553 字节，其中原始影像新增 241,209,037 字节；不将单次续跑流量冒充两次进程的累计流量。接续没有更改数值算子，不算独立重复；中间影像和临时校准文件已清理。

## 🎯 进入预测前的条件

补 `ses-002` 原 run 的公开脱敏日期或相对顺序；另立协议验证个体解剖锚定、畸变与运动处理及真实体积可用时钟。必要时用仅在校准前缀可得的个体结构像和场图，不能用这轮结果事后放宽到 98 区。本轮没有预测分数、HRF 拟合或历史会话数效应，也没有把新算子的原始入口通过转写成 fMRIPrep 的上游因果保证。

## 📚 复现与验证

```bash
UV_NO_PROGRESS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 uv run --no-project --python 3.12.16 \
  --with numpy==2.4.6 --with scipy==1.17.1 --with nibabel==5.4.2 --with SimpleITK==2.5.3 \
  python -m experiments.magi_hg_round.h0_hcptrt_raw_audit
```

改动后 `test_magi_hg_h0_hcptrt_raw_prefix.py`（9 项）和 `test_magi_hg_h0_hcptrt_raw_continuation.py`（6 项）全部通过；另独立重算实际运行的输入绑定、每份记录的 8 次前缀对照、字节账本及分层裁决。Blind-6 未读取、未重跑、未修改。

[^1]: [CNeuroMod 公开数据政策](https://docs.cneuromod.ca/contents/access.html)；[CONP 原始数据目录](https://portal.conp.ca/dataset?id=projects/cneuromod)。
[^2]: [BIDS Scans file](https://bids-specification.readthedocs.io/en/stable/modality-agnostic-files/data-summary-files.html#scans-file)；[固定 CONP 对照目录](https://github.com/conpdatasets/cneuromod/tree/6ca540c2129073b4866b974c5b69d5f2dc989b3c)；[同目录 hcptrt gitlink](https://github.com/courtois-neuromod/hcptrt/tree/3470c8f6a12835a39c8ea7b358aa684cd0b32715)。
[^3]: [TemplateFlow 固定 MNI152NLin2009cAsym 图谱版本](https://github.com/templateflow/tpl-MNI152NLin2009cAsym/tree/c8b011287c385f4d1dbb20869e30359957045746)。
