# MAGI-HG H0｜CNeuroMod 单人同任务跨日可行性

_一个公开同意对象、两份冻结运动任务记录；仅做工程验收，不做预测评分。_

---

## 📋 协议和执行范围

[冻结协议](../results/magi_hg/h0_hcptrt_feasibility_v1_protocol.json)提交为 `b2d6ade9ca`，早于采集时刻核验和影像读取。[检测器](../experiments/magi_hg_round/h0_hcptrt_feasibility.py)提交为 `49cfb17803`。候选固定为 `sub-01`、`task-motor` 的 `ses-001` 与 `ses-002` 各 `run-01`，不按图像、日期或结果替换候选。仅用 CNeuroMod 公布的开放同意范围及 CONP 匿名源；绝对采集时刻、影像和区域时间序列不归档。[^1]

从各自 `_scans.tsv` 精确匹配 raw BOLD 相对路径，核对原始侧车和 NIfTI 头的 TR、相位编码方向及帧数。会话编号不是采集日期；`N×TR` 是采样窗口覆盖时长，不是首末帧间隔，也不是通过质控后的可用时长。[^2]

只把 TemplateFlow 的 `MNI152NLin2009cAsym` Schaefer-100 七网络标签用最近邻映射到各自固定的导数网格；每区至少 10 个标签体素。按帧求固定体素均值，要求所有区值有限且每区至少半数固定体素非零；连续可用门为每份记录 120 秒。不把这个覆盖检查当成运动质控或可用性生理证明。[^3]

## 📊 实测验收

[不可覆盖的结果账本](../results/magi_hg/h0_hcptrt_feasibility_v1_results.json)封存于 `ba69516c7c`。**两会话的离线投影、TR 和连续时长通过；跨日资格未核实，严格因果评分未启动。**

| 冻结检查 | `ses-001` | `ses-002` |
|---|---:|---:|
| BIDS / 原始头 / 导数头 TR | 1.49 s | 1.49 s |
| 原始头 / 导数头帧数 | 144 / 144 | 144 / 144 |
| 相位编码方向 | `j` | `j` |
| Schaefer-100 标签 / 最少体素 | 100 / 400 | 100 / 400 |
| 最长连续满足覆盖的帧数 / 时长 | 144 / 214.56 s | 144 / 214.56 s |
| 两个截点的导数入口最大绝对差 | 0 | 0 |

两个导数对象的整件摘要均校验通过；原始 BOLD 仅分别取 65,536 字节的 HTTP 206 范围来读 NIfTI 头，不做整件摘要或原始体素分析。入库账本共 31 次 GET（含 4 次指针预检）、752,488,104 字节，低于预锁的 52 次和 1 GiB。

`ses-001` 精确匹配到唯一含完整时间戳的 run 行；`ses-002` 的 Git 指针和字段说明可读，但指向的 9,204 字节 `_scans.tsv` 在已声明和兼容的 CONP 路径均返回 `404`。独立补查固定 Git-annex 登记版本：该键有两条在库记录，均未映射到 CONP，也无登记的 Web 位置。未探测非公开端点。**这是公开日期证据缺失，不是证明两次同日。** 本轮不换 run，也不把会话编号、文件时间或发布日期当采集日期。

## 🔧 因果性判定口径

局部门只覆盖输入已在 MNI 网格后的百区投影：逐帧计算，真截断重放，固定第 4/16 帧前缀，并以 NaN 和大数扰动后续与不可用体积。比较值及有效位；前缀下标从零开始并使用半开区间。

发布元数据标注 fMRIPrep 20.2.5；锁定两份运行脚本均显式使用 `--ignore slicetiming`，不能把切片时间校正当作这两份输出已证实的泄漏来源。该事实也不能证明上游的 BOLD 参考、掩码、运动/空间配准和体积放行时刻只依赖预测时已见数据。严格门需要从原始/等价上游输入做前缀重放，不用下游通过替代。[^4]

## 🎯 下一道门

- 先补 `ses-002` 这条精确 run 的公开脱敏采集日/相对顺序或同一摘要的扫描表；如需另起配对协议，先做只读的采集日和方向元数据预检，再锁新配对，不回填 v1。
- 独立验证仅由前置结构像及已到达校准体积确定的参考、配准和掩码，并为完整体积定义可用时刻；从原始入口重跑截断与扰动。通过后才冻结等分钟预算，分别评仅神经历史、仅扣历史任务锁相后的残差和已知设计输入。当前没有拟合 HRF、计算技能分数或检验历史会话数收益。

## 📚 复现命令

```bash
UV_NO_PROGRESS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-project --python 3.12.16 --with numpy==2.4.6 --with scipy==1.17.1 \
  --with nibabel==5.4.2 python -m experiments.magi_hg_round.h0_hcptrt_feasibility
```

运行器不会覆盖已经存在的冻结账本。`test_magi_hg_h0_hcptrt_feasibility.py` 11 项均通过，覆盖同日/倒序、缺失/坏格式/重复时间行、毫秒时间单位、帧数与方向不一致、空间轴反转、不可用帧、拒绝整件回退及摘要不匹配。另通过磁盘映射 NIfTI 的完整投影与有效连续时长检查，并独立重算实测账本的帧数、时长、前缀差和传输上限。Blind-6 未读取、未重跑、未修改。

[^1]: [CNeuroMod 数据访问](https://docs.cneuromod.ca/contents/access.html)；[CONP 公开数据目录](https://portal.conp.ca/dataset?id=projects/cneuromod)。
[^2]: [BIDS Scans file](https://bids-specification.readthedocs.io/en/stable/modality-agnostic-files/data-summary-files.html#scans-file)；[冻结版 hcptrt 原始目录](https://github.com/courtois-neuromod/hcptrt/tree/e5e6a21c93f1dff5dd4955add6a7b1279d721641)。
[^3]: [TemplateFlow 固定 Schaefer-100 标签](https://github.com/templateflow/tpl-MNI152NLin2009cAsym/blob/c8b011287c385f4d1dbb20869e30359957045746/tpl-MNI152NLin2009cAsym_res-02_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.nii.gz)。
[^4]: [fMRIPrep 发布说明](https://github.com/courtois-neuromod/hcptrt.fmriprep/blob/563524479924e740e0abb78bddb674e5e56d66ed/dataset_description.json)；[20.2.5 BOLD 参考工作流](https://fmriprep.org/en/20.2.5/workflows.html#bold-reference-image-estimation)；[会话 001 脚本](https://github.com/courtois-neuromod/hcptrt.fmriprep/blob/563524479924e740e0abb78bddb674e5e56d66ed/code/fmriprep_study-hcptrt_sub-01_ses-001.sh)；[会话 002 脚本](https://github.com/courtois-neuromod/hcptrt.fmriprep/blob/563524479924e740e0abb78bddb674e5e56d66ed/code/fmriprep_study-hcptrt_sub-01_ses-002.sh)。
