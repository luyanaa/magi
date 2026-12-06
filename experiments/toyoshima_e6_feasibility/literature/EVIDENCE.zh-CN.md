# E6 文献与公开数据可行性证据

**范围。** 这是围绕 E6 的小范围公开证据检索，不是系统综述或全网无数据证明。原始公开响应、查询键、HTTP 状态、字节数和 SHA-256 见同目录 [`retrieval_manifest.json`](retrieval_manifest.json)；EPMC 正文 XML 原件及相关节摘录也已保存。E5 结果、既有实验数组与本地神经信号未发送到外部服务。

## 结论先行

- 本轮核验的公开记录没有给出一个已验证、可直接替代 E6 的同 assay 数据包，同时提供新因果 YFP/CFP、每帧图像时间戳和实际命令事件时戳。**这只描述已检查记录，不声称全球不存在合适数据。**
- Toyoshima 本文确认了 25/50 mM、每 30 s 换液的 60 s 周期刺激及其全局预处理；论文和 Figshare 元数据没有展示逐帧图像时钟与实际命令事件日志。论文中的旧处理信号不能代替 E6 所要求的新因果在线兼容 Y。
- 新查到的 Bokman OSF 档案只有一个公开 ZIP 清单；论文是一次 ON/OFF 阶跃，不是多次非周期换挡。Xue 2025 的官方 Source Data Excel 可直接取回，但其公开交付形态是图/统计源数据工作簿；工作簿元数据列出 FIG 与 statistics 工作表，没有公开的原始通道/事件日志清单。两者都不能据此视为 E6 等价输入输出数据。OSF ZIP 内容未下载检查；Xue 工作簿只看了工作表名称，没有分析其结果值。
- E6 仍是针对“有限因果输入预测器能否在新驻留时序迁移”的唯一具体生物实验路径；现有协议仍标为未来设计、非 collection-ready，动物 N 为空。可先由父级 GO 执行本目录中的无神经输出命令几何审计；该审计只测试有限输入特征与 60 s 时钟空间的几何分离，**不是 E6 结果，也不是神经迁移证据**。

## 可核验的论文与主张边界

证据等级：**FT** = 已读取正文，定位到小节；**META** = 仅书目/API 元数据；**MANIFEST** = 只读取公开数据平台文件清单，不代表下载或检查了档案内容。

| 来源与正文定位 | 支持的事实 | 不支持 / 对 E6 的限制 |
|---|---|---|
| **Toyoshima et al. (2024)**, *Ensemble dynamics and information flow deduction from whole-brain imaging data*, PLoS Comput Biol 20:e1011848. [DOI](https://doi.org/10.1371/journal.pcbi.1011848) · [PMC10942262](https://pmc.ncbi.nlm.nih.gov/articles/PMC10942262/). **FT**：Materials and methods → “Image acquisition”, “Pre-treatment”, “Data availability”。 | 成像液在 25 与 50 mM NaCl 间每 30 s 切换，名义周期 60 s；图像速率写作约 4 volumes/s。Pre-treatment 对 YFP/CFP 比值做平滑/异常点处理、漂白趋势处理与逐迹线缩放。这核实了刺激名义周期和旧测量处理契约。 | 这些方法段没有提供逐帧时戳或实际控制器事件日志，也没有展示逐帧鼻尖浓度测量。全局/整迹线预处理与 E6 新记录的因果在线兼容 Y 不可互换；文中全脑 motif 不是 ASE 单神经元的输入核。不能由本文直接识别 E6 的滤波系数或确认 60 s 之外的迁移。 |
| **Suzuki et al. (2008)**, *Functional asymmetry in Caenorhabditis elegans taste neurons and its computational role in chemotaxis*, Nature 454:114–117. [DOI](https://doi.org/10.1038/nature06927). **FT**：Results 中 dose-response / maintained-step 段；Methods Summary。 | ASE 对首选盐变化有瞬态 ON/OFF 响应，幅度随阶跃幅度呈饱和；成像使用 YC2.12。支持把“纯标量线性增益”当作受限假设而非事实。 | 没有提供 E6 所需的多切换时序、精确逐帧输入/事件时间戳或可直接迁移的 YC2.60 系数；瞬态描述不等于已知指数时间常数。 |
| **Kato et al. (2014)**, *Temporal responses of C. elegans chemosensory neurons are preserved in behavioral dynamics*, Neuron 81:616–628. [DOI](https://doi.org/10.1016/j.neuron.2013.11.020). **FT**：Results → “Linear temporal filters describing AWC and ASH sensory neurons”；Experimental Procedures 的染料测量段。 | 对 AWC/ASH，作者逐帧测量刺激通道中的 fluorescein，并把该信号用作气味浓度代理；这是可实际测量输入通道的方法先例。 | 研究对象不是 ASE/NaCl；不能把 AWC/ASH 参数迁移给 E6，也不提供本项目同 assay、带命令事件时钟的公开数据包。 |
| **Bokman et al. (2024)**, *Intricate response dynamics enhances stimulus discrimination in the resource-limited C. elegans chemosensory system*, BMC Biol. [DOI](https://doi.org/10.1186/s12915-024-01977-z) · [PMC11328493](https://pmc.ncbi.nlm.nih.gov/articles/PMC11328493/). **FT**：Methods → “Imaging the chemosensory system”；Data availability。 | 论文报告 2.5 min 成像、30 s 光适应、一次 1 min ON 与一次 1 min OFF（刺激在 30 s 加入、90 s 移除）；约 1.5 volumes/s 的采集数据统一插值到 2 Hz。刺激中的 rhodamine 用于核验切换。 | 单次 ON/OFF 不足以识别 E6 多切换的因果滤波/时钟分离；rhodamine 核验切换不等于测得鼻尖浓度。记录条件与 E6 的 YC2.60 assay 不同。公开 OSF 档案内容未检查，不能假设其包含或不包含逐帧时间戳。 |
| **Borghesi et al. (2025)**, *On Sufficient Richness for Linear Time-Invariant Systems*, arXiv:2502.04062. [arXiv](https://arxiv.org/abs/2502.04062). **FT**：Abstract；Introduction 的 PE/Willems finite-data WPE 区分（正文提取 lines 25–32）；Sec. II-B, Defs. 5–6。 | 正文明确区分 classical PE（固定长度的 moving windows 上、对所有时刻均有一致正能量下界）与 Willems 的 finite-data WPE（有限数据矩阵的 spanning/rank 性质）。本卡只审计一个**预先指定有限时窗**的命令特征 Gram/rank，是该时窗的设计几何，不验证 classical PE 的全时域 moving-window uniformity；也不自动构成 Willems WPE 或 LTI 参数收敛结论，除非另行满足并证明相应回归量/定理条件。 | 该数学文献只作指定回归量几何的动机，不提供神经识别定理。有限窗 Gram 满秩不保证系数精确、输出可检测、动物间迁移或生物机制成立；E6 连续输入/实际采样也不应被误写成本文模型类的通用保证。 |

以上 FT 来源使用本目录新取得的 Toyoshima/Bokman EPMC 正文；Suzuki、Kato 与 Borghesi 的正文摘录来自仓库既有、已核阅的公开全文提取。书目记录与本轮原始 API 响应在 manifest 中区分保存。

## 实际公开数据候选与时间/通道缺口

### Toyoshima / WormTensor（最接近主题，但不是新的独立 E6 数据）

- Figshare [10.6084/m9.figshare.21968078.v1](https://doi.org/10.6084/m9.figshare.21968078)：公开 API 清单为 CC BY 4.0，说明 `normalize1_withoutremove.zip` 是 28 只动物的 whole-brain activity time course，且为 Toyoshima 24-sample 数据的超集；另列 `20221118freezed.7z`。清单大小分别为 **278,922,257 B** 与 **2,589,104,979 B**；直接文件链接见 `raw/figshare_21968078.json`。大档案本轮未下载。清单没有逐帧原始 YFP/CFP 通道、实际命令事件时间或逐图像时戳字段，因此这些信息的存在性仍未由档案内容证实。
- Figshare 补充 [10.6084/m9.figshare.24623805.v2](https://doi.org/10.6084/m9.figshare.24623805)：CC BY 4.0；描述包含论文补图/分析材料，`File7_Data.zip` 为 **388,276,715 B**。其条目是 Toyoshima 同一研究的补充分析材料，不是独立新队列；本轮没有下载该 ZIP，也不将其误报为独立原始记录。
- 上述平台记录说明文件可见，不等同于原始通道/控制日志已验证可用。既有仓库报告记录过旧文件下载重定向失败；本轮只查 Figshare API 文件清单，没有重复旧的 HEAD/下载失败请求。

### Bokman / OSF（公开清单；内容未查）

- [OSF 36ny5](https://osf.io/36ny5/) 的 API 记录为 public，license 字段为 null；文件清单只有 `Sensory-encoding-main.zip`（**23,949,701 B**，下载链接 `https://osf.io/download/kf9uq/`）。本轮没有下载 ZIP，也没有检查内部变量或时间戳，故不对其内容作“不存在”的断言。
- 论文公开方法只有一对长 ON/OFF 阶跃。即使档案内存在原始记录，该公开协议本身也不是 E6 的多驻留/新时序对照。

### Xue et al. 2025（新的官方文件核验，但非即用型 E6 原始记录）

- *Calcium levels in ASER neurons determine behavioral valence by engaging distinct neuronal circuits in C. elegans*, Nature Communications (2025), [DOI](https://doi.org/10.1038/s41467-025-57051-x)。官方 Source Data 文件 `41467_2025_57051_MOESM4_ESM.xlsx` 经官方直接链接以 HTTP 200 取回，大小 **1,108,053 B**；文件存于 `raw/xue2025_source_data.xlsx`。文章用 GCaMP6s 和手动切换的 25/75 mM 条件，和 E6 的 YC2.60 及 25/50 mM 二水平时序不同。
- 仅检查了 workbook 的工作表名称：FIG 与对应 statistics 工作表（含主图/补图）。没有检查或分析工作表中的结果值。官方公开交付显示为源图表工作簿，没有单独列出的原始荧光通道、逐帧采集时戳或命令事件日志；因此它不是已核验的 E6 可执行数据包。由于未审计工作表单元格，不对工作簿内部是否存在任何时间序列数值作超出文件清单的断言。

## 对可辨识性与真实下一步的含义

1. **能先回答的纯设计问题。** 对已冻结 E6 的同一 420 s 周期前史与 periodic/A/B 首 120 s 输入，计算滤波特征在连续时间有限窗口内的 Gram/rank；并把 `G_R` 与 `G_C` 广义特征值作为有限输入滤波器组的非 60 s 周期形状能量比例。若 `G_R` 对某个方向为零，该方向在该窗口可与任意固定 60 s 周期时钟函数混淆；若该方向的精确能量非零，只说明这组命令特征在功能空间上可与任意固定周期函数区分，不说明输出会沿该方向响应。计划细节在 [`identifiability/PRESCORE_CARD.zh-CN.md`](../identifiability/PRESCORE_CARD.zh-CN.md)；未生成矩阵或数值。
2. **真正区分神经/可观测输出的预设生物对比仍是 E6。** 在相同历史、同一在线因果测量契约与同一首 120 s 测试窗上，held-out A/B 的 `input_gain` 与冻结 phase/clock 竞争器比较；若 input 模型有可评估的同动物预测优势，最多支持这一个有限预测器的命令→可观测 plant 短时迁移，不能证明神经机制或排除所有时间解释。若它可评估但没有优势，只削弱该声明的标量增益预测器；不否定全部输入律。既有命令校验的 31 项都属于时长、平衡、角色和事件算术，并没有 Gram、滤波器秩或时钟子空间几何检查。
3. **仍然等价的解释。** 命令几何、PE 或一次短时 held-out 胜负都不能区分固定共享核与时间变化的增益/适应状态、非线性响应、递送延迟/剂量差、报告器动力学、测量漂移或通道/身份误差；新旧全局预处理 vs 在线因果测量的差异也不能由旧 β 直接移除。文献只给设计动机，不为这些本地机制作判决。
4. **执行边界。** 当前 E6 协议仍为 `FUTURE_DESIGN_NOT_COLLECTION_READY`，`animal_N=null`；要求同 assay 因果试点、同步时钟/QC、组间/批次可行性、目标精度或有依据的最小效应和适用 oversight 后才能启动动物采集。不得从公开 archive 或本次数学卡臆造 N、功效、科学 pass/fail 或全局 acceptance criterion。无神经输出的本地命令几何审计可在父级 GO 后按卡执行；它不是生物实验的替代品。

## 复现入口

- 本轮请求、原始响应、状态/字节/校验和：[`retrieval_manifest.json`](retrieval_manifest.json)。
- Toyoshima/Bokman 正文相关节摘录：[`fulltext/toyoshima2024_methods_and_data_availability.txt`](fulltext/toyoshima2024_methods_and_data_availability.txt)、[`fulltext/bokman2024_methods_and_data_availability.txt`](fulltext/bokman2024_methods_and_data_availability.txt)。
- 当前 E6 合同与数组：只读 `experiments/toyoshima_state_recency_design/protocol.json`（E6），以及 `DESIGN.zh-CN.md` §4；当前 `command_design_validation.json` 为 31 项命令/事件算术检查，不含新几何审计。
