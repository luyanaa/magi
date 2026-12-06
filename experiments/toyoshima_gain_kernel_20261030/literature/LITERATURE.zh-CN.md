# LITERATURE.zh-CN.md — 共享响应核 vs 个体/记录增益：定向文献检索与证据抽取

本文件是为 `experiments/toyoshima_gain_kernel_20261030/` 新实验服务的**定向**文献产物，不是系统性综述。
审计记录见同目录 `retrieval_manifest.json`（端点、查询、状态码、字节数、形状校验、失败与覆盖缺口均逐条登记）；
原文/摘要/元数据原始响应保存在 `literature/raw/`，可读全文转换在 `literature/fulltext/`。

**证据分级（全文一律标注）**

| 级别 | 含义 |
|---|---|
| **FT** | 我实际读取了正文（JATS/XML 或 PDF 转文本），断言可落到小节；JATS 无页码，故用「小节 + 首句锚点」定位 |
| **ABS** | 只有摘要/结构化摘要，断言只能到摘要粒度 |
| **META** | 只有书目元数据（标题/作者/年/DOI），断言只能到「存在这样一篇论文」 |
| **INACCESSIBLE** | 明确记录为全文不可得（HTTP 403/500 或 200 无 `<body>`），不得据此写正文级断言 |

> 数据边界提醒（来自 `../toyoshima_control_20261029/RESULTS.zh-CN.md`，本文件不重复其结论）：本地 YC2.60 数据为**处理后比值**、名义 50↔25 mM/30 s 切换（周期 60 s）、**无逐帧鼻尖浓度**、无逐帧时间戳、全局非因果上游预处理。因此下文所有「输入 u(t)」在现有数据里都是**名义命令**；任何把文献结果当作「实测浓度响应」的表述都超出本数据能支持的范围。

---

## 1. 已验证参考文献表

**作者字段的生成规则**：A1/A2/A3/A4/B1/B3/B4/C1/C2/C3 的作者取自 Crossref `author[].given/.family`；A5/A6/A7/B5/B6/B7 取自 Europe PMC `authorString`；B2 取自 Crossref 批量 filter 返回体；B8 取自 Crossref `posted-content` 记录。**姓氏首字母一律按上述字段原样转写，未做人工补全**（例如 A1 的 `Kanamori M` = Manami、`Oe S` = Suzu，A5 为 `Xue W`，A6 为 `Hironaka M`，A7 为 `Wang PZ`）。凡本表未列出者即为未从返回体取得，不做推断。

所有 DOI 均由 Crossref `/works/{doi}` 返回体回显匹配，或由 Europe PMC `resultType=core` 的 `doi` 字段给出；两条路径有冲突时以 Crossref 的 `message.DOI` 回显为准（本表未出现冲突）。作者列表取自 Crossref `author[].family`。

### 1.1 核心集（A：C. elegans ASE/盐 时相响应与适应）

| # | 文献 | 年 | 出处 | DOI | 证据 | 原始文件 |
|---|---|---|---|---|---|---|
| A1 | Toyoshima Y, Sato H, Nagata D, Kanamori M, Jang MS, Kuze K, Oe S, Teramoto T, Iwasaki M, Yoshida K, Ishihara T, Iino Y. *Ensemble dynamics and information flow deduction from whole-brain imaging data* | 2024 | PLoS Comput Biol **20**: e1011848 | 10.1371/journal.pcbi.1011848 | **FT** (JATS) | `raw/epmc_ft_pmc10942262.jats.xml`, `raw/crossref_toyoshima2024.json`, `fulltext/toyoshima2024_plain.txt` |
| A2 | Suzuki H, Thiele TR, Faumont S, Ezcurra M, Lockery SR, Schafer WR. *Functional asymmetry in Caenorhabditis elegans taste neurons and its computational role in chemotaxis* | 2008 | Nature **454**: 114–117 | 10.1038/nature06927 | **FT** (NCBI eFetch body) | `raw/ncbi_efetch_PMC2984562.xml`, `fulltext/suzuki2008_nature_body.txt`, `raw/crossref_suzuki2008.json` |
| A3 | Kato S, Xu Y, Cho CE, Abbott LF, Bargmann CI. *Temporal responses of C. elegans chemosensory neurons are preserved in behavioral dynamics* | 2014 | Neuron **81**: 616–628 | 10.1016/j.neuron.2013.11.020 | **FT** (NCBI eFetch JATS) | `raw/ncbi_efetch_PMC4112952.xml`, `fulltext/kato2014_neuron.json` |
| A4 | Bokman E, Pritz CO, Ruach R, Itskovits E, Sharvit H, Zaslaver A. *Intricate response dynamics enhances stimulus discrimination in the resource-limited C. elegans chemosensory system* | 2024 | BMC Biol **22** | 10.1186/s12915-024-01977-z | **FT** (JATS) | `raw/epmc_ft_PMC11328493.jats.xml`, `fulltext/ft_PMC11328493.json` |
| A5 | Xue W, Chen Y, Lei Z, Wang Y, Liu J, Wen X, Xu F. *Calcium levels in ASER neurons determine behavioral valence by engaging distinct neuronal circuits* | 2025 | Nat Commun **16** | 10.1038/s41467-025-57051-x | **FT** (JATS) | `raw/epmc_ft_PMC11842750.jats.xml`, `fulltext/ft_PMC11842750.json` |
| A6 | Hironaka M, Sumi T. *A neural network model that generates salt concentration memory-dependent chemotaxis in Caenorhabditis elegans* | 2025 | eLife **14** | 10.7554/eLife.104456 | **FT** (JATS) | `raw/epmc_ft_PMC12393885.jats.xml`, `fulltext/ft_PMC12393885.json` |
| A7 | Wang PZ, Ge MH, Su P, Wu PP, Wang L, Zhu W, Li R. *Sensory plasticity caused by up-down regulation encodes the information of short-term learning and memory* | 2025 | iScience **28**: 112215 | 10.1016/j.isci.2025.112215 | **FT** (NCBI eFetch JATS) | `raw/ncbi_efetch_PMC11987006.xml`, `fulltext/ft_PMC11987006.json` |

### 1.2 核心集（B：增益调制 vs 形状/状态变化；共享潜变量 + 个体变差）

| # | 文献 | 年 | 出处 | DOI | 证据 | 原始文件 |
|---|---|---|---|---|---|---|
| B1 | Brenner N, Bialek W, de Ruyter van Steveninck R. *Adaptive rescaling maximizes information transmission* | 2000 | Neuron **26**: 695–702 | 10.1016/S0896-6273(00)81205-2 | **ABS** | `raw/crossref_brenner2000.json`, `raw/epmc_abstracts_batch2.json` |
| B2 | Fairhall AL, Lewen GD, Bialek W, de Ruyter van Steveninck RR. *Efficiency and ambiguity in an adaptive neural code* | 2001 | Nature **412**: 787–792 | 10.1038/35090500 | **ABS** | `raw/epmc_fairhall2001.json`, `raw/openalex_foundational.json` |
| B3 | Salinas E, Thier P. *Gain modulation: a major computational principle of the central nervous system* | 2000 | Neuron **27**: 15–21 | 10.1016/S0896-6273(00)00004-0 | **META**（Crossref/OpenAlex 无摘要；Europe PMC `abstractText` 为空） | `raw/epmc_salinas_thier_2000.json`, `raw/crossref_foundational_batch.json` |
| B4 | Salinas E, Sejnowski TJ. *Gain modulation in the central nervous system: where behavior, neurophysiology, and computation meet* | 2001 | The Neuroscientist **7**: 430–440 | 10.1177/107385840100700512 | **ABS**（全文 500 不可得） | `raw/crossref_foundational_batch.json`, `raw/epmc_ft_PMC2887717.jats.xml`（500） |
| B5 | Gordus A, Pokala N, Levy S, Flavell SW, Bargmann CI. *Feedback from network states generates variability in a probabilistic olfactory circuit* | 2015 | Cell **161**: 215–227 | 10.1016/j.cell.2015.02.018 | **ABS**（全文 **INACCESSIBLE**） | `raw/crossref_gordus2015.json`, `raw/epmc_abstracts_batch2.json`, `raw/ncbi_efetch_PMC4821011.xml`（无 body） |
| B6 | Kato S, Kaplan HS, Schrödel T, Skora S, Lindsay TH, Yemini E, Lockery S, Zimmer M. *Global brain dynamics embed the motor command sequence of Caenorhabditis elegans* | 2015 | Cell **163**: 656–669 | 10.1016/j.cell.2015.09.034 | **ABS**（Europe PMC 无 PMC 全文） | `raw/epmc_abstracts_batch2.json`, `raw/crossref_foundational_batch.json` |
| B7 | Yu BM, Cunningham JP, Santhanam G, Ryu SI, Shenoy KV, Sahani M. *Gaussian-process factor analysis for low-dimensional single-trial analysis of neural population activity* | 2009 | J Neurophysiol **102**: 614–635 | 10.1152/jn.90941.2008 | **ABS**（NCBI eFetch 无 body） | `raw/epmc_abstracts_batch2.json`, `raw/openalex_abstracts_theory.json` |
| B8 | Duncker L, Sahani M. *Temporal alignment and latent Gaussian process factor inference in population spike trains* | 2018 | bioRxiv preprint | 10.1101/331751 | **ABS**（全文 **INACCESSIBLE**） | `raw/epmc_duncker2018.json`, `raw/duncker_sahani_2018.pdf`（403 HTML） |

### 1.3 核心集（C：识别性、充分激励、模型校准）

| # | 文献 | 年 | 出处 | DOI | 证据 | 原始文件 |
|---|---|---|---|---|---|---|
| C1 | Wills A, Schön TB, Ljung L, Ninness B. *Identification of Hammerstein–Wiener models* | 2013 | Automatica **49**: 70–81 | 10.1016/j.automatica.2012.09.018 | **ABS**（全文 **INACCESSIBLE**：DiVA 反爬页 / 404） | `raw/s2_wills2013.json`, `raw/crossref_foundational_batch.json`, `raw/diva_wills2013.html` |
| C2 | Willems JC, Rapisarda P, Markovsky I, De Moor B. *A note on persistency of excitation* | 2005 | Systems & Control Letters **54**: 325–329 | 10.1016/j.sysconle.2004.09.003 | **META**（无摘要：Crossref/OpenAlex/Europe PMC/S2 均无） | `raw/openalex_foundational.json`, `raw/crossref_foundational_batch.json` |
| C3 | Schoukens J, Ljung L. *Nonlinear system identification: a user-oriented road map* | 2019 | IEEE Control Systems **39**: 28–99 | 10.1109/MCS.2019.2938121 | **ABS**（摘录极短，60 词） | `raw/openalex_abstracts_theory.json`, `raw/crossref_foundational_batch.json` |
| C4 | Borghesi M, Baroncini S, Carnevale G, Bosso A, Notarstefano G. *On sufficient richness for linear time-invariant systems* | 2025 | arXiv:2502.04062 | 无 DOI（arXiv 记录，`journal_ref=null`） | **FT**（PDF→text，28 页） | `raw/arxiv_atom_2502.04062.xml`, `raw/arxiv_2502.04062.pdf`, `fulltext/arxiv_2502.04062.txt` |

### 1.4 数据/协议元数据（不承载生物学断言）

| # | 条目 | 标识 | 证据 |
|---|---|---|---|
| D1 | Toyoshima/WormTensor 处理信号数据集 | figshare 10.6084/m9.figshare.21968078 (v1) | **META**（figshare API `raw/figshare_21968078.json`） |
| D2 | Toyoshima 论文补充材料（图/注/PDF + `File7_Data.zip`） | figshare 10.6084/m9.figshare.24623805 (v2) | **META**（`raw/figshare_24623805.json`） |
| D3 | Bokman 2024 数据与代码 | OSF 10.17605/OSF.IO/36NY5 | **META + 目录表**（`raw/osf_36ny5.json`, `raw/osf_36ny5_files.json`, Range 尾段成员表） |
| D4 | Tsuyuzaki K, Yamamoto K, Toyoshima Y, Sato H, Kanamori M, Teramoto T, Ishihara T, Iino Y. *WormTensor: a clustering method for time-series whole-brain activity data from C. elegans*（共享同一批动物/同一协议） | 10.1186/s12859-023-05230-2（BMC Bioinformatics **24**, 2023, CC BY 4.0） | **META** + figshare 描述交叉印证 |

---

## 2. 逐条：确切支持的断言 / 不能支持的边界

### A1 Toyoshima 2024（**FT**）

**支持**
- 数据规模与协议：24 部全脑活动影片、约 4 volumes/s（论文原话 "a rate of about 4 volumes per second"）；刺激为 **50 mM ↔ 25 mM NaCl 每 30 s 切换一次，周期 60 s**。锚点：「Materials and methods → Image acquisition：… stimulated with a change in salt concentration from 50 mM to 25 mM or from 25 mM to 50 mM every 30 seconds (the period was 60 seconds)」。
- **时间轴的两个论文数字彼此不符——不得静默合成**：Results 段另写「The whole-brain activity was measured during 6000 time steps (approximately 1200 s)」，而同一段的「about 4 volumes per second」按 6000 步应得 ≈1500 s。本文件**不替作者调和**，也不把任一数当作逐帧真值：1200 s 是**论文给出的近似**，4 vol/s 也是**论文给出的近似**，两者**不能同时成立**。
- 与之对照，本地 `dataset/manifest.json` 的每记录帧率是 **3.69–5.7207 fps**（逐记录不同），时间轴由原始行序 + 每记录平均 fps 推断。**本地推断值与上述两个论文近似值都不同**，故下游任何秒数换算都必须标注为「按本地逐记录 fps 推断」，不得引用 1200 s 或 4 vol/s 作为已知采样率；也**不因此改写**论文自身的任何断言。
- 预处理：CFP/YFP 5 点中值滤波 → CFP 低于中位数 1/10 的点置 NaN 并用 4 点中值补全 →「The ratio of YFP over CFP was calculated, and the linear trend of the ratio was removed to compensate for the photobleaching」→ 再减均值、除标准差做缩放。锚点：同小节 Pre-treatment 段。**这解释了为何本地比值序列不可当作原始浓度或未缩放活动。**
- 「共享模式 + 个体出现权重」是论文自身使用的分解语言：TDE-RICA 的 `M` 被作者称为「motifs of neural activities shared across samples」，`W` 为「sample-specific motif occurrences」；结论句「These trajectories were common between samples, indicating that these sensory dynamics are common across animals」（Results → Temporal motifs 段）。
- 同一批图注明确写「showing large individual differences … Such variability diminishes the average response of the neurons」——即**共享与个体差异同时存在**，作者并未声称响应完全一致。
- 数据可用性：补充材料 DOI 10.6084/m9.figshare.24623805；原始时间序列 DOI 10.6084/m9.figshare.21968078；代码 TDE-RICA 与 gKDR-GMM 两个 GitHub 仓库。锚点：「Data Availability …」。

**不能支持**
- 不能据此说「ASE 响应形状跨动物共享」——论文的 motif 是**全脑 94/177 神经元的时空模式**，不是单神经元输入响应核；「common across animals」的对象是 motif 轨迹，不是 ASE 的条件响应形状。
- 不能据此说输入是实测浓度：论文写的是**切换成像溶液**（NaCl at the indicated concentration），未报告逐帧鼻尖浓度测量。
- 不能据此断定 RICA 权重差异是「增益」而非「模式占空比/时序差异」。

### A2 Suzuki 2008（**FT**，Nature 正文，非 JATS 结构）

**支持**（锚点均在正文前半，`fulltext/suzuki2008_nature_body.txt`）
- 极性：ASEL 对 NaCl **上步（upstep）**产生快速发射比上升；ASER 对**下步（downstep）**上升、对上步**下降**。原文「a stepwise increase (upstep) in NaCl concentration evoked a rapid increase in emission ratio in ASEL」「A stepwise decrease (downstep) … evoked a rapid increase in emission ratio」in ASER。
- 瞬态而非持续：**「the ON and OFF responses to preferred stimuli were transient in the face of a maintained concentration change. These responses therefore signal changes in salt concentration rather than its absolute level」**——这是本项目「形状 = 导数样瞬态」的文献根据。
- 幅度随步长饱和：**「the magnitude of the responses in ASEL and ASER was a saturating function of step amplitude」**，且「ASER is more sensitive than ASEL to small changes in NaCl」。**这是「静态非线性（饱和）」而非「纯线性增益」的直接证据。**
- 步长稳健性：相反极性在 **10–60 s 步长范围**内一致（原文注 "data not shown"），并在多种盐中保持。
- 机制：`tax-2`/`tax-4`（cGMP 门控通道）或 `egl-4`（PKG）缺失时 ASE 响应消失；`unc-13`/`snb-1`/`unc-31` 中极性保持 → 极性可能为内在而非突触来源。原文并指出「salt adaptation and detection may be linked in ASE neurons」。
- 记录手段：Methods Summary 明确「cameleon **YC2.12** in ASEL and ASER」，即**与本地 YC2.60 不同的报告器**。

**不能支持**
- 未给出可拟合的脉冲响应/时间常数数值；未做跨动物形状对齐检验（n 与个体差异在正文未量化到可用于核共享的程度）。
- 未测「同一步长下不同基线浓度」对形状的影响（只测了不同基线的上/下步存在性）。
- 不能把「瞬态」直接读成指数衰减时间常数：正文只说 transient / approximates the derivative。

### A3 Kato 2014（**FT**，Neuron；**注意：研究对象是 AWC 与 ASH，不是 ASE**）

**支持**（锚点：Results →「Linear temporal filters describing AWC and ASH sensory neurons」及同段后续）
- 线性-非线性级联：把输入-输出分解为「与线性时间滤波器卷积 → 静态非线性」；作者据此给出 LN 级联 + ODE 模型。
- 滤波器**双相**：AWC 初始分量峰在 0.9 s、t½ 1.5 s（n=11，范围 tpeak 0.6–1.15 s）；ASH 峰 3.4 s、t½ 4.3 s（n=13）；两者在 ~10–12 s（AWC）/ ~15 s（ASH）后换号。原文「each is biphasic, and switches its sign after lags greater than 10-12 s for AWC and greater than ∼15 s for ASH」。
- **跨动物刻板性**：**「These AWC and ASH calcium responses were strikingly stereotyped across different animals and across trials for a given animal」**——这是「共享形状」假设在**其他**感觉神经元上的最强文献先例；但它是**定性**描述，没有给出跨动物核间距离/共享拟合。
- **模型失配指向额外适应（只针对作者的特定 LN-ODE 实现）**：LN-ODE 在长时间（AWC > 60 s、ASH > 40 s）**高估**稳态荧光与 flicker 幅度，并在 <5 s 低估初始斜率；作者明确推断「the existence of additional sensory adaptation mechanisms that are not accounted for by the LN-ODE model」。**必须精确限定**：这证明的是**该论文这一具体 LN-ODE 参数化**（单一双相滤波 + 静态非线性，参数由稳态段拟合）存在失配/欠拟合，从而**提示**存在额外适应机制；它**不构成**对「共享核 + 个体增益」这一整个模型族的直接反驳——该族只要允许核随时间漂移、多时间尺度状态或额外慢适应分量，就能吸收这类残差。因此它是**模型误设的线索**，不是族级否证。
- 输入测量方法：用**荧光素染料**在刺激通道中作为**气味浓度代理**（「The measured dye fluorescence in each frame was used as a surrogate for odor concentration for modeling」），并用漂白校正含增益校正。**这是「如何得到实测 u(t)」的可用先例。**
- 微流控切换机械极限 ≈200 ms（由荧光素追踪评估）。

**不能支持**
- 不能把 AWC/ASH 的滤波器参数当作 ASE 的参数；论文没有 ASE 盐数据。
- 不能据此断言「响应是线性的」——作者同时报告了非线性静态环节与失配。
- 摘要中的「Each neuron's response … largely linear」不能替代正文的双相/失配限定。

### A4 Bokman 2024（**FT**）

**支持**（锚点：Results「How stereotypic are these response dynamics?」段；Methods「Imaging the chemosensory system」段）
- 刺激面板与协议：IAA、diacetyl、**NaCl 50 mM**、1 M glycerol、5 mM quinine、0.1% SDS；**ON/OFF 各 1 分钟**，presentation 在 30 s、removal 在 90 s；记录总长 2.5 min，前 30 s 为光适应。**这是「不同 dwell（60 s 方波单次）而非 30 s 周期」的真实盐协议。**
- 记录手段：**GCaMP3**（`osm-6::GCaMP3` 全 amphid）+ 核 mCherry 追踪；Nikon A1R 共聚焦，~1.5 volumes/s，**统一插值到 2 Hz**；10 mM levamisole 部分麻醉。
- 递送校验：**「A fluorescent red dye (500 nM rhodamine) was added to the stimuli to verify accurate stimulus switch」**——校验的是**切换准确性**，不是鼻尖浓度数值。
- ASE 表现：**「The ASEL and ASER neurons responded to the addition and removal of NaCl, respectively」**，与 Suzuki 极性一致。
- 形状统计：PC 分析 + k-means 得三簇，**约 75% 的响应落入单一"刻板"簇**（窄峰后指数样回落），该簇含各响应神经元至少一个条件、含 ON 与 OFF、含全部刺激；ASH/ASI/AWC 在特定刺激下落入非刻板簇。原文「Most responses (~ 75%) form a single cluster representing the stereotypical response dynamics」。
- 幅度与形状可分离的信息论论证：「entities of the stimuli can be efficiently encoded using response amplitudes alone … However, response dynamics of individual neurons carry considerable additional information」。
- 可用性：OSF 10.17605/OSF.IO/36NY5（公开），文章 CC BY-NC-ND 4.0。

**不能支持**
- 「75% 落单簇」是**跨神经元×条件**的比例，不是「同一神经元跨动物形状一致」的检验；聚类在 PC3–4（约 10% 方差）上进行，作者未报告跨动物核相似度指标。
- 单次 ON/OFF **不足以**识别多切换增益/形状分离；每个条件每动物只有一对边沿。
- 基线定义是「10 帧滑动平均的最低值」，幅度定义是「步前 10 s 均值 − 步后 7 s 最大值」——**这些是分析选择，直接迁移到 60 s 周期数据会产生不同的 offset/gain 语义**。

### A5 Xue 2025（**FT**）

**支持**（锚点：Methods「Calcium imaging」；Data availability）
- **ASER 钙水平决定行为价**（价随环境 NaCl 25 vs 75 mM 反转）；成像用 **GCaMP6s**（单神经元表达），鼻部暴露于可手动切换的液流（buffer: 25 mM 磷酸钾 pH 6.0 + 1 mM CaCl₂ + 1 mM MgSO₄，含 25 或 75 mM NaCl）。
- 可用性（**只记录元数据事实，不推断数据不存在**）：正文 Data availability 写「All data generated or analyzed during this study are included in this published article and its supplementary information files. Any additional information required to reanalyze the data is available from the corresponding authors upon request. Source data are provided with this paper.」；Europe PMC JATS 的补充材料清单只列 4 个成员（Supplementary Information / Reporting Summary / Transparent Peer Review / **Source Data `MOESM4_ESM.xlsx`**）。→ **未定位到公开原始逐帧轨迹仓库**；**`MOESM4_ESM.xlsx` 的内部内容我未打开**，因此**不能**据此断言「无原始/逐帧数据」——作者明确写到「additional information … upon request」。

**不能支持**
- 不能作为「可下载 ASE 时序」来源；不能据此说 25/75 mM 与 50/25 mM 等价（不同幅度、不同背景 buffer、手动切换）。
- 「钙水平决定价」是行为学关联，不是响应形状/增益参数估计。

### A6 Hironaka & Sumi 2025（**FT**，模型论文）

**支持**
- 用演化搜索在连接组约束下生成盐记忆依赖趋化模型；明确**把 ASER 的复杂/情境依赖响应排除在外**：原文「the complex and context-dependent responses of ASER … were not taken into consideration. It should be acknowledged as a limitation of this study that these omitted factors may interact with circuit dynamics」。**这是「状态依赖（非纯增益）是同行承认的开放问题」的可引用依据。**
- 对 AIZ/SMB 等下游使用 EC50 等**静态**参数（GLC-3 1.9 mM 等），说明既有模型把盐响应压缩为静态非线性 + 电路。
- 可用性：仅代码（GitHub，含 archived copy）；**无数据仓库**；论文中的 ASER 响应取自既有文献。

**不能支持**
- 不含新的 ASE 时序数据；不能据此估计时间常数或增益分布。

### A7 Wang 2025（**FT**）

**支持**
- ASER 的 NaCl 感觉在**盐/饥饿配对条件化后被重塑**（RIC→ASER/AIY 的酪胺/章鱼胺通路；RIC 对 NaCl 的钙响应被压低 → 对 ASER 的兴奋减弱）；ASER→RIS 经 FLP-14/FRPR-10。
- 可用性：「This article does not report original code. Any additional information required to reanalyze the data reported in this article is available from the on request.」→ **无数据**。

**不能支持**
- 不能把条件化导致的变化直接等同于「增益变化」还是「形状变化」——论文给的是通路与幅度层面的描述。

### B1/B2 适应 = 输入-输出关系随统计环境改变（**ABS**）

- **B1（Brenner 2000，ABS）**：当输入动态范围改变时，感觉系统的**输入/输出关系重新缩放（rescales）**以匹配输入动态范围，并被论证为在该分布下最大化信息传输。**直接支持「增益/斜率是随情境变化的参数」这一建模选择。**
- **B2（Fairhall 2001，ABS）**：适应跨越**数十毫秒到分钟**的多个时间尺度；快成分在局部统计集合内优化信息，而发放率与统计的变化编码集合本身以消解歧义。**直接支持「单一时间常数不足；需要多尺度或状态变量」的竞争假设。**
- **边界**：两者都是**嗅觉/视觉外周**系统的摘要级证据，不含 ASE，也不含「共享核 + 个体增益」的参数可识别性结果。不能引用为「ASE 存在多尺度适应」的直接证据。

### B3/B4 增益调制的定义（**B3 META / B4 ABS**）

- **B4（Salinas & Sejnowski 2001，ABS）原文定义**：「Gain modulation is revealed when one input, the modulatory one, affects the gain or the sensitivity of the neuron to the other input, **without modifying its selectivity or receptive field properties**」。
- **这是动机与出发点，不是等价改写**：B4 的定义讲的是「调制输入改变增益/敏感度而**不改变选择性**（selectivity / receptive field properties）」。**注意其原始语境是「两个输入」的乘法式整合**（一个调制输入 × 一个被调制输入），而不是「时间滤波核的形状」。
- **因此「固定时间核 + 只变增益」是一个比 B4 更强的额外假设** `[INF]`：在单输入时序设定下，「不改变选择性」并不能推出「脉冲响应核形状不变」。一个系统的**选择性**（它对哪些刺激/特征敏感）可以在核形状改变时保持不变；反之，核形状不变只是实现「增益调制」的一种充分方式，而非其定义的必要条件。本文件把「shape-invariant / gain-only」当作**本项目可选的一个受限参数化**，不把它写成 B4 的逻辑等价物。
- **B3（Salinas & Thier 2000，META）**：仅验证了「Gain modulation: a major computational principle of the central nervous system」这一篇存在（Neuron 27:15–21, 2000），Crossref/OpenAlex/Europe PMC 均无摘要，**不得引用其具体论断**。

### B5/B6 网络状态作为竞争解释（**ABS**）

- **B5（Gordus 2015，ABS，全文 INACCESSIBLE）**：「Olfactory neurons respond to odor stimuli with rapid and reliable changes in activity, but downstream AIB interneurons respond with a probabilistic delay. The interneuron response to odor depends on the collective activity of multiple neurons—AIB, RIM, and AVA—**when the odor stimulus arrives**」。**支持「同一输入在不同网络状态下给出不同输出」——即形状/时序可变性的状态解释，而非单纯增益。**
- **B6（Kato 2015，ABS）**：大部分神经元通过协调的动力学网络活动共享信息；该「brain state」沿环演化，各段招募不同亚群，可在单试次映射到运动命令。**支持「全脑慢状态」可作为与刺激相位在时间上重叠的第三变量**（重叠程度**未经计算**，不得预设共线）——对本项目的 clock 对照而言，这是一个**结构同构的竞争解释**，但 B6 本身既不证明共线，也不证明该状态解释在 ASE 盐数据上成立。
- **边界**：B5 的对象是嗅觉/AIB，不是 ASE 盐；B6 是运动命令序列；两者都不能证明本地 ASE 数据中的残差由网络状态引起，只能提供**同构的替代机制**。

### B7/B8 共享潜结构 + 个体变差的既有建模先例（**ABS**）

- **B7（Yu 2009，ABS）**：GPFA 提取平滑低维轨迹，用于单试次分析；把降维与平滑统一到概率模型。**支持「共享低维因子 + 单试次变差」这一类模型族。**
- **B8（Duncker & Sahani 2018，ABS，全文 INACCESSIBLE）**：共享潜 GP **线性组合**（同 GPFA），并显式允许「variability both in the trajectory **and in the rate of progression** of the underlying computation」，把共享变差分离为条件依赖项与**试次间轨迹变异**，并引入嵌套 GP。**这是「共享形状 vs 时间伸缩（warp） vs 增益」三者可作为不同参数化并列检验**的直接方法论先例。
- **边界**：两者都是**spike train**方法，不含钙成像、不含 C. elegans；只能作为**建模族与可识别性设计**的引用，不能作为 ASE 结果的证据。

### C1 Hammerstein–Wiener 结构（**ABS**）

- **C1（Wills 2013，ABS）**：给出 Hammerstein–Wiener 的**最大似然**辨识方法，覆盖**多变量数据、不可逆的 Hammerstein/Wiener 非线性、以及 Wiener 非线性前后都存在的有色噪声**；并把 blind Wiener 作为特例。
- 对建模的直接含义（**文献支持的模型族**，不是文献结论）：输入静态非线性 → 线性动态 → 输出非线性 的三段结构，恰好对应「盐浓度 →（饱和/整流）→ 线性响应核 →（钙报告器/缩放）」。
- **边界**：摘要级；我**没有**读到其可识别性定理的具体条件，因此**不得**声称「Wills 证明了增益与核可分离/不可分离」。全文不可得（DiVA 反爬页、FULLTEXT01.pdf 404）。

### C2/C4 充分激励与识别性（**C2 META / C4 FT**）

- **C4（Borghesi 2025，FT）** 摘要与正文均写：「Persistent excitation (PE) is a **necessary and sufficient condition for uniform exponential parameter convergence** in several adaptive, identification, and learning schemes」；并把问题落到「用**充分丰富（SR）输入**保证常用回归量的 PE」，对离散/连续时间给出**必要且充分**的 PE 条件，并刻画 SR 输入集合的形状（单输入与多输入）。
- **C2（Willems 2005，META）**：仅确认该文存在（Systems & Control Letters 54:325–329, 2005）；四个库都无摘要，**不得**引用其定理内容。
- **可以安全引用的内容**：C4 的原话是「PE is a **necessary and sufficient** condition for uniform exponential parameter convergence」，并且它讨论的是**保证 PE 的充分丰富（SR）输入**。这是关于**参数向真值一致收敛的充分/必要条件**的陈述，作用对象是一个**已声明的回归量/模型类**。
- **不可引申为**「二值周期输入下任何有限模型的所有参数都不可辨识」。此前的表述把它写成了「可辨识参数方向受严格限制」，那是**过度引申**，已删除。正确的读法是：**PE 保证的是收敛性**；在**某个具体声明的基**里是否满秩、是否存在零空间，需要**该基下的数值/秩检验**（见 3.1 的分层说明），不能由 PE 定理直接读出。


### C3 非线性辨识路线图（**ABS**，60 词）

- **C3（Schoukens & Ljung 2019，ABS）** 仅能支持「非线性系统辨识是一个极广的主题，任何综述都必然是不完整的；本文的选题与组织带有作者个人路径色彩」。**因此本文件不把它当作覆盖性权威，只作为「结构选择需显式声明、验证需独立」的一般性引用。**
- **边界**：摘要极短。不得引用其具体章节、准则或算例。

---

## 3. 由文献结构导出的可检验预测（不设阈值、不看本轮神经结果）

> **性质声明（重要）**：P1–P7 **全部是 `[INF]` 推导出来的候选预测**，即「由文献提供的机制类别 + 本地数据/协议结构」推出的**待检验命题**。它们**不是**任何一篇论文的直接结论，也**不是**对结果的预设判据。每条后面的「依据」列只标**该预测的灵感来自哪篇文献的哪条陈述**；不构成「该文献已证明此预测成立」。若下游要引用其中任何一条，必须同时带上 `[INF]` 标记与本节的限定。

> 以下每条都标注来源类型：`[LIT]` = 直接由某篇文献的陈述支持；`[INF]` = 由文献结构 + 本地数据边界推导，属推断而非文献结论。**这些是给设计方的候选判据来源，不是已选定的模型或阈值。**

### 3.1 三个竞争假设的严格化

设记录 \(r\) 的观测为 \(y_r(t)\)，名义输入 \(u(t)\)（二值周期）。三个可并列的生成模型：

1. **H-gain（增益/偏置）**：\(y_r(t)=g_r\,(k*u)(t)+b_r+\varepsilon_r(t)\)，核 \(k\) **跨记录共享**。尺度规范：**本轮固定供体形状尺度，不用 DC 归一化；零 DC 时不能设单位 DC。**B4 是**动机**（改变增益/敏感度而不改选择性），**不是**「核形状不变」的等价条件 `[LIT: 动机 / INF: 参数化]`。
2. **H-shape（形状/状态）**：\(y_r(t)=\phi_r\big((k_r*u)(t)\big)\) 或 \(k_r\) 随记录/时间漂移（多尺度适应、状态依赖）`[LIT: B1,B2,B5; A3 的 LN-ODE 失配; A6 承认 ASER 情境依赖]`。
3. **H-nuisance（相位/时钟/漂移）**：\(y_r(t)\) 主要由相位项、慢漂移或全脑状态解释。**它们与 \(u\) 的重叠程度未经计算**（见 L2），不得预设「精确共线」也不得预设「近似共线」`[LIT: B6; A3 的实现级失配]`。

**必须先分层，再谈「不可识别」（这是本节的核心）**

「不可识别」在本项目里被混用成了三件性质不同的事。必须分开表述，且**不得**把任何一层升级为另两层：

| 层 | 陈述 | 状态 | 依据 |
|---|---|---|---|
| **L1 命令设计矩阵的秩（仅 `[u,f1,f3,f10,f30]`）** | **D4 已观察的仅是命令设计矩阵 `[u,f1,f3,f10,f30]`：dt=0.25 s、540 s 的固定二水平示例 rank=5；不含任何钙历史列。尚未审计实际 Toy 各供体 fold 矩阵秩或任何 PE 定理条件。** | 仅此，不做外推 | 该示例设计矩阵的秩观察；**不是**钙历史基，**不是** Toy fold 矩阵，**不是** PE 条件。**注**：`D4` 指上游设计审计记录（父任务标签），**不是**本文件 §1.4 表的 D4 条目 |
| **L2 时钟基与 U 基的关系（未验证）** | **预设 sin/cos 1、3、5 共六列（不是六个谐波）与 U 是不同有限基；不得未验证即声称精确共线，也不得从列数推断预测判别力。因果滤波启动瞬态不是一般纯相位周期函数；实际并集矩阵秩尚未在该设计审计中计算。** | 未验证 | 仅列基的构成事实；秩与判别力均未计算 |
| **L3 对未受限时间解释的极限** | 若允许**任意**相位函数、任意慢状态、任意每记录核，则仅凭固定二水平周期协议**无法**把「盐输入驱动」与「时间/状态/相位驱动」区分开 | **可引用为设计约束**，但它是**关于协议激励能力**的陈述，不是关于任何具体有限模型的代数结论，也不是 C4 的定理推论 | 协议结构；`[INF]` 设计层 |

**由此纠正三处此前的过度表述**：

1. **不得**说「任何 \(u\) 的静态单调函数都是相位的函数，故 H-gain 与 H-nuisance 不可分」。二值输入下的**幅度别名**是另一回事。**本文件统一采用项目编码 \(u\in\{0,-1\}\)**，于是 \(u^2=-u\)：在**这两个电平上**，任一形如 \(a\,u \;+\; b\,u^2\) 的二阶多项式都可被吸收为单一的线性项 \((a-b)\,u\)。因此**在已声明的次数 \(\le 2\) 的多项式类内**，线性项与二次项**不可分**；这**不**意味着任意静态非线性都不可辨识——更高次项与**支持集之外**的非线性形状仍未知。**该别名本身不产生相位混淆**。
2. **不得**说「jitter 或变驻留一定打破混淆」。抖动改变的是**条件在给定类别下的激励**（conditional excitation within a class）；它**不保证**能把「输入驱动」与「慢状态/相位」分离——若状态本身与时间相关，抖动可能只是把混叠挪到另一维。**没有保证**，只是**比固定周期更可能**提供判别力。
3. **不得**把「周期数据上输入优势不出现」读成「无输入」或「激励不足」。它只是该协议下的**预测比较**结果，可能来自共线、也可能来自读出本身缺少输入驱动成分，两者在本轮数据上**未被区分**。


### 3.2 预测（每条给出「会看到什么」及「被推翻的样子」）

| # | 预测（全部 `[INF]` 候选，非文献结论） | 依据（仅为灵感来源） | 若成立应观察到 | 若被推翻应观察到——以及**它并不证明什么** |
|---|---|---|---|---|
| P1 `[INF]` | 共享核在**已声明的尺度规范**下可跨动物转移，个体差异主要落在 \(g_r,b_r\) | B4（增益的**动机性**定义）；A3（对其他神经元的定性刻板性）；A4（跨神经元×条件的聚类份额） | 整只动物留出时，固定共享 \(k\)、仅拟合 \((g_r,b_r)\) 的误差接近自由形状拟合；残差与相位无系统相关 | 共享核留出误差明显劣于自由形状，或残差随周期内相位/已历半周期数系统偏移 → **提示**形状可变。**注意**：留出误差接近**也不能证明**「H-gain 足够」——它只说明在**该基、该协议、该误差尺度**下加一个共享核没有损失；更丰富的核族可能同样拟合得好，判别力取决于**比较的是哪些核族**，不能由单一拟合优劣反推机制 |
| P2 `[INF]` | **若**存在多尺度适应，\(g_r\) 会在同一记录内随时间漂移 | B1（重缩放）、B2（ms–min 多尺度）、A3（该实现的长时间失配） | 分段估计的 \(g_r\) 呈单调或多相漂移，且长驻留时更明显 | 分段 \(g_r\) 重叠 → 与「记录内**静态**增益」相容。**注意**：稳定的 \(g_r\) **不证明** H-gain 足够，也不证明不存在更慢的、超出记录长度的适应——记录时长本身限制了可检出的漂移尺度 |
| P3 `[INF]` | 饱和静态非线性会**压缩大幅步**的等效增益 | A2「saturating function of step amplitude」（对 ASE 的直接证据，但只在作者测过的幅度范围） | 更大步（如 25↔75 mM）的等效增益低于线性外推；ASER 在小步更敏感 | 等效增益跨幅度近似线性 → 在**所测幅度区间内**可近似线性增益。**注意**：按项目编码 \(u\in\{0,-1\}\)（\(u^2=-u\)），在**已声明的次数 \(\le 2\) 的多项式类内**线性项与二次项不可分；**第三电平只消除该声明类内的线性/二次别名**，并**不识别任意静态非线性**（更高次项与支持集外的形状仍未知） |
| P4 `[INF]` | 在变驻留/变顺序/加第三浓度下，H-gain 与 H-nuisance **更可能**可分（**无保证**） | C4（PE/充分丰富是**收敛性**条件）；协议结构 `[INF]` | 非周期序列上，含输入核的模型相对相位基线的优势**扩大** | 优势不扩大 → **两件事都无法由此断言**：(i) 不等于「激励不足」（抖动只改变**给定类别下的条件激励**，慢状态若随时间变化仍会混叠）；(ii) 不等于「无输入驱动成分」（可能被未建模的状态吸收）。同一观测支持多种解释，需要额外的**干预/测量**才能分辨 |
| P5 `[INF]` | ASER 与 ASEL 的极性不对称**更宜**用独立核而非同核不同号 | A2（ON/OFF 细胞；ASER 对上步下降）、A4（ASEL 对上步、ASER 对下步） | 单核 + 符号翻转的拟合劣于各自核 | 符号翻转核即可解释两者 → 同核异号是可行简化。**注意**：这是**模型选择**层面的结论，不是生物学断言；它也不区分「独立核」与「同核但不同静态非线性」 |
| P6 `[INF]` | 报告器/麻醉/重采样的差异**可能**改变观测增益与时间常数 | A2（YC2.12）、A1（YC2.60 + 减均值除标准差）、A4（GCaMP3、2 Hz、10 mM levamisole） | 跨协议比较时，形状相关量（峰时比、半衰期比）较稳健而绝对增益不可比 | 形状量也系统性移动 → 跨协议形状比较不可靠，只能同协议内检验。**注意**：三种差异**同时**存在（报告器、麻醉、重采样、上游缩放），因此**报告器差异本身不能被当作 g/形状不变性的证据**——观测到的任何相似或差异都是这些因素**共同**作用的结果，无法归因到单一因素 |
| P7 `[INF]` | 「网络状态」是与相位可能共线的第三解释，应显式作为竞争模型 | B5（响应依赖刺激到达时的网络状态）、B6（全脑慢状态） | 加入慢状态代理后，输入核的边际增益明显缩小 | 加入后输入核仍有独立贡献 → 该状态下状态解释不足以吸收。**注意**：反向亦然——加入后缩小**也不等于**状态就是真实机制，可能只是该代理吸收了与被测输入相关的方差（过参数化/共线吸收） |

### 3.3 由可识别性导出的**设计性**结论（不做阈值选择）

- `[INF]` 若同时允许**每记录自由核**与**每记录自由增益**，则 \((k_r,g_r)\) 存在尺度不定性 \(k_r\mapsto c\,k_r,\ g_r\mapsto g_r/c\)；**必须固定核的尺度规范**（或固定共享 \(k\) 并只估 \(g_r\)），否则「增益」与「核幅度」在数值上不可分。这是 Hammerstein 类结构（C1）的经典尺度问题；C1 摘要支持「结构含不可逆非线性与有色噪声时需专门方法」，**但具体定理未读**。
- `[INF]` **尺度规范**：**本轮固定供体形状尺度，不用 DC 归一化；零 DC 时不能设单位 DC。**本项目核为瞬态/导数样（A2 的 transient 行为、双相滤波的负向慢分量），直流增益可能为 **0**；负的直流本身并非无定义，问题只在于**零 DC 时单位 DC 归一化无定义**。该约束仅为消除不可辨识的尺度自由度，不构成对「增益」含义的生物学主张。
- `[INF]` 交叉验证单位必须是**整只动物**（而非帧/通道），否则共享核的估计会被同动物重复记录泄漏；这与 A1 的 24 影片/21 动物结构（本地 manifest 亦为 24/21，主集 20/17）一致。
- `[LIT]` 若要**实测输入**，既有可行做法是**染料共流**：Kato 2014 用逐帧荧光素作为气味浓度代理；Bokman 2024 用 500 nM 罗丹明验证切换准确性。二者都未给出鼻尖绝对浓度，因此新实验若要声称「实测浓度」需另有校准（超出本文件能支持的文献范围）。
- `[LIT]` 若要「非周期」激励，Bokman 的单次 1 min ON/OFF 只是**一次边沿对**；它可检验**步响应形状与基线/偏置**，但**不足以**在一条记录内识别多切换增益。这一点必须写进任何跨协议使用说明。

---

## 4. 数据可得性核查结果（仅元数据，不下载神经载荷）

**核查方法**：figshare API 文章元数据、OSF API 节点与文件清单、OSF 下载链接 HEAD（跟随重定向）、以及对 24 MB zip 的**单次 131072 字节尾部 Range 请求**（已验证 `HTTP 206` 且 `Content-Range` 生效，仅解析中央目录的成员名/大小，**未取任何数据文件**）。未克隆仓库、未下载任何 `.mat`/`.7z`/`.zip` 正体。

| 候选 | 链接 | 许可 | 大小 | 内容（成员级证据） | 输入/报告器/神经元 | 判定 |
|---|---|---|---|---|---|---|
| **figshare 21968078**（Toyoshima/WormTensor） | https://doi.org/10.6084/m9.figshare.21968078 | **CC BY 4.0** | 总计 2,868,027,236 B；`normalize1_withoutremove.zip` **278,922,257 B**；`20221118freezed.7z` 2,589,104,979 B | API `files[]`；描述称是 WormTensor 28 动物全脑活动、且为 Toyoshima 论文数据的超集 | **名义** 50↔25 mM / 30 s 周期；YC2.60 比值 | **不是新输入**：与本地数据同协议同源；`ndownloader` HEAD 经 302 后 **403**（脚本客户端不可下） |
| **figshare 24623805**（补充材料） | https://doi.org/10.6084/m9.figshare.24623805 | **CC BY 4.0** | 总计 689,636,860 B；含 `File7_Data.zip` 388,276,715 B | 44 个成员（图/注 PDF + 一个数据 zip） | 同 A1 | 不是独立神经数据集（图/注为主） |
| **OSF 36ny5**（Bokman 2024） | https://doi.org/10.17605/OSF.IO/36NY5 | **节点许可未声明**（API `node_license=null`）；**文章为 CC BY-NC-ND 4.0** | `Sensory-encoding-main.zip` **23,949,701 B**；sha256 `5927032f…6e2ce`；HEAD Content-Length 同为 23,949,701 | 128 个成员（中央目录）；关键条目：`Data/Experimental data/WTdata.mat` **6,804,685 B**、`unc13data.mat` 3,127,190 B、`unc31data.mat` 3,161,536 B，`Code/` 下逐图脚本；**成员内容未打开**；因此 ASEL/ASER 的可用性仅依据**论文正文报告**的响应，非档案核实 | **单次 1 min ON / 1 min OFF**（30 s 光适应后 presentation@30 s、removal@90 s），**NaCl 50 mM vs buffer**；**GCaMP3**（osm-6 全 amphid）+ 核 mCherry；10 mM levamisole | **本范围内唯一公开且体积小的「不同驻留 ASE 盐」候选**，但多处 **UNRESOLVED**（见下框）：仅单次方波阶跃、内容/许可/OFF 浓度/归一化状态未核实、2 Hz 重采样、报告器与麻醉均不同于 YC2.60 |
| Nat Commun 11842750（Xue 2025） | https://doi.org/10.1038/s41467-025-57051-x | CC BY-NC-ND 4.0 | — | 补充清单 4 个成员，其中 Source Data `MOESM4_ESM.xlsx`（**内容未打开**）；正文「available from the corresponding authors upon request」 | 手动切换 25/75 mM；ASER **GCaMP6s** | **未定位到公开原始逐帧轨迹**（≠ 无此数据） |
| iScience 112215（Wang 2025） | https://doi.org/10.1016/j.isci.2025.112215 | CC BY-NC 4.0 | — | 「available … on request」；「does not report original code」 | ASER/RIC/RIS/AIY 条件化 | **未定位到公开可下载原始时序**（≠ 无此数据） |
| eLife 104456（Hironaka 2025） | https://doi.org/10.7554/eLife.104456 | CC BY 4.0 | — | 仅代码（GitHub + archived copy）；未定位到新沉积 ASE 数据 | 模型；ASER 响应取自既有文献 | **未识别到该文的新实验 ASE 数据** |

**GEO 核查**：NCBI `gds` 两次 esearch（`("C. elegans") AND (ASE OR ASEL OR ASER) AND (calcium OR imaging)`；`Caenorhabditis elegans[Organism] AND calcium imaging`）均 `count=0`、`idlist` 空。**这只能说明 GEO 在这两条查询下无命中，不是全球不存在。**

**UNRESOLVED（必须原样保留，不得在下游当作已知）**

- OSF 36ny5 的 `WTdata.mat` **内部变量名与内容未读取**（仅中央目录成员名/大小）：不能声称其中「确有 ASEL/ASER 轨迹」。表内 6,804,685 B 是 `Data/Experimental data/WTdata.mat` 这个成员的大小，不是 ASE 轨迹的可用性证明。
- OSF 36ny5 的**数据许可未声明**（API `node_license=null`）；文章是 CC BY-NC-ND 4.0，但那不构成数据许可。
- OSF 36ny5 的 **OFF 相 NaCl 浓度**在已读文本中未定位（只读到 buffer 组成与 ON 相 50 mM）；**存储的是归一化前还是后**亦未确认（Methods 只说用 10 帧滑动最小值归一化）。
- **刺激波形**：Methods 只描述「每条件一次 1 min ON / 1 min OFF 方波」。是否存在重复/非周期切换**未建立**；因此只能当「不同驻留的单次阶跃」，不能当非周期多切换序列。
- figshare 21968078 的 **`normalize1_withoutremove.zip` 从未成功下载**（302 → 403），大小仅来自 API 元数据。
- **Willems2005 / Salinas&Thier2000** 无任何库提供摘要 → 仅 META，不可引具体论断。
- **Wills2013 / Gordus2015 / Salinas&Sejnowski2001 / Duncker&Sahani2018** 全文不可得 → 仅摘要级。
- 「是否存在可下载的非周期 NaCl + ASE 钙数据集」= **未解决，不声明不存在**。

**关键结论：外部数据不是现有真实数据增益实验的前提条件。** 上面的候选只影响「跨协议外部验证」这一可选支线，不阻塞本轮设计或拟合冻结。

**关于「非周期输入 + ASE 钙」的诚实结论**：本有界检索**没有**找到同时满足「可下载」「实测（或至少非名义脉冲）的非周期 NaCl 输入」「ASE 钙时序」的数据集。已检索范围：Europe PMC 四组查询（hitCount 109 / 112 / 183 / 447 / 29）、Crossref 书目查询、OpenAlex DOI 查询、figshare 文章搜索 1 次（0 结果）、GEO 2 次（0 结果）、8 篇 C. elegans 化学感觉全文的 Data availability 小节。**不得**据此声称该数据集不存在；只能说本范围未发现。最接近的真实机会是 **OSF 36ny5 的单次 1 min 步进存档**（不同驻留、体积小、公开；**论文正文报告了 ASEL/ASER 响应，但档案内部未打开**）——但它**不能**被表述为「同协议跨协议验证」，也**不能**在未说明报告器/麻醉/重采样差异的情况下与 YC2.60 结果并列。

---

## 5. 逐篇「本文不能说什么」汇总（防止被下游误引）

| 文献 | 最容易被误用的表述 | 实际边界 |
|---|---|---|
| A1 | 「作者已证明 ASE 响应形状跨动物共享」 | 共享的是全脑 motif；作者同时强调 large individual differences；输入为切换溶液、无逐帧浓度 |
| A2 | 「ASE 响应是线性的/有已知时间常数」 | 只给 transient + 幅度饱和 + 10–60 s 步长内极性一致；无时间常数数值、无跨动物核检验 |
| A3 | 「C. elegans 化学感觉神经元响应跨动物刻板 ⇒ ASE 也如此」 | 研究对象是 **AWC/ASH**，刺激为气味/甘油等；且作者明确报告长时程失配，指向额外适应 |
| A4 | 「75% 响应同簇 ⇒ 形状通用」 | 跨神经元×条件聚类；每条件单边沿；幅度/基线定义是特定分析选择 |
| A5 | 「ASER 数据已公开」/「ASER 无原始数据」 | 两个方向都越界：已核实的是**未定位到公开原始逐帧轨迹仓库**，且 `MOESM4_ESM.xlsx` **内部未打开**；正文明确写 additional information **upon request** |
| A6 | 「ASER 响应已被模型解释」/「该文有 ASE 数据」 | 作者明确把 ASER 的 context-dependent 响应排除并列为局限；**未识别到该文的新实验 ASE 数据** |
| A7 | 「条件化证明是增益变化」/「作者无数据」 | 通路/幅度层面，未分离增益与形状；可获得性只核实到「未定位到公开可下载原始时序」 |
| B1/B2 | 「ASE 有多尺度适应」 | 摘要级、非 ASE、非盐 |
| B3 | 引用具体增益机制定理 | **META only**，无摘要，不可引具体论断 |
| B4 | 「增益调制已在本数据中被证实」/「B4 定义了核形状不变」 | 只提供**增益调制**的操作定义（改变增益/敏感度而不改选择性），且原语境是**两输入**乘法整合；不蕴含「脉冲响应核形状不变」；本文未做该检验 |
| C1 | 「Hammerstein–Wiener 定理保证可识别」 | 摘要级；具体可识别性条件未读，全文不可得 |
| C2 | 引用 PE 定理 | **META only**；PE 的必要/充分表述改引 C4（FT） |
| C3 | 「该综述给出了 ASE 建模规范」 | 60 词摘要；仅一般性方法学引用 |

---

## 6. 检索缺口与失败（完整记录见 `retrieval_manifest.json` → `api_gaps` / `fulltext_status`）

**检索规模的实际记录（如实报告，不留「≤40」的假象）**：`retrieval_manifest.json` 记录了 **50 条日志条目**，它们合计发出 **80 个独立 HTTP 请求**——超出最初「~40 次调用」的规划目标约 **2 倍**。放大原因有三：(a) 批量条目按 HTTP 计（例如一次 Crossref filter 覆盖 4 个 DOI、一次 Europe PMC 循环取 4 篇 fullTextXML、一次 NCBI efetch 取 5 篇、一次 supplementaryFiles 取 4 篇、一次 OpenAlex 取 5 个 work）；(b) 对 500/429/403 的**重试**（Europe PMC fullTextXML 对 5 篇文章各重试一次；Semantic Scholar 429 重试一次；DiVA 与 figshare 的 HEAD 跟随重定向）；(c) Europe PMC fullTextXML 失败后回退到 NCBI eFetch。**此后未再发起任何请求**；本条及其余修正全部基于已收集材料。

1. **Europe PMC 不覆盖控制/自动化文献**：`TITLE:"Identification of Hammerstein-Wiener models"` 与 `TITLE:"A note on persistency of excitation"` 均 `hitCount=0` → 改用 Crossref 书目查询定位 DOI。这是**覆盖缺口**，不是论文不存在。
2. **Europe PMC `fullTextXML` 对 5 篇非 OA 的 PMC 托管文章连续返回 HTTP 500**（PMC4112952、PMC2984562、PMC4821011、PMC2887717、PPR11011；各重试一次仍 500）→ 仅 Kato2014/Suzuki2008 通过 NCBI eFetch 拿到 `<body>`；Gordus2015、Salinas&Sejnowski2001、Duncker&Sahani2018 **全文不可得**，按 ABS 引用。
3. **Cell Press 与 bioRxiv 对脚本客户端返回 403**（Neuron/Cell PDF、bioRxiv PDF）；DiVA 的 minted OA 链接返回反爬中转页、`FULLTEXT01.pdf` 404 → **Wills2013 仅摘要**。
4. **Willems 2005 与 Salinas&Thier 2000 无摘要**（Crossref/OpenAlex/Europe PMC/S2 皆无）→ 只能 META。
5. **候选标题线索作废一条**：`"Multiple timescales of adaptation in a neural code"` 在 Europe PMC `hitCount=0`；Crossref 最佳匹配为 Fairhall 2001 *Efficiency and ambiguity in an adaptive neural code*。**该标题不应作为文献被引用**（原文可能来自讲座/综述转述）。
6. **Semantic Scholar 无 key 时 4 次调用中 2 次 HTTP 429**；重试一次仍 429，未继续重试。
7. **Europe PMC `supplementaryFiles`** 对 PMC4112952 返回 `errCode 0` + "not open access one"、PMC11842750 返回 500、PMC8429449 404 → **未能取到任何 ASE 逐帧补充数据 URL**。
8. **图注/正文分页不可得**：PMC/JATS 无页码，故本文件以「小节标题 + 首句锚点」定位，**不伪造页码**。

---

## 7. 给设计方的移交要点（不改模型、不设阈值）

1. 「共享核」在文献上**有先例但没有 ASE 的直接证据**（A3 对其他神经元、A4 是跨神经元聚类）。因此新实验应把 P1 当作**待检验**，而不是先验。
2. 「增益」可**以 B4 为动机**操作化为「改变增益/敏感度而不改选择性」；但「固定时间核 + 只变增益」是**额外的、更强的结构假设**，不是 B4 的等价条件。若残差显示相位或已历半周期依赖，则提示形状/状态可变，应转向 H-shape 并保留 H-gain 作为受**尺度规范**约束的受限参数化。
3. 「二水平周期输入 + 相位基线」的问题**必须分层表述**：已观察的只是**命令设计矩阵 `[u,f1,f3,f10,f30]`** 在 dt=0.25 s、540 s 的固定二水平示例上 rank=5，且**不含钙历史列**，实际 Toy 各供体 fold 矩阵秩**未审计**（L1）；六列 sin/cos(1,3,5) 与 U 是不同有限基，**不得未验证即称精确共线**，并集矩阵秩**未计算**（L2）；真正**无法用任何模型解决**的只是**对未受限时间/状态解释（L3）**的判别，属**协议激励能力**，不是代数不可辨识，也不是 C4 定理推论。变驻留/变顺序/加浓度**提高**判别可能性但**不保证**分离；也不能靠换模型/改阈值解决 L3。
4. 若要引用「实测输入」，可引 A3 的**逐帧染料代理**与 A4 的**罗丹明切换校验**作为已有做法，但两者**都不是鼻尖绝对浓度**；不要写成本数据已具备。
5. 跨协议使用 OSF 36ny5 时，必须同时声明：单次 1 min 方波、2 Hz 重采样、GCaMP3、10 mM levamisole、基线为 10 帧滑动最小值、无鼻尖浓度；**不可**写「同协议数据已在手」。
6. 若需要「状态」竞争解释的文献锚点，用 B5（刺激到达时刻的网络状态决定响应）与 B6（全脑慢状态），并明确二者对象不是 ASE 盐。

---

### 复跑命令（可审计）

```bash
cd experiments/toyoshima_gain_kernel_20261030/literature
# 本次取数记录在 retrieval_manifest.json（逐条含端点/查询/状态码/字节数/形状校验），无额外日志文件
# 关键端点（均无需密钥）：
#  Europe PMC: https://www.ebi.ac.uk/europepmc/webservices/rest/search
#              https://www.ebi.ac.uk/europepmc/webservices/rest/{PMCID}/fullTextXML
#  NCBI:       https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=...&retmode=xml
#  Crossref:   https://api.crossref.org/works/{doi}
#  OpenAlex:   https://api.openalex.org/works/doi:{doi}
#  Figshare:   https://api.figshare.com/v2/articles/{id}
#  OSF:        https://api.osf.io/v2/nodes/{id}/files/osfstorage/
#  arXiv:      https://export.arxiv.org/api/query?id_list={id}
```
