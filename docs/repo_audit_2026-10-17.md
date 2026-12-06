# Repo 审计报告 — brain_moe_pinn

**审计日期**：2026-10-17
**审计范围**：整个工作副本 `~/.../マイドライブ/brain_moe_pinn`（HEAD `b2c68e0`，2026-10-10）
**方法**：git 内部状态、工作树体积、依赖环境、测试健康度、provenance 体系抽查；**未修改任何代码或数据**

---

## 0. 一句话结论

**科学严谨度是这个仓库最强的资产，工程与数据卫生是它最弱的一环。**
研究侧已经把"什么算证据、什么不算证据"写到了罕见的水准（预注册、独立评审、HOLD gate、口径边界声明）；但**这些工作有相当一部分只存在于工作树里、躺在一个云同步目录中，而且整条分支因为一个 225 MB 的文件根本推不上 GitHub。** 当前最大的风险不是"结论错了"，而是"结论可能丢失或无法复现"。

---

## 1. 风险登记册（按处置优先级）

| # | 级别 | 风险 | 证据 | 影响 |
|---|---|---|---|---|
| R1 | **P0 阻断** | 未推送的 8 个 commit 里含有 225 MB 单文件，`git push` 会被 GitHub 拒绝 | 提交 `fd323c0` 新增 `results/path_decoder_m6_endpoint_b4_evaluation.json.gz` = **225,394,892 B**；`master` 领先 `origin/master` **8 个提交** (0/8) | 分支事实上被"卡在本地"，无法备份、无法协作 |
| R2 | **P0 合规** | `models/` 内混入第三方晶圆厂 PDK（SMIC 55LL） | `models/simulator_version.txt` 首行："No part of this file can be released without the consent of SMIC."；含 hspice / spectre / StarRC / EMX tech file，18 MB | NDA 级 IP 落在个人云盘同步目录里；一旦打包、`git add -A` 或分享即泄密 |
| R3 | **P0 数据安全** | 整个仓库放在 Google Drive 同步目录中，`.git` 272 MB + `results/` 4.7 GB 持续同步 | 路径即 `GoogleDrive-.../マイドライブ/`；工作树 5.8 GB（不含 `.venv` 795 MB） | 云同步写冲突可损坏 git 对象库；5.8 GB 反复同步；研究数据落在个人账号 |
| R4 | **P0 单点故障** | 约一周的**核心**工作全部未提交 | 141 项 untracked + 12 项 modified；含 spectral closure 全程序（`core/spectral_bridge.py`、4 个 diagnostics、**5 篇 docs 含 151 KB 的 closure 文档**、98/133 个 `tools/*.py`、25/60 个 tests、`results/closure`、`results/blocker_b`、`results/reproducibility`） | 一次误删 / 同步冲突 = 一周成果归零 |
| R5 | **P0 可复现** | 无任何依赖清单 | 无 `requirements*.txt` / `pyproject.toml` / `environment.yml`；`ENVIRONMENT.txt` 自述 "pip freeze unavailable"；`.venv` 被 gitignore 且不完整（有 torch 2.14.0/numpy 2.4.6/scipy 1.17.1/einops，**缺** pandas/sklearn/transformers/deepspeed/statsmodels） | 换了机器/换人无法重建环境，等于不可复现 |
| R6 | **P1 研究** | 分布保真度距自设门槛差 1–3 个数量级，且**尚无确证性结果** | README 自述：held-out W1 **0.837** vs 门槛 0.05、mean KL **14.72** vs 门槛 5、kernel transition **5.26**；P5-A-v2 确证执行 **HOLD**；C0/C0v1 阻断、192D/G4/MAGI 全部 gated | 核心主张（学习到可生成的大脑动力学）目前只有描述性证据 |
| R7 | **P1 研究** | 验证集极小 | 已完成的 T4 M-sweep 只评了**两个** validation window（`toyoshima_salt__10`、`__4`），README 明确标注 "descriptive"、不计算 aggregate rank | 任何分布性结论都可能被两窗口噪声主导 |
| R8 | **P1 研究** | 控制通路"实质未被牵引" | README：drive-aligned window 上真实驱动只把 free run 推动 **0.4%（salt）–1.8%（Randi）**，与真实效应方向余弦 ≈ 0 | 干预/因果能力等于未验证 |
| R9 | **P1 溯源** | 密封产物的 provenance 未绑定到 git 提交 | `ARTIFACT_LEDGER.json` 自述："The analysis working tree is Drive-synced and **carries no git metadata**, so script provenance is by sha256[:16]"；`SOURCE_SHA256SUMS.txt` 仅覆盖 **84** 个文件（追踪文件 265 + untracked 141） | 无法回答"这个结果出自哪个 commit" |
| R10 | **P2 工程** | 巨型单体文件 | 根 `__init__.py` **95 KB**、`README.md` **143 KB**、`train.py` 45 KB、`training/training_loop.py` **~218 KB** | 评审/合并成本高，易引入静默回归 |
| R11 | **P2 工程** | 脚本蔓延 + 无 CI | `tools/*.py` **133** 个（98 个未追踪），多为一次性 audit 脚本；未见 CI 配置 | 无法保证"提交即健康" |
| R12 | **P2 环境** | 1 个测试在当前沙箱失败 | `test_p5_a_v2_inference_repair.py::test_output_pair_publication_refuses_competing_destination` → 硬链接 `EEXIST`，栈显示来自沙箱 shim（`sitecustomize.py:501`）；**本地 83 passed** | 疑似沙箱文件系统限制，非代码缺陷；需沙箱外复核 |

---

## 2. 研究完整性专项（这部分做得很好，仅列需收紧处）

**已经做对的**（应保持）：
- 预注册 + 独立只读评审 + 显式授权 gate（`docs/p5_a_v2_*.md` 四篇）
- 明确的 claim 边界：GENERIC 只作为 inductive bias、TE 值只在边界密度与逆过程给定时才输出、cross-source 一律标 exploratory
- "Wilson 含 0.95 只是兼容性检查、不是 95% 覆盖的证据" —— 这种自我设限在同类项目中极罕见
- 大样本量的 nonmonotone 结果**拒绝**事后挑格子（"Do not use a larger existing cell as a post hoc escape"）

**需收紧的三处**：
1. **描述性证据 vs 可发表主张的边界**：README 的 "Completed real-data Colab T4 sweep" 表格极易被外部读者当成结论读。建议在该表上方加一行硬性标注（样本 = 2 窗口、非 CRN、不可排名），或把该表移入附录。
2. **provenance 闭环**（R9）：把 `ARTIFACT_LEDGER.json` / `SOURCE_SHA256SUMS.txt` 纳入版本控制，并让每条 artifact 记录**本次 commit SHA**，补齐 84 → 全量文件。
3. **验证集扩容优先级**（R7）：在讨论任何分布性改善之前，先把 held-out 窗口/个体数提到能支撑最小可检验效应的规模 —— 否则 M-sweep 的结论永远停在 descriptive。

---

## 3. 下一步路线图

### 阶段 0：先止血（24–48 h，只做防护、不碰研究）

**S1 — 把工作树从云盘里救出来（最优先）**
把仓库移到本地磁盘，Drive 只保留打包快照：
```bash
# 1) 立即做一份冷备（不依赖 git）
rsync -a --exclude '.venv' --exclude '.git' \
  "~/.../マイドライブ/brain_moe_pinn/" ~/backup/brain_moe_pinn_20261017/

# 2) 在本地磁盘重建工作副本
git clone "~/.../マイドライブ/brain_moe_pinn" ~/dev/brain_moe_pinn   # 只带已提交历史
# 再把 141 项 untracked 用第 3 步的方式补进去
```

**S2 — 清掉 PDK 污染（R2）**
```bash
mv models ~/quarantine/smic_pdk_55LL_$(date +%Y%m%d)   # 先隔离，不直接删
printf '\n# Foundry PDK / foreign sync artifacts\nmodels/\n' >> .gitignore
```
随后**检查 Google Drive 的分享设置**，确认 `models/` 所在目录没有对外共享。

**S3 — 恢复可推送状态（R1）**
225 MB 文件已在未推送提交里，改历史最干净：
```bash
# 方案 A（推荐）：用 git-filter-repo 摘掉大文件，再补 .gitignore
git filter-repo --path results/path_decoder_m6_endpoint_b4_evaluation.json.gz \
                --path results/path_decoder_m6_resources.tar.gz \
                --path-glob 'results/*.tar.gz' --path-glob 'results/*.gz' --invert-paths
printf '\n# Large run artifacts (use external storage)\nresults/**/*.gz\nresults/**/*.tar.gz\n' >> .gitignore
# 大产物改由对象存储/Drive 归档，仓库里只留摘要 JSON + SHA
```
> 注意：`results/path_decoder_m6_resume_latest.tar.gz` 等**已在 origin/master**，改历史会强制推送 —— 若该仓库有协作者，先确认。

**S4 — 固化环境（R5）**
```bash
.venv/bin/pip freeze > requirements.txt      # 当前 venv 只够跑 C. elegans 路径
# 另建 requirements-full.txt 记录 transformers/deepspeed/mamba_ssm 等主干依赖及版本
```

**S5 — 第 4 项抢救：把未提交成果分批提交（R4）**
不要 `git add -A`。按主题分 4–6 个提交，顺序建议：
`tests/` + `tools/` 的 closure 套件 → `core/spectral_bridge.py` + `diagnostics/*` → `docs/*.md` → `results/reproducibility/`（小文件）→ `results/closure/*.json`（只留 JSON，去掉大数组）。

### 阶段 1：把"哪条主张算数"定下来（1–2 周）

当前状态是"多 strand 并置、全部 gated"，这很稳健，但也意味着**没有任何一条走到可交付**。建议二选一收敛：

- **选项 A（研究优先）**：授权并跑完 **P5-A-v2 设计扩张**（`p5_a_v2_design_expansion_protocol_v1.md` 已冻结），拿到第一个有授权的确证结果。前提是先把覆盖准则换成一侧精确二项下界（评审已建议）。
- **选项 B（模型优先）**：把 **验证集从 2 个窗口扩到 ≥10 个体 × 多窗口**，重跑 M=1/3/6/15 sweep，让分布性指标第一次具备可检验性（R7/R6）。

两者都不建议同时上。附带动作：
- 重跑 `tools/intervention_eval.py` 在 `partition_generic_batch` 修复后的 checkpoint 上（R8），再决定是否加 intervention loss。
- 补齐 provenance（R9），把 ledger 与 commit SHA 绑定。

### 阶段 2：工程债务（1 个月，可并行）

- 加最小 CI：`pytest -q` + `py_compile`，先只跑 CPU/offline 子集（当前 630 收集 / 本地 83 passed 说明子集很快）。
- 拆分 `__init__.py`（95 KB）与 `training_loop.py`（~218 KB）为模块包；`README.md` 拆成 `docs/architecture.md` + `docs/status.md`。
- `tools/` 归档：把一次性 audit 脚本移入 `tools/audit/` 并按研究阶段编号，或迁到 `archive/`。
- 沙箱外复核 R12 那 1 个失败测试，确认是纯文件系统语义问题后加 `skipif`。

---

## 4. 附：本次审计的关键原始数字

| 指标 | 值 |
|---|---|
| HEAD | `b2c68e0` (2026-10-10) |
| 本地领先 origin/master | 8 commits（含 1 个 225 MB 文件）|
| 追踪文件 / untracked 条目 | 265 / 141 |
| 工作树体积（不含 `.venv`）| 5.8 GB（`results/` 4.7 GB、`.git` 272 MB、`models/` 18 MB）|
| `.git` 松散对象 | 270.5 MB（未 gc）|
| 测试收集 / 本地子集结果 | 630 collected / 83 passed, 1 failed(沙箱) |
| 依赖清单 | 无 |
| 已提交结论的验证集规模 | 2 个 validation window |
