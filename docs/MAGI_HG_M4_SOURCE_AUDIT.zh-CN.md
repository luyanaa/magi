# MAGI-HG M4｜只读源侧分片盘点与 AP 同步辅证审计

> **仅元数据与 AP `.meta` 头审计，零事件/波形载荷、未建任何切分、未评分。** 对 M4 冻结六只新候选（rank `31–36`）完成只读源侧盘点与第 36 只补齐 footer 检查，并将「源侧时间分片盘点」与「AP `.meta`/`.sync` 词干配对辅证」拆为两个独立登记表归档，不做自动晋级或规则回改。

---

## 先锁协议与实现，再发 S3 请求

1. **协议先封存**：修复预锁 [源审计协议](../results/magi_hg/m4_ibl_source_audit_v1_protocol.json) 中 `m0_ibl_ranges.py` 的摘要笔误后提交为 `f97e069cd2`（SHA-256 `a9f8f74c10efee112b205c0b4824065033a53d7dae8dc8d0832736151cab2c29`），早于任何对象请求。
2. **实现先通过单测并提交**：[m4_ibl_source_audit.py](../experiments/magi_hg_round/m4_ibl_source_audit.py) 与 [test_magi_hg_m4_ibl_source_audit.py](../tests/test_magi_hg_m4_ibl_source_audit.py) 提交为 `dc19c87`、`8a7f3e4`；运行前定向回归 `34` 项全通过。
3. **只读范围约束**：每鼠限 `18` GET / `1,572,864` B；显式禁止读取 `.bin`、`.cbin`、`.ch`、`.npy`、`.npz`、`passingSpikes` 数据列块或列页索引、行为及 AP/LF 波形；AP `.meta` 仅在内存提取非敏感数值字段（`imSampRate`、`nSavedChans`、`fileTimeSecs`、`fileSizeBytes`、`typeThis`），不保存原始文本与本机路径。

---

## 一、源侧时间分片与 Rank 36 Footer 审计（`partition_audit_registry`）

六只候选的公开 S3 会话清单均与 `m4_ibl_fit_first_v1_admission.json` 的先前回执 **100% 字节与 SHA-256 一致**（`6/6`）。六只中没有任何一只拥有可独立校验时间界的源侧训练分片：除冻结修订 `alf/<probe>/pykilosort/#2024-05-06#/` 内的 `35` 个常规产物外，仅见整段会话级 `spikes.*.npy` / `_phy_spikes_subset.*`、另一探针目录（rank 33/34 各忽略 `91` 个 `probe01` 对象）及原始电生理 `.cbin/.ch/.meta/.sync`（不属于独立计时分片）。

| Rank | 受试鼠 | 探针 | 清单快照一致 (键数) | 冻结排序目录 / 其他 ALF / 会话级 / Raw 伴随对象 | Footer 来源 | 行组数 / 页索引广告 | 可隔离 180 s 训练方案 |
|---:|---|---|---|---:|---|---:|---:|
| 31 | `ZFM-01576` | `probe00` | 一致 (`150`) | `35 / 10 / 7 / 13` | 复用入组回执（`0` GET） | `4` / `False` | `0 / 59`（均跨 `t_fit_stop` 且共用组） |
| 32 | `ibl_witten_18` | `probe00` | 一致 (`134`) | `35 / 10 / 0 / 11` | 复用入组回执（`0` GET） | `6` / `False` | `0 / 59`（均跨 `t_fit_stop`，`57` 共用组） |
| 33 | `DY_018` | `probe00` | 一致 (`269`) | `35 / 17 / 7 / 13` | 复用入组回执（`0` GET） | `5` / `False` | `0 / 59`（均跨 `t_fit_stop`，`55` 共用组） |
| 34 | `ZFM-02368` | `probe00` | 一致 (`259`) | `35 / 17 / 7 / 13` | 复用入组回执（`0` GET） | `6` / `False` | `0 / 59`（均跨 `t_fit_stop`，`53` 共用组） |
| 35 | `CSHL049` | `probe00` | 一致 (`143`) | `35 / 10 / 0 / 13` | 复用入组回执（`0` GET） | `2` / `False` | `0 / 59`（均跨 `t_fit_stop` 且共用组） |
| 36 | `ibl_witten_13` | `probe01` | 一致 (`149`) | `35 / 17 / 0 / 14` | **只读实测（`3` Range GET）** | **`9` / `False`** | **`0 / 60`（全部 `60` 个起点均跨组终点）** |

- **Rank 36（`ibl_witten_13`）补充审计详情**：`passingSpikes.table` 唯一对象的 footer SHA-256 为 `af052c382234695bb6fde4333c19d940d1632276088f2e48cb4c0f364a934798`（`metadata_bytes = 8,731`、`upper_bytes = 116,520,230`）；共 `9` 个行组（row group 0–7 各 `1,048,576` 行，row group 8 为 `753,152` 行），均未声明 `column_index` 或 `offset_index`。其中 row group 0 时间跨度为 `[-6.453 s, 751.384 s]`，因此 `60` 个候选三段（`[0,180]..[1770,1950]`）全部越过训练终点（`fit_groups_cross_fit_stop = 60`、`54` 个与校准或留出共用行组），与前 5 只完全一致地在物理层面阻断隔离拟合。

---

## 二、AP `.meta` 与 `.sync` 词干配对辅证（`ap_corroboration_registry`）

| Rank | 受试鼠 | AP `.meta` 数 (`不同摘要`) | `.sync` `.npy` 数 | 唯一匹配词干（含 `imec`） | `imSampRate` / `nSavedChans` / `fileTimeSecs` | 辅证结论 |
|---:|---|---:|---:|---|---|---|
| 31 | `ZFM-01576` | `1` (`1`) | `1` | `ephysData_g0_t0.imec0` | `30000.0` / `385` / `6558.313 s` | `unique_ap_and_sync_stem_match` |
| 32 | `ibl_witten_18` | `1` (`1`) | `1` | `ephysData_g0_t0.imec` | `30000.0` / `385` / `4893.128 s` | `unique_ap_and_sync_stem_match` |
| 33 | `DY_018` | `1` (`1`) | `1` | `ephysData_g0_t0.imec0` | `30000.0` / `385` / `4296.023 s` | `unique_ap_and_sync_stem_match` |
| 34 | `ZFM-02368` | `1` (`1`) | `1` | `ephysData_g0_t0.imec0` | `30000.0` / `385` / `3350.972 s` | `unique_ap_and_sync_stem_match` |
| 35 | `CSHL049` | `1` (`1`) | `1` | `ephysData_g0_t0.imec` | `30000.0` / `385` / `4172.982 s` | `unique_ap_and_sync_stem_match` |
| 36 | `ibl_witten_13` | **`2` (`2`)** | `1` | `ephysData_g0_t0.imec` | `g0_t0`: `30000.0` / `385` / `4655.363 s`（配 `.sync`）<br>`g1_t0`: `30000.0` / `385` / `1671.431 s`（无对应 `.sync`） | `stem_join_corroborated_despite_multiple_ap_meta` |

- Rank 36 的 `raw_ephys_data/probe01/` 下同时存在两个摘要不同的 AP `.meta`（`g0_t0` 摘要 `e2da7f1e148311a835bae610f3d5ccc60377352d6877bd7fb059bb273f0802f1`，`16,712 B`；`g1_t0` 摘要 `0575d5583e7733cc4d6442132e3a91fc73dcdd3a6c5b29d7fab07cac4650bdb3`，`16,734 B`），且仅有唯一的 `.sync` 对象匹配 `ephysData_g0_t0.imec`。依协议口径，此结果仅作为**源侧文件配对辅证**，不等同于真实时间映射验证，亦不自动放宽既有 `m0`/`fit_first` 全文件唯一性门槛。

---

## 三、传输总账与验证

- **传输回执**（[m4_ibl_source_audit_v1_results.json](../results/magi_hg/m4_ibl_source_audit_v1_results.json)）：总计 **`16` 次只读 GET、`511,423` 字节**（rank `31–35` 各 `2` 次 GET：`69,967` / `64,246` / `109,147` / `107,071` / `66,917` B；rank `36` 为 `6` 次 GET：`94,075` B）；`spike_column_bytes_requested = 0`、`sync_array_bytes_requested = 0`、`waveform_bytes_requested = 0`。
- **独立复算与测试**：从归档 JSON 独立重算 rank 36 `m4.projections(...)` 全部 `60` 个网格窗口投影与预算/回执约束，完全一致；最后一次代码改动后运行回归测试套件（`test_magi_hg_m4_ibl_source_audit.py`、`test_magi_hg_m4_ibl_fit_first.py`、`test_magi_hg_m4_multiscale.py`、`test_magi_hg_m2_ibl_loao_v3.py`、`test_magi_hg_m0_ibl_ranges.py`）**`34 passed in 0.40s`**（0 失败、0 跳过）。
- **结论与接续**：rank `31–36` 的公开 Parquet 源对象全部缺乏可物理隔离的 180 s 训练行组（`0/6`）；后续若需重新准入新小鼠，仍需由独立源侧或保管方先拆分并提供可按字节单独验证边界的训练分片。Blind-6、`salt`、`taxis`、人脑与刺激试验均保持严格未读取。
