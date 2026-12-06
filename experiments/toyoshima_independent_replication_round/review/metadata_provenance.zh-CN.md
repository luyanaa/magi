# 独立动物 Card A：record 4 元数据预检

_仅限预选元数据、NPY header、trial metadata 与完整文件哈希；未解码神经信号，也未评估目标。_

---

## 📋 选定记录与候选支持

按固定规则（同源 `cleandata_smoothened2`、salt、anesthesia 0、首个 nominal switch 30 s、半周期 30 s、动物不同于 sample 6；至少 17 个完整 60 s 周期；再按与 sample 6 精确 `rate_hz` 的绝对距离排序），sample 4 / animal 4 / `180711d` 排名第一。候选周期数使用 NPY header 的实际帧数和精确 `rate_hz × 30 s` 时间参数；无神经 payload 解码。

| sample_id | animal | NPY frames | 完整周期 | `|Δ rate_hz|` | 合格 |
|---:|---:|---:|---:|---:|:---:|
| 4 | 4 | 6000 | 17 | 0.0051088820747695 | 是 |
| 5 | 5 | 6000 | 17 | 0.005232611838029 | 是 |
| 1 | 1 | 6000 | 23 | 1.5870570830560436 | 是 |
| 3 | 3 | 3000 | 8 | 0.006173220279967 | 否 |
| 7 | 7 | 6000 | 16 | 0.010116596815950 | 否 |
| 2 | 2 | 6000 | 16 | 0.010997585618095 | 否 |
| 8 | 8 | 2450 | 6 | 0.012160769103434 | 否 |

Record 4 的实际 signal header 为 `(58, 6000)`、`float32`、C-order、channel-first；literal labels 共 58 个，顺序与唯一性均已核对，完整标签列表见 [`metadata_preflight.json`](metadata_preflight.json)。不按 sample 6 的 83 通道硬匹配。

## ⚙️ 时钟、周期与缓冲区

精确时钟采用 manifest `rate_hz=5.7136388215399005`，不是 6 位小数的 `fps=5.713639`（差 `1.7846009914279648e-7`，小于该精度的 `5e-7` 半单位）；manifest `dt_s=0.17501981333333333` 与 `1/rate_hz` 相符。首个 switch 与半周期均为 30 s；由精确 rate 得到 frame 值 `171.409164646197`，而 manifest frame 字段只保留 `171.409`。

按完整周期边界 `floor(first + 2k × half_period)`，6000 帧支持 17 个完整周期，边界为 `[171, 514, 857, 1199, 1542, 1885, 2228, 2571, 2913, 3256, 3599, 3942, 4285, 4628, 4970, 5313, 5656, 5999]`。名义整周期为 60 s / 342.818329292394 frames。Nominal stimulus header 是 `(1, 6000)` `float32`；35 个半开 trial intervals 见 JSON。精确 `rate_hz × 30 s` 再生全部 stored intervals；若直接以 manifest 三位小数 frame 字段重建，interval 索引 20、21 的边界各有一帧差异。两种值导出的完整周期边界相同；此精度差异须在新 protocol 中显式处理，不应静默等同。

- 预期 native buffer `L=344`；沿用 record-6 lag taps：`[0, 1, 2, 3, 5, 8, 12, 18, 27, 41, 61, 91, 136, 202, 277, 343]`。
- 预测 horizons `[1, 6, 29, 58, 171, 343]` 帧对应 nominal row-clock 秒 `[0.175020, 1.050119, 5.075575, 10.151149, 29.928388, 60.031796]`；不是实测物理延迟。

## 🔐 输入哈希与执行边界

| 输入 | 字节数 | SHA-256 |
|---|---:|---|
| `calcium/4.npy` | 1,392,128 | `b215b7e170de912b83c4008f65713409613d0d97d2e98d4346ff75bc114a9077` |
| `calcium_ids/4.txt` | 300 | `24b8776e1eb6020bb04020e2fa13b8a0f2fa3389bd63b06082cef7eaaee820ea` |
| `stimulus/4.npy` | 24,128 | `8a5d6a0209de54a68eb893081f8f29d306dae19787ec2491f75739fa9e75565e` |
| `stimulus_trials/4.json` | 481 | `ebb6d83b7d5668daa1afaea066959a1042169c488e9e63828da79a506b84e352` |
| `manifest.csv` | 3,522 | `5dad5be8ed3c7f9137629a769221b1803d142d7d844220d060b19e864ab2f182` |

Metadata/header/hash-only preflight completed with exit 0 (`in-memory` standard-library Python cell; no repository file writes); `target_evaluation=false`. Both calcium and stimulus NPY payloads remained undecoded; no neural numeric values, finite/amplitude checks, plots, fits, or scores were run. Full candidate details, every label, every trial interval, and provenance flags are in [`metadata_preflight.json`](metadata_preflight.json).

Resource detector command: `existing .venv/bin/python get-available-resources/scripts/detect_resources.py --skip-accelerators`, exit 0. Generic constraints only: effective CPU capacity 6 logical CPUs, host hard memory limit 8 GiB, available memory unknown. Plan subsequent analysis as one process / one math thread and at most 8 GiB; accelerator checks were skipped and GPU use remains untested. No resource fingerprint was persisted.

## ⚠️ Exposure与后续边界

既有 closure pilot protocol / record-6 preflight 记录 sample 6 / animal 6 为该 pilot target；data-contract 与该 protocol 的有限 membership metadata 未证明 record 4 在整个 legacy project 中从未被使用。Record 4 是不同物理动物，但 prior exposure across the legacy cohort is unknown；不得称为 project-unseen、blind 或 fresh data。

此交付止于 Parent 释放前的 metadata preflight。新 protocol/source 与 record 4 payload 的任何读取、模型运行或目标评估均未发生。