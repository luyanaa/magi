# MAGI-HG P0 M0-IBL｜第三鼠限量入库增补

[增补协议](../results/magi_hg/m0_ibl_range_v1_protocol.json)与[原版验收](MAGI_HG_M0_IBL_EXECUTION_ACCEPTANCE.zh-CN.md)独立封存。原版两鼠及 `coverage_verified=false` 不重算、不改写；不接入 Blind-6 或斑马鱼数据。

## 预锁规则

原版因 `passingSpikes.table` 整文件超过 96 MiB 而排除的 10 鼠，只查 [IBL BWM 公开存档](https://registry.opendata.aws/ibl-brain-wide-map/)的对象清单及 Parquet 页脚。按原排序，三列 (`times`, `samples`, `clusters`) 的**全 row group 投影上界**计划在 96 MiB 内的四鼠依次为 `CSH_ZAD_019`、`ZM_2241`、`CSH_ZAD_029`、`CSHL052`。排序文件键、体积、ETag 与页脚 SHA-256 一并预锁。此阶段未读取新增鼠的事件行、AP 值、轮/试次值或预测结果。

按原顺序找出同时通过发布端单元、Allen CCF 和完整 AP 代理计数门的第一只；每区 20 单元，不换脑区、不降档。只允许它进入时序入库，之后失败也不换鼠。`q_AP≥3` 仍是与原版相同的发布端振幅／去条纹 AP RMS 代理。

## 执行与验收

用 [S3 Range GET](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html)及 `If-Match` 核对 206、ETag、区间和长度。保留整段排序事件的**两列时钟**（`times`、`samples`），使原版 2,048 点锚内 AP 核验及全轴单调检查完全不变。簇 ID 列仅下载与首个 300 秒共同窗口相交的 row group，并在分箱前裁掉窗外行；不读其他三个排序字段。不放宽 AP 残差、Bpod、行为覆盖、单元支持度及时间切分；基线仍仅用神经数据。窗口定义和质量仍基于离线发布产物，不作实时可用性或迁移裁决。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
uv run --offline --no-project --python 3.12.16 --with numpy==2.4.6 --with pyarrow==26.0.1 \
  python -m experiments.magi_hg_round.m0_ibl_supplement --cache "$HOME/Library/Caches/magi-hg/ibl-m0-v1"
```

接受需要第三只不同小鼠独立通过原版所有门与有限前推基线；只合并是否通过的动物计数，不合并成绩作迁移判断。源哈希、分段账本和失败路径写入新增机器证据；拒绝覆写。

## 验收记录

**通过增补工程门。** `4e0ad63ed7` 先封协议；`def32c3e15` 封读数程序。2026-12-08 UTC 的[机器证据](../results/magi_hg/m0_ibl_range_v1_results.json)记载：第一个可负担候选 `CSH_ZAD_019`（Zador lab，`probe00`，`eid=5adab0b7-dfd0-467d-b09d-43cb7ca5d59c`）通过并独立补为第三只。其余三个候选未读取信号。不重算 `ZFM-01936`、`DY_010`，不改写 v1 的原始失败裁决。

### 读取预算

实际从 174,951,360 B 的排序对象读取 **91,647,451 B（87.40 MiB）**，小于原 96 MiB 上限；无整文件下载。20 个 Range GET 均逐段记录区间、ETag、字节数和 SHA-256。总计 32 个 HTTP GET、104,286,088 B（含行为和 QC，不含复用的已校验缓存）。

| 排序字段 | 读取的 row group | 字节 |
|---|---:|---:|
| `times` | 8/8 | 58,265,751 |
| `samples` | 8/8 | 32,322,065 |
| `clusters` | 1/8 | 1,051,556 |
| 文件头、页脚 | — | 8,079 |

前两列全段读取只为保留原版时钟检查；实际分箱使用对应 300 秒的 373,550 个排序事件行（之后按所选单元计数）。其他排序字段未读取。

### 同探针覆盖与前推评分

`Isocortex`／`TH` 发布端合格数为 91／63，AP 代理过门 90／61（无未核验单元），只看拟合段的活动门后为 71／58；最后按原顺序各保留 20。会话第 43–343 秒有 72 个完整试次和可用轮信号。2,048 个 AP 样本最大重算差为 $4.55\times10^{-13}$ 秒；Bpod 配对 672 试次，P95 残差 0.155 毫秒。这是发布对齐产物一致性，不是硬件标定精度。

每步长共用 55 个起点。RMSE 单位为 Hz／单元；对角 AR(1) 没有在 1 秒两区同时胜过拟合均值。本设计不检验模型优势。

| 脑区 | 1 s 均值 | 1 s 持久 | 1 s AR(1) | 5 s 均值 | 5 s 持久 | 5 s AR(1) |
|---|---:|---:|---:|---:|---:|---:|
| `Isocortex` | 1.9857 | 2.3954 | 1.9538 | 1.9926 | 2.7582 | 1.9915 |
| `TH` | 1.9481 | 2.8921 | 1.9890 | 1.9798 | 2.5238 | 1.9798 |

**验证与边界：** 14 项 IBL 专项测试通过；独立重算新增鼠 12 个 RMSE，核对原版源及归档哈希、选鼠、预算和 Range 账本。原版两鼠加增补一鼠只证明入库覆盖可行；不构成按鼠外留结果，不用以选择群体先验。下一步可预锁 M1 的单鼠多区基线；M2 需另锁按鼠外留、校准信息集和样本门槛。Blind-6 未读取、未修改。
