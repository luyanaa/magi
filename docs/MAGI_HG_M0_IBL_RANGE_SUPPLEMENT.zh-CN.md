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

待按预锁协议执行。
