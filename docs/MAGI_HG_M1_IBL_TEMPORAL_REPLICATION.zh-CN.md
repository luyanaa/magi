# MAGI-HG M1｜同会话长窗复核

[预锁协议](../results/magi_hg/m1_ibl_temporal_v1_protocol.json)只复核 `CSH_ZAD_019`。从同一探针、`Isocortex` 与 `TH` 各 20 个原单元取会话秒 `[403,583)`、`[643,823)`、`[883,1063)`；旧窗 `[43,343)` 与各窗间隔均不参与这次评分。复用 [M1 v1](MAGI_HG_M1_IBL_EXECUTION_ACCEPTANCE.zh-CN.md)的已拟合参数，不再拟合、校准或更换窗。原 M0、M1 v1 和 Blind-6 不动。

## 限量入库

预锁前只看同一 [IBL 公共发布对象](https://registry.opendata.aws/ibl-brain-wide-map/)的 Parquet 页脚：三窗分别碰到 row group 0、0–1、1；必要列投影预计 28,307,404 B。只用 [S3 Range](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html) 读并集及其 `times/samples/clusters` 三列，继承旧 ETag、页脚哈希和已知字节段哈希。分箱前裁掉窗外行。AP 延用原发布映射与阈值，每窗核对 2,048 个样本；Bpod、轮和完整试次只核验同步覆盖，不进模型。

## 裁决与验收

冻结的五个概率臂与持久预测做同窗前推；相关 $Q$／对角 $Q$ 必须同转移对比。自由生成每臂 512 条 180 秒路径，起始与演化均无观测，三窗共享同一模拟样本。对照为全 $Q$ 的对角 AR。逐窗记录方向和尾部：皮层均值同时高于拟合值及模拟 P95，或丘脑一阶 ACF 为负且低于模拟 P05，或丘脑低频占比低于模拟 P05。每项至少 2/3 窗越界才记为同会话复现。均值偏差加至少一项丘脑时序偏差复现，才建议在另锁新窗比较联合慢快模型。模拟包络不是观测置信区间，三个窗也不是三只独立鼠。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
uv run --offline --no-project --python 3.12.16 --with numpy==2.4.6 --with pyarrow==26.0.1 \
  python -m experiments.magi_hg_round.m1_ibl_temporal --cache "$HOME/Library/Caches/magi-hg/ibl-m0-v1"
```

## 验收记录

待按预锁协议执行。
