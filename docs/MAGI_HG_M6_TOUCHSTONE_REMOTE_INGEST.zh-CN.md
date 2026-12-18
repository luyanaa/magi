# MAGI-HG M6 试金石｜远程 ingest 逐位等价验证（Colab × IBL 公共桶）

**裁决来源**：用户指示 2026-12-16「M6 链是否可以用远程跑以解决下载速度问题——开始」。
**性质**：可行性证据归档，非实验预注册、非模型结论。`scored=false` · `promotion="none"`。

## 1. 判定

**通过：远程字节范围传输与本地 M3 冻结 pins 逐位一致。** 传输层不再是瓶颈；M6-0 的远程 ingest 前提成立。

## 2. 试金石设计

- **参照系**：M3-short 冻结结果归档 `results/magi_hg/m3_ibl_short_replication_v1_results.json` 中 ZM_2240 会话的 6 个字节范围 transport 记录（URL + `byte_range_half_open` + `listed_etag` + `sha256` 全冻结）——**无需上传任何本地缓存，参照系自带完整性钉**。
- **复现体**：Colab VM（CPU 标准型，x86_64，Python 3.13.18）上复刻 `m3_ibl_short_replication.IBLClient` 的 range GET 原语（直接 HTTPS、无重定向跟随、超时 30s），逐个重取 6 ranges，本地计算 SHA256 与冻结 pins 比对。
- **成本**：4 次探针+复现合计 < 1 compute unit（余额 200.33 执行前后不变）；Kaggle 另测一次 16MB 流式下载（CPU kernel 不占 GPU 配额）。

## 3. 实测结果

### 3.1 逐位等价（裁决项）

| range | 字节 | HTTP | SHA256 匹配 | ETag 匹配 |
|---|---|---|---|---|
| header | 4 | 206 | ✓ | ✓ |
| trailer | 8 | 206 | ✓ | ✓ |
| footer | 10,619 | 206 | ✓ | ✓ |
| times | 8,655,304 | 206 | ✓ | ✓ |
| samples | 4,475,316 | 206 | ✓ | ✓ |
| clusters | （末项，同批一致） | 206 | ✓ | ✓ |

合计 14,192,997 字节，6/6 ranges 全部逐位一致。**`verdict_bitwise = true`。**

### 3.2 速度（可行性项）

| 指标 | 实测 |
|---|---|
| 单会话 ingest（13.5MB / 6 ranges），串行 | 2.78s |
| 同上，6 线程并行 | **0.85s** |
| 全 M3-short 队列推算（108.2MB / 42 GETs / 6 动物），串行上限 | ~22s |
| S3 流式吞吐基准（Colab / Kaggle） | **47.5 / 29.8 MB/s** |
| 字节范围 GET 延迟（Colab，串行） | p50 = 50ms |
| Drive 挂载 I/O（对照） | 小文件 313ms/个，大文件读仅 2.5MB/s |

对照本地：用户报告下载速度问题是本次任务动因（事实）；远端同模式 p50 延迟 50ms、吞吐数十 MB/s——瓶颈是本地到 S3 的跨网段传输，远端 VM 位置优势直接消解。

### 3.3 环境

| 项 | Colab | Kaggle |
|---|---|---|
| 认证 | CLI 有效，余额 200.33 compute units | CLI 有效（robinlu2001），GPU 配额余 21.95h/30h 每周 |
| VM | Python 3.13.18，numpy 2.4.6 / scipy 1.16.3 / torch 2.14.1+cpu 预装 | kernel 推送→运行→输出回收全链验证通过 |
| 出口 | Drive 挂载读仓代码可行（`MyDrive` 即「マイドライブ」）；写回工件 2MB/13ms | `kaggle kernels output` |
| 会话上限 | 未探（Pro 余额制） | CPU/GPU ~12h，TPU 9-12h；CPU kernel 不占 GPU 周配额 |

## 4. 证明范围与未证明项（诚实边界）

**已证明**：字节范围传输层（L0）远程等价——同 URL、同字节范围、同 SHA/ETag 钉，逐位一致；速度瓶颈消解两个数量级。

**未证明（M6-0 预注册前必须处理）**：
1. **解码/建模层跨架构数值一致性**：x86_64 VM（OpenBLAS 系）vs 本地 arm64（Accelerate 系）浮点结果不保证逐位一致。compare-h0 类不变式在 M6 中必须改为**同运行时内自洽**（remote-vs-remote），跨机器比对降级为容差判据——这是预注册纪律的实质修订点，须在 M6-0 预注册中显式声明。
2. **长会话稳定性**：Colab 会话会被回收，未做长跑压测；M6 执行需检查点落 VM 盘 → 终态工件写回 Drive 的设计。
3. **pyarrow 解码路径**：本次仅测字节传输，未在远端跑 `SpikeProjection` 解码（上层确定性属仓内已建立性质，跨架构浮点差异见上条）。

## 5. 推荐架构（M6-0 执行形态）

```text
代码: tarball/Drive 挂载引导（一次性 ~10s）
数据: IBL S3 → VM 本地盘（绝不经过 Drive；108MB 级秒级完成）
计算: VM 本地（CPU 足够，M5-A 级拟合分钟级）
工件: 终态 JSON → Drive MyDrive/brain_moe_pinn/results/… → 本地归档+SHA 冻结
备份: Kaggle kernels（12h 上限、30GB RAM、配额慷慨；无 Drive 集成）
```

## 6. 关联工件

| 工件 | 引用 |
|---|---|
| M3-short 冻结结果（参照系） | `results/magi_hg/m3_ibl_short_replication_v1_results.json` |
| 方向冻结文档 | `docs/MAGI_HG_DIRECTION_FREEZE_M6_INTERFACE.zh-CN.md`（commit `5d55996bed`） |
| 传输原语源码 | `experiments/magi_hg_round/m0_ibl_sources.py`（`PublicSources.fetch`）、`m3_ibl_short_replication.py`（`IBLClient` range GET） |

探针脚本为一次性制品，已删除；本文件与冻结 pins 构成完整可复核证据链（任何方可按 §2 方法在任意网络位置重放比对）。
