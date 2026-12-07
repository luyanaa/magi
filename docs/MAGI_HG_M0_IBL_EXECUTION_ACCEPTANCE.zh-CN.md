# MAGI-HG P0 M0-IBL｜入库与验收

_只读公开数据试跑。先锁协议；不读取 Blind-6、`salt`、`taxis` 或斑马鱼输入。_

## 锁定对象

[机读协议](../results/magi_hg/m0_ibl_v1_protocol.json)固定了 IBL 发表队列的探针名册、2026 Q2 官方簇元数据、Allen CCF 祖先表、排序和试次文件修订，以及会话选择、下载预算和验收判据。来源为 [Brain-Wide Map 论文](https://doi.org/10.1038/s41586-025-09235-0)、[官方加载程序](https://github.com/int-brain-lab/paper-brain-wide-map/tree/118fc36cb3602934466ad2c6087c2b3b441f9f1f)和 [AWS 公共存档](https://registry.opendata.aws/ibl-brain-wide-map/)（CC-BY 4.0）。跑前只读取官方说明、清单和文件 schema；未据预测表现选鼠。

## 采样与时钟门

- 用 Allen CCF 父级 `Isocortex` 与 `TH`。只接受同一已解析探针上的共录，不跨探针或跨会话拼接，不把两个粗区域当全脑覆盖。按两区较少的 release-QC 合格单元数预排，最多 12 只鼠查 AP 质量；最多 3 鼠取时间流。
- `label≥1` 是发布端的单元筛查；另外要求 $q_{AP}=A_{\rm median}/\mathrm{RMS}_{\rm AP,destriped}\ge3$。分母用同一原始通道的已发布去条纹 AP RMS。它是预定义工程代理，而不是 SpikeInterface SNR、`noise_cutoff` 或任务响应。缺数据标为未核验。计数门按每区 20／10／5 同时可支持三只不同动物的最高档；支持不足只准做预设 smoke，不算同脑区队列可迁移。
- 对齐须核对簇 UUID、原始通道与文件内 CCF，拿 AP `samples / fs` 及已发布同步映射重算 `times`，限定在锚点内。再查成对 Bpod／会话试次时钟、事件顺序、轮状态和共录时间重叠。它不是重新提取原始 TTL，也不是实时数据可用性证明。

## 执行与验收

通过前序门后，取共录的首个完整 300 s 区间，按 1 s 分箱。前 180 箱拟合，60 箱隔离，末 60 箱只作严格前推评分；同一组起点评价固定均值、持久预测和对角 AR(1) 的 1 s、5 s 步长。轮和已发生试次事件单列供复用，不输入预测器。每区只读固定数量单元，不以未来放电或预测结果选单元、脑区、窗口或超参。生理推断仍不可从这份试跑推出。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q --import-mode=importlib tests/test_magi_hg_m0_ibl.py
uv run --offline --no-project --python 3.12.16 --with numpy==2.4.6 --with pyarrow==26.0.1 \
  python -m experiments.magi_hg_round.m0_ibl --cache "$HOME/Library/Caches/magi-hg/ibl-m0-v1"
```

只在指定缓存写有界的公开源文件；版本化结果保存检索参数、哈希、排除原因和聚合时间序列，不写原始 AP、LFP 或视频。拒绝覆盖结果文件。未通过的会话不替换，不据失败升降主档。

## 验收记录

未执行；完成后填入覆盖、对齐、基线和剩余阻塞的证据。
