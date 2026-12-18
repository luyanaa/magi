# MAGI-HG P0 M0-IBL｜入库与验收

_只读公开数据试跑。先锁协议；不读取 Blind-6、`salt`、`taxis` 或斑马鱼输入。_

## 锁定对象

[机读协议](../results/magi_hg/m0_ibl_v1_protocol.json)固定了 IBL 发表队列的探针名册、2026 Q2 官方簇元数据、Allen CCF 祖先表、排序和试次文件修订，以及会话选择、下载预算和验收判据。来源为 [Brain-Wide Map 论文](https://doi.org/10.1038/s41586-025-09235-0)、[官方加载程序](https://github.com/int-brain-lab/paper-brain-wide-map/tree/118fc36cb3602934466ad2c6087c2b3b441f9f1f)和 [AWS 公共存档](https://registry.opendata.aws/ibl-brain-wide-map/)（CC-BY 4.0）。跑前只读取官方说明、清单和文件 schema；未据预测表现选鼠。

## 采样与时钟门

- 用 Allen CCF 父级 `Isocortex` 与 `TH`。只接受同一已解析探针上的共录，不跨探针或跨会话拼接，不把两个粗区域当全脑覆盖。按两区较少的 release-QC 合格单元数预排，最多 12 只鼠查 AP 质量；最多 3 鼠取时间流。
- `label≥1` 是发布端的单元筛查；另外要求 $q_{AP}=A_{\rm median}/\mathrm{RMS}_{\rm AP,destriped}\ge3$。分母用同一原始通道的已发布去条纹 AP RMS。它是预定义工程代理，而不是 SpikeInterface SNR、`noise_cutoff` 或任务响应。缺数据标为未核验。计数门按每区 20／10／5 同时可支持三只不同动物的最高档；支持不足只准做预设 smoke，不算同脑区队列可迁移。
- 对齐须核对簇 UUID、原始通道与文件内 CCF，拿 AP `samples / fs` 及已发布同步映射重算 `times`，限定在锚点内。再查成对 Bpod／会话试次时钟、事件顺序、轮状态和共录时间重叠。它不是重新提取原始 TTL，也不是实时数据可用性证明。

## 执行与验收

通过前序门后，取共录的首个完整 300 s 区间，按 1 s 分箱。前 180 箱拟合，60 箱隔离，末 60 箱只作严格前推评分；同一组起点评价固定均值、持久预测和对角 AR(1) 的 1 s、5 s 步长。轮和试次事件单列归档，不输入预测器。单元活动门与 AR(1) 拟合只用拟合段；发布端单元筛选、AP RMS 和时钟对齐仍是整段离线制品，本试跑不声称前瞻可部署。

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
uv run --offline --no-project --python 3.12.16 --with numpy==2.4.6 --with pyarrow==26.0.1 --with pytest==9.1.1 \
  python - <<'PY'
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import pytest

with TemporaryDirectory() as root:
    test = Path(root) / "test_magi_hg_m0_ibl.py"
    copyfile(Path("tests") / test.name, test)
    status = pytest.main(["-q", "--noconftest", "-c", "/dev/null", "--rootdir", root, str(test)])
raise SystemExit(status)
PY

uv run --offline --no-project --python 3.12.16 --with numpy==2.4.6 --with pyarrow==26.0.1 \
  python -m experiments.magi_hg_round.m0_ibl --cache "$HOME/Library/Caches/magi-hg/ibl-m0-v1"
```

只在指定缓存写有界的公开源文件；版本化结果保存检索参数、哈希、排除原因和聚合时间序列，不写原始 AP、LFP 或视频。拒绝覆盖结果文件。未通过的会话不替换，不据失败升降主档。

## 验收记录

**裁决：两鼠接口与前推基线完成；三鼠覆盖门未通过。** 协议先封于 `6eec332188`（SHA-256 `afbe22e4e8534c23ec0eac3f863922a53a55eaeff02d4bc48ea843658a685a82`）。首趟读取真实试次遇到 Parquet 空事件字段，未生成评分制品；`a3b37ac844` 仅修复解码，使缺事件继续按原有效性门排除。未改协议、采样档位、候选顺序或模型。最终[机读结果](../results/magi_hg/m0_ibl_v1_results.json)含源文件标识与哈希、覆盖、排除原因、对齐、分箱和评分。

### 脑区覆盖与入库失败原因

官方冻结名册含 139 鼠、459 会话和 699 探针插入；匹配的官方簇表有 621,733 条记录，其中 75,708 条 `label≥1`。下表的发布端覆盖要求同一插入同时满足两区计数，尚不含 AP 或时钟门。

| 每区最低单元数 | 发布端覆盖：插入 / 不重复鼠 | 预排 12 鼠内，文件预算及 AP 代理均过门的鼠 |
|---:|---:|---:|
| 20 | 41 / 36 | 2 |
| 10 | 67 / 53 | 2 |
| 5 | 86 / 62 | 2 |

10/12 的已发布 `passingSpikes.table` 超过预锁单文件 96 MiB，未取该表，也未核验这些鼠的 AP 代理；不记作低 SNR 或采样不足。余下两鼠按规则取最高可试跑档，每区 20 单元；最终无换鼠、无降档。已核验制品合计 289,196,366 B（含复用缓存），最终运行新取 11,140,720 B。没有下载原始 AP。

### 两鼠会话证据

| 鼠 / 实验室 | 同探针窗（会话秒） | 完整试次 | AP 发布时钟映射最大重算差（秒） | Bpod→会话试次 P95 残差（毫秒） |
|---|---:|---:|---:|---:|
| `ZFM-01936` / Mainen | 40–340 | 66 | $4.55\times10^{-13}$ | 0.110 |
| `DY_010` / Dan | 10–310 | 79 | $2.27\times10^{-13}$ | 0.0595 |

两鼠各核对 2,048 条锚点内 AP 样本，簇 UUID、通道和 CCF 一致；轮和任务事件覆盖同一评分窗口。AP 数值残差接近机器精度，只说明排序产物与已发布映射一致，不是硬件同步精度。

各鼠两个步长共用 55 个评分起点。下表为 **Hz/单元 RMSE**（四个鼠×区域单元格只作描述，不是四只鼠）。对角 AR(1) 在 1 s 均不劣于拟合均值，但 5 s 并无一致优势，且 `DY_010` 皮层 5 s 的持久预测优于两者。

| 鼠 / 区 | 1 s 均值 | 1 s 持久 | 1 s AR(1) | 5 s 均值 | 5 s 持久 | 5 s AR(1) |
|---|---:|---:|---:|---:|---:|---:|
| `ZFM-01936` / `Isocortex` | 1.0771 | 1.3589 | 1.0512 | 1.0597 | 1.6171 | 1.0598 |
| `ZFM-01936` / `TH` | 0.6958 | 0.7997 | 0.6581 | 0.7475 | 0.8766 | 0.7444 |
| `DY_010` / `Isocortex` | 1.2278 | 1.1166 | 0.9971 | 1.2462 | 1.1182 | 1.2121 |
| `DY_010` / `TH` | 5.4078 | 7.0253 | 5.4078 | 5.7271 | 7.2278 | 5.7271 |

**验收验证：** 专项测试 8 项通过（包括 Parquet 缺事件、CCF／通道一致性、轮事件边界和拟合段单元选择）；独立重算两鼠各脑区、各步长和各模型的 RMSE，核对了源哈希、选择档位及预算。`coverage_verified=false`；不据两鼠结果开展跨鼠迁移裁决。

**下一道门：** 另锁 M0-IBL 增补协议，从公开排序产物限量读取锁定窗口及必要列（先核验 Range／row-group 可用性），不靠放宽 AP 或时间门补齐第三鼠；成功后再锁 M1/M2 的按鼠外留。Blind-6 及其输入未接入、未修改。
