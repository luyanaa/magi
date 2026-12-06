# E5 独立方法审查与数值审计

## 阶段一：开分前审查（已完成）

阶段一是开分前的契约与方法审查：pre-GO 时没有计算或读取新 E5 窗口拟合、预测或分数；但 cohort 与 legacy Y 已经暴露，故不称为盲法。本目录没有改动生产代码、冻结设计、原始数据或主报告。父工作流 GO 后，才读取本次实际产物并完成阶段二数值审计。协议 SHA-256 为 `de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf`；阶段一结论与输入绑定见 `preflight_review.json`，开分前冻结的案例和容差见 `audit_plan.json`。

**方法判断**：当前 E5 合同适合作为同目标、同 Y/时间/支持上的探索性预测效用诊断，但不提供因果、机制、神经动力学、独立复现或全局科学接受结论。主组仍为 ASEL、ASER、BAGL、BAGR；offset 模型包含固定输入分量 K；R/U/P/D 分别使用合同规定的联合掩码；年龄曲线只允许在共同三年龄支持上报告。先在记录内平均通道损失，再在动物内平均重复记录损失，然后计算比值并报告固定分母、defined n、覆盖及 undefined 原因；不得将帧、通道、窗口、cell 或记录当成独立动物，也不做 p 值、生物学置信区间或全局 pass。

**旧桥接边界**：新 late onset bridge `[0,2)→[N−2,N)` 与旧 early→far 同几何；新 late `ell=1` `[N−5,N−3)→[N−2,N)` 与旧 recent→far 同几何。若核对旧结果，必须使用旧 G2 配对掩码和确实存在的逐案例工件；新 joint-mask 覆盖不同，不能要求旧汇总值相等。旧结构盘点只检视了 `sample_1` 的 source-fit 字段，不能推断另外 19 个案例的可用性。

开分前 primary20 全 20 条记录的 source/normalization/metadata/status 预检已通过，见 `experiments/toyoshima_e5_execution/preflight_04.json`（SHA-256 `8c4fa90968b9918b606b11065ab135d196a7ab5d3672ddf89552de1fff11239e`）。原始 science freeze `5abbec5ea7847b7f17e215bdef122d631a5c13872a2b40674735963637b2c41c` 早于首次新 E5 计算；其后 v1 alias smoke 在报错前已于内存计算 sample 9 的新拟合/预测。revision_2 alias 修正 freeze `87549f38089e153ff0b0e4671ec90e8ac0d1418052505f545abaa12690302972` 记录父级 GO 早于该 freeze；revision_2 全量 run 才是在该 freeze 之后执行。此为机器方法门槛，不是科学接受。

`DESIGN.zh-CN.md` 第 34 行仍写“最终重绑待完成”，但 §7 和机器回执均确认最终协议绑定；按要求不改冻结文件，只记录为过时说明文字，不视为合同变化。


## 老实验真实校准数值 smoke（PRE-GO；已完成）

在已暴露的旧归档 `sample_9 / ASER / early C0` 上，以 495 条真实非零均值校准行为 `input_gain_primary`、`phase_template_control` 和 `five_coefficient_flexibility_reference` 独立重拟合；使用独立 augmented weighted `lstsq`、校准行中心化、ddof=0 SD、未惩罚截距及 `alpha=0.001` 惩罚伪行。独立参数与旧缓存参数、独立重建 near 预测与归档 `pred_early_near` 均在冻结容差内；逐臂绝对/缩放最大差和非零均值证据见 `old_calibration_smoke.json`。这只是旧已暴露数据的数值 primitive 检查，不是新 E5 拟合、评分或生物证据。该烟雾测试进程设置 `PYTHONDONTWRITEBYTECODE=1` 与 OpenBLAS/OMP/MKL/VECLIB 单线程，且没有导入旧或生产模型 helper。

## 阶段二：已冻结计划的全量数值审计（已完成；不作科学接受）

### 固定选择、独立重拟合与复算范围

严格按开分前冻结的 10 个字面记录—神经元案例审计：样本 9（N=13，ASEL/ASER）、样本 1（N=23，ASEL/ASER）、样本 23 和 24（同一动物 23，BAGL）、样本 15 和 18（跨 AN 的同一动物 15，BAGL）。10 项中 7 个字面标签存在，3 项确实为 ABSENT（样本 1 ASEL、样本 24 ASEL/ASER）；未替换或按结果挑选案例。对可用实际校准行共尝试 225 次独立 refit，225 次成功、0 个 unsupported 拟合状态。独立拟合使用 augmented weighted `lstsq`、未惩罚截距、只在 CAL 行中心化与 `ddof=0` population SD，并以 `sqrt(alpha)` 伪行惩罚标准化零先验修正（`alpha=0.001`）；未调用生产或旧拟合/预测/汇总 helper，也未生成模拟神经 Y。

全量审计以 portable archive 为实际字节来源，独立重建 20 条真实记录的 prefix normalization、native features、truth、frame/window/support/masks、全部 220 个唯一 cell 的直接预测与 MSE/MAE、状态、缓存/别名/旧桥接；另从真实 CAL 行独立 refit 固定的选定案例。独立地按记录/通道损失 → 动物重复记录损失均值 → 比值/对比的顺序重算 R/U/P/D、AN 组覆盖与三年龄曲线，并与 archive 内 rollup 比较。未使用 producer 的 replay 结果充当独立证据。

实际运行绑定：`revision_2/runs/full_20261030T055838Z/run_manifest.json` SHA-256 `1684538834858da65dd909edc7678de79f5533dd4890274ead8af5f81df895b5`；portable `portable_full_evidence.tar.gz` SHA-256 `a583238a43a696bbe22e10da0d8aaf4eb8deab6cf97ff4117d59d5ecfb29455f`（756397232 bytes，43 members）；其 index/receipt `portable_evidence_receipt.json` SHA-256 `9d247141f97d69ec0d302e1e67ea42005cb1d1af484d23f9cbfc2ab39c460880`。审计还绑定 freeze `87549f38089e153ff0b0e4671ec90e8ac0d1418052505f545abaa12690302972`、protocol `de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf`、audit plan `8fc703c0e96b71abbd9482aea1db02419b8d14311efbdd61814bb389c17cf3a7`、source plan `dfeb0038e92342247a53d54f867382ec046e195a7246ebf7abb089502133d1e3`、contract `248ee6db087d533f747eeaac4800061346c878c0cbd944b1facbd0213c2ecd04`、driver `416e77cf1d03523d0f26254e7ead002abff3ae46af85a942842c375d7fa7da18`、pure core `545efd88c30db27d0b35112b6d1011292c33dcdc437b4d271e358e8a1278cef3`、inputs archive `3fe4cfa598ce4131b2a2b31d19a21b571bd5628c068812444b66dd07209c56d0` 和 evidence archive `9b77fbc23e6a22290a3d0981ac52f09d96ba68ec4f0d265b77482e38cef7a031`；run 与 freeze/source bindings 全部逐项核对。

### 数值结果与支持覆盖

独立审计结果为 `PASS_NUMERICAL_AUDIT`：6,286,748 项检查，0 失败；NaN 拓扑完全匹配，没有把全 NaN 数组算成通过（`unsupported_all_nan_arrays=0`）。

| 类别 | 有限比较对 | 匹配 NaN 对 | 最大绝对差 | 最大缩放差 | 冻结容差（abs + rel） |
|---|---:|---:|---:|---:|---|
| known features / truth | 22,510,487 | 0 | `4.440892098500626e-16` | `0.0004440892098500626` | `1e-12 + 0` |
| parameters / predictions | 89,691,711 | 1,368,840 | `2.162714451969805e-12` | `0.00021111522927194317` | `1e-8 + 1e-10` |
| losses / rollups | 1,095,448 | 0 | `0.0` | `0.0` | `1e-9 + 1e-12` |

最大缩放差按冻结公式 `abs(a-b)/(abs_tol + rel_tol*max(abs(a),abs(b)))` 计算；每类均报告最大绝对差与最大缩放差，未在看到结果后放宽容差。

预测状态在每个 arm（offset、input gain、drift、phase、full5）均为 fitted 26,752、unsupported_source 440；未以 zero-fill 或 fallback 掩盖 unsupported。固定 selected cases 的 225 次独立 refit 全部成功。动物分母固定为 AN0=11、AN1=8。R/U/P/D 对比中，AN0 的 ASEL-only 为 7/11、ASER-only 为 8/11（undefined 均显式记录为 `missing_record_support`），all_named 与 prespecified_sensory 均 11/11；AN1 四组均 8/8。三个锚点的五臂年龄曲线同样为：AN0 ASEL-only 7/11、ASER-only 8/11（`no_group_channel_present`），all_named/prespecified_sensory 11/11；AN1 各组 8/8。没有把帧、通道、cell 或窗口伪装成动物分母；缺失标签与 support undefined 均保留。

### 可复现命令与解释边界

复跑独立数值审计（Mac BLAS/线程单线程、禁止 pycache）：

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python experiments/toyoshima_e5_execution/independent/e5_artifact_audit.py --run-root experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z --freeze experiments/toyoshima_e5_execution/revision_2/freeze_manifest.json --record-archive experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_full_evidence.tar.gz --record-index experiments/toyoshima_e5_execution/revision_2/runs/full_20261030T055838Z/portable_evidence_receipt.json --output experiments/toyoshima_e5_execution/independent/audit_receipt.json --go
```

独立 checker SHA-256：`9a6073bd980c5526d47c5b510a40bfd5e0b4703e8a821f7dfdbdd798ba352c8a`；机器回执 `audit_receipt.json` SHA-256：`209fa95ebc03d8f1e724bd92d04306943b525b7d11889c91df9471d951a2c13d`。此审计是数值/工件/支持一致性证据，不是神经生物学独立复现或统一科学接受：队列此前已探索暴露，v1 alias smoke 在失败前已对 sample 9 计算新拟合/预测（未持久化），revision_2 的全量运行发生于其自身 freeze 与 GO 之后；portable 核验重复计算不是生物学重复或盲法。无因果/机制/物理增益结论、p 值、生物学置信区间或 global pass。
