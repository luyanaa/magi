# E6 命令几何复现与变更记录

_只记录父级 GO 后的本地 command-only 计算；不是生物实验复现。_

---

## 实际运行

- 时间：2026-10-30 10:38:19 UTC。
- 本次执行范围：父级 GO 覆盖 frozen-protocol command-only 几何计算；实际输入仅为 protocol command arrays，没有读取或处理 neural Y，也未进行硬件或动物操作。
- 命令完成且无 stdout；唯一新结果是 [`command_geometry_result.json`](command_geometry_result.json)，未覆盖旧文件。

```bash
PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
.venv/bin/python experiments/toyoshima_e6_feasibility/identifiability/command_geometry.py \
  --output experiments/toyoshima_e6_feasibility/identifiability/command_geometry_result.json \
  --go
```

结果状态是 `COMMAND_ONLY_NO_Y`。程序只读冻结 E6 protocol arrays；没有读取 `Y`、图像或采样时钟，没有拟合 β、模拟响应、优化 schedule 或更改数值阈值。session-zero 初始化、连续滤波、解析事件积分及稳定 `v(t)=u(t+60)−u(t)` 路径见冻结 [卡片](PRESCORE_CARD.zh-CN.md) 与 [producer](command_geometry.py)。

## 输入与产物绑定

| 对象 | SHA-256 |
|---|---|
| frozen `protocol.json` | `de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf` |
| frozen `PRESCORE_CARD.zh-CN.md` | `42766486c59746b9344f16c1b9e469edb99620e79604ce22b7b89d192ab008c8` |
| frozen `command_geometry.py` | `c8f2765cba914c04031ad4ff6c50fd73fadb7abc76d517776010b8ba25ad24ea` |
| frozen `result_schema.json` | `a8b39de193599dbc2e016e1ce43756efe5939ae4ac54385beb1bb0dd8219c603` |
| armed `precompute_manifest.json` | `f6de7297e0f31b7d4c4008c248493cdf288272f83f7041d3e05036f41eb9f2d7` |
| canonical five-case schedule payload | `7f673134bcbd4b5bf6baf8dc27037992236d52cdd307e4956c8ee429edb2078d` |
| actual `command_geometry_result.json` | `533210035dd882e5b97ca8d38e8e92341fa14e38bfd439905e138b019710466a` |

结果 JSON provenance 中记录了协议/卡片/producer/schema/precompute/schedule hashes。代理静态字段核对了实际 JSON 的顶层键、恰好 5 个 case 的角色/时窗/数组、5×5/6×6 Gram 形状、PSD/normalized spectral 子对象、3 个 target 的 clock_geometry、4 条 transient 检查与 underflow 列表；未运行 JSON-Schema validator，未作外部人工审批。

## 变更与范围

- frozen protocol/card/producer/schema/precompute 文件保持只读；新增了 command-only producer 结果及本目录独立第二实现结果/receipt，不读取或生成 neural Y。
- `G_R` finite-tail、PSD/Loewner 与 transient 数据见结果 JSON；下溢项保留自然对数界，没有裁剪成精确零。
- 独立解析证明由代理执行，见 [`../independent/PRESCORE_RANK_PROOF_REVIEW.zh-CN.md`](../independent/PRESCORE_RANK_PROOF_REVIEW.zh-CN.md)；以下记录实际第二数值实现运行，不表示外部人工复核。
- 未来 fixed-file 离线重放的 `--go` 是操作者对本次 command-only 计算的本地确认。每次仍须选择新的、不存在的 `--output` 路径；不得覆盖文件、改写 frozen inputs 或放宽阈值。此本地 GO 不表示动物/硬件采集、伦理或发表审批。真实 E6 response-level 分析目前因缺少同 assay 因果 pilot/QC 和实际 command/image timestamps 等真实输入数据而未运行，不是因为要为已授权的离线分析另加外部审批；适用 oversight 是实际采集的独立前置事项。

## 历史 revision 3 尝试（保留失败；当前成功重放见下方 revision 4）

以下命令与结果是 revision 3 的实际历史记录，不是当前重放指令。revision 4 的当前成功命令与回执见下方“Revision 4：精度修复与完整复跑”。

该次命令只在五案例矩阵全部计算后读取 producer JSON；用 shell process substitution 提供预先算好的 hash binding。运行环境固定为 `PYTHONDONTWRITEBYTECODE=1` 和 OMP/OpenBLAS/MKL/VECLIB 线程数均为 1：

```bash
CODE_SHA=$(shasum -a 256 experiments/toyoshima_e6_feasibility/independent/verify_command_moments.py | cut -d ' ' -f 1)
PROOF_SHA=$(shasum -a 256 experiments/toyoshima_e6_feasibility/independent/PRESCORE_RANK_PROOF_REVIEW.zh-CN.md | cut -d ' ' -f 1)
PROTOCOL_SHA=$(shasum -a 256 experiments/toyoshima_state_recency_design/protocol.json | cut -d ' ' -f 1)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python experiments/toyoshima_e6_feasibility/independent/verify_command_moments.py \
  --go \
  --binding <(printf '{"code_sha256":"%s","proof_sha256":"%s","card_sha256":"42766486c59746b9344f16c1b9e469edb99620e79604ce22b7b89d192ab008c8","protocol_sha256":"%s","producer_sha256":"c8f2765cba914c04031ad4ff6c50fd73fadb7abc76d517776010b8ba25ad24ea","schema_sha256":"a8b39de193599dbc2e016e1ce43756efe5939ae4ac54385beb1bb0dd8219c603","precompute_manifest_sha256":"f6de7297e0f31b7d4c4008c248493cdf288272f83f7041d3e05036f41eb9f2d7"}' "$CODE_SHA" "$PROOF_SHA" "$PROTOCOL_SHA") \
  --producer-json experiments/toyoshima_e6_feasibility/identifiability/command_geometry_result.json \
  --output experiments/toyoshima_e6_feasibility/independent/command_geometry_independent_result_revision3.json
```

- 该次 revision 3 binding 记录为 [`../independent/command_geometry_independent_result_revision3.json.binding.json`](../independent/command_geometry_independent_result_revision3.json.binding.json)：checker `ec5c53164592be2cd88a8bb4ac774eef42136388e95b0503e136e88591bc24fc`、符号 proof `52ea9294a415945930be3445d34eaf918a7db72aeedbad955ad03c3b65cdbf0b`、card `42766486c59746b9344f16c1b9e469edb99620e79604ce22b7b89d192ab008c8`、protocol `de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf`、producer `c8f2765cba914c04031ad4ff6c50fd73fadb7abc76d517776010b8ba25ad24ea`、schema `a8b39de193599dbc2e016e1ce43756efe5939ae4ac54385beb1bb0dd8219c603`、precompute manifest `f6de7297e0f31b7d4c4008c248493cdf288272f83f7041d3e05036f41eb9f2d7`、five-case schedule payload `7f673134bcbd4b5bf6baf8dc27037992236d52cdd307e4956c8ee429edb2078d`。
- 该次 revision 3 结果 SHA-256 为 `663e78af9d62164536197981065c403dc7f87d58cd41b99c226d0d5c16374395`；diagnostics/comparison receipt SHA-256 为 `f0d6a7ca55eb6a81588f8cbfadeace98ea5510e63e16bdea682ba7eaf7162538`。CLI 实际退出码 **2**，状态 `NUMERICAL_MISMATCH`；五个 case 的矩阵/谱比较各自均为 `NUMERICAL_AGREEMENT`，1685/1685 数值有限。最大 Frobenius 矩阵差 `3.208633511439223e−12`、最大相对 `G_R` 差 `8.252668718794927e−15`、最大谱绝对差 `1.2356782264077992e−13`。该次整体审计保留两项不通过：target periodic 直接 X phase-fold 相对残差 `1.3932277083776522e−9 > 1e−9`；contract 中 dimensionless `matrix_compare` 的说明文字省略了实际比较代码采用的 relative tolerance。没有放宽任何阈值。

## Revision 4：精度修复与完整复跑

上文 revision 3 mismatch 结果与失败尝试均保留未覆盖。revision 4 第一次调用使用默认 `PRE_SCORE_BINDING.json`，但该文件不存在；实际在数值计算前以 `FileNotFoundError` 停止，未写结果。随后创建新的显式预分数输入绑定 [`../independent/command_geometry_independent_result_revision4.pre_score_binding.json`](../independent/command_geometry_independent_result_revision4.pre_score_binding.json)，SHA-256 `d4ef6380b4774dea37c31df8a1062eb793e388b94362851b20dfe36b64b2fddc`，将 checker SHA `d63a30bfede23b37fe4b673fa41349be9a910c254e85b6c1fe0d606222a5d458` 与相同的冻结 proof/card/protocol/producer/schema/precompute hashes 绑定。成功运行前与运行后的 checker SHA 相同（`d63a30...`）。

唯一数值算法修改是对三个 target 一致使用 Decimal 提高 direct-X phase-fold 精度：`decimal.localcontext` 精度 80，直接对事件分段卷积；每个积分节点取 `T=Decimal.from_float(node_t)`，右半点精确设为 `T + Decimal(60)`，命令边界/水平/τ均按整数计算；Decimal 中算均值与残差，再转 Float64 做外积。稳定差分路径、moments、积分、数值阈值、schedule 和冻结 source files 均未改变。删除了 contract 的 `matrix_compare` 说明字符串精确相等判据；数值 arrays/spectra/rank/PSD/provenance checks 保留，任何描述性文字都不再作为 pass/fail。

实际成功命令：

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python experiments/toyoshima_e6_feasibility/independent/verify_command_moments.py \
  --go \
  --binding experiments/toyoshima_e6_feasibility/independent/command_geometry_independent_result_revision4.pre_score_binding.json \
  --output experiments/toyoshima_e6_feasibility/independent/command_geometry_independent_result_revision4.json \
  --producer-json experiments/toyoshima_e6_feasibility/identifiability/command_geometry_result.json
```

revision 4 结果 SHA-256 `22f98fc9b8a97d9f8cac5695ae476665f69a5a859fdd1cebf3615694200227f3`；输出 binding SHA-256 `7ec9ca985baf1233245313d2c31ab240f49cc399c770a65612ddb922f8c43d72`；diagnostics/comparison receipt SHA-256 `d208a1056f7f4d1fa489641bcd4bf8b9545b854328724ff3e1f873bf3a0883a3`。CLI exit code 0，`NUMERICAL_AGREEMENT`；五 case 对比通过，self-audit 43 passed / 0 mismatch / 0 unresolved，combined audit 2 passed / 0 mismatch / 0 unresolved，双方各 1685/1685 numeric entries 有限。最大 Frobenius difference `3.208633511439223e-12`，最大相对 `G_R` difference `8.252668718794927e-15`，最大谱绝对误差 `1.2356782264077992e-13`。三 target phase-fold 相对残差：periodic `1.8339263819544281e-16`，A `3.7910141895469204e-17`，B `1.1331100862175846e-16`；均通过未改变的 `1e-9` 标准。

Decimal 精度升级不意味着 τ=1 极小平方瞬态尾在转为 Float64 外积后仍可表示；该尾仍以既有 analytic log bound 为证据。没有使用 Y、images、response model、sampling clock 或真实 acquisition。revision 3 输出/失败均保留；命令几何数值一致不解除真实 biological E6 执行阻塞。

### 更早失败尝试（revision 1/2，保留）

为保留失败轨迹，初次尝试的 binding [`../independent/command_geometry_independent_result.json.binding.json`](../independent/command_geometry_independent_result.json.binding.json)（SHA-256 `cf9028636571bc1c5993fe4ca8cf6e84181b50cafdd829d9580cc0a3e0e034ca`，checker SHA `dc464b47ee2217492e1ebb5e25610ec695c8901270b343b983ade883341347f6`）在完成数值计算后遭遇 `KeyError: 'passed'`，没有结果 JSON。revision 2 checker SHA 为 `5959e86c9a785154bbec5a99ee346aa47e35d4a3cf22367adb582df84df96a7e`；其结果 JSON 与 revision 3 字节相同，但 diagnostics 序列化时抛出 `TypeError: Object of type bool is not JSON serializable`。保留的 revision 2 partial diagnostics SHA-256 为 `436a703be3ad4e7070bc2d26a9814715e7da0d34e472b036e77870b47fbbc059`，截断于 `roundoff_bound_passed` 字段；按实际 traceback 将该 roundoff/symmetry 条件转为原生 `bool` 后用全新 revision 3 路径重跑。无错误输出被覆盖或删除。

这里的 schema 工作只是**代理静态字段核对**；未运行 jsonschema/check-jsonschema/ajv，也没有外部人工 schema 复核或自动 validator `PASS`。