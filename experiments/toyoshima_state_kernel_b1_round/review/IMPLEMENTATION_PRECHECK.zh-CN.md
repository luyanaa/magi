# B1 实现前置核验

_仅核对执行环境、既有数据元数据与后续独立数值证据路径；不构成实现审查、执行发布或训练批准。_

---

## 📋 执行环境与资源策略

- Python / NumPy / SciPy：3.11.17 / 2.4.6 / 1.17.1；现有 `.venv` 均可导入
- 资源快照仅输出到 stdout，未保存快照文件或硬件 fingerprint
- 采用单进程、BLAS/OpenMP 每进程 1 线程；GPU 不参与
- 未知资源约束按未知处理，不视为无限；不据此估算运行时长

## 🔍 既有数据与规格身份

- 规范协议 `model_protocol.json` 的 SHA-256 为 `dd89fc64329641f9b999d8694dc2d5d1c57db5ec49c5fc938bde159e57847620`，与指定冻结值一致；协议仍记录 `execution_release=false`、`training_status=HOLD`、`implementation_status=NOT_IMPLEMENTED`、`implementation_verification_status=NOT_RUN`。
- 既有 sample6/sample4 preflight 记录状态为 `metadata_header_labels_and_raw_hashes_verified_no_neural_numeric_decode`，并声明未解码 neural 数值、未计算 PCA/目标。记录分别为 83/58 通道 × 6000 帧、`float32`；存储输入 header 为 `(1, 6000)`、`float32`。既有 manifest hash/大小为同一份已记录身份。
- 本次仅对既有数据路径做 `stat` 可用性/字节数核对：两条记录的 signal、labels、stimulus、trials 与 manifest 共 10 个条目均存在，大小均符合旧 preflight 记录；未重算哈希、读取 NPY header 或任何 payload。该结果不是新的 real preflight，也不证明自旧 preflight 后内容未变。
- 旧规格审查保留历史 `63 PASS / 1 FAIL`（无效 wording matcher）；不重跑旧 checker，也不将其表述为 64/64 通过。历史审查明确新 K1/K2 synthetic 数值验证仍未运行。

## 🧪 独立数值核验路径

实现完成后、任何真实数值 decode 或训练之前，第一道审查应独立完成固定 K1 VAR(2) fixture：以独立的 6D full-joint Cholesky Gaussian log density 对照 native 两步条件链密度，而非同一公式自比；按冻结种子、131072 draws 与数值容差核对两种 sampler 的均值/协方差。并在同一阶段通过实现的实际 synthetic data→forecast adapter 核验未来信息不泄漏：固定 chart/PCA、拟合参数、nominal drive、origin、seed 及所有合法过去输入，只改 origin 之后且作为未来真值的 synthetic neural 数值，生成的自由 forecast 必须完全不变；truth 必须反映改值，NLL 可随之变化。测试须能触达实际未来窗口/state/PCA 接线，不能只改一个未传入 generator 的孤立字段或使用 mock/echo。另核对 K2 输入依赖多峰条件律，以及 target `(x2,x1)`、Dirac lag、路径/周期权重、tie-break、温度边界、失败状态和合成端到端路径；不新增科学 gate。
fixture oracle 独立构造 `m1=A x0+B xminus+c1`、`m2=A m1+B x0+c2`，目标均值为 `(m2,m1)`，目标协方差为 `[[Q+AQAᵀ,AQ],[QAᵀ,Q]]`。用此 6D 协方差的独立 Cholesky 计算 log density，并对照 `log N(x1;m1,Q)+log N(x2;A x1+B x0+c2,Q)`；最大绝对差容差 `1e−10`。按 fixture 固定种子分别生成 131072 个 chain/full-joint draws，样本均值与 `ddof=0` 协方差元素最大误差各不超过 `0.02`。实际 adapter mutation 固定同一 chart、参数、驱动、origin 与 seed，只变更 future truth 值；预测数组应逐元素相同，truth 应反映改值，NLL 可变。实际调用只按完成代码的声明签名适配，不从 API 摘要推定参数。

第二道审查只在第一道通过且获准后进行：核对 metadata-only real CLI preflight、源身份及真实准备状态，并确认训练入口需要单独、显式的未来授权。此记录没有运行训练、拟合、真实预检或信号数组读取，也不释放 normative protocol 的 HOLD。