# MAGI-HG ETGI v2 实验启动计划（P0）

仅执行 P0 数学/数值修复与验证；不执行 P1 优化器预算实验、warm-start、平滑候选控制或 P2 真实数据 ETGI v2 拟合。
所有命令从仓库根目录以 `.venv/bin/python` 运行，且 `PYTHONPATH="$(pwd)"`、单线程 BLAS、`-W error::RuntimeWarning`。

## 0. 冻结核查

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  scripts/magi_hg_etgi_v2_freeze_protocol.py
```

验证 v1 所有 frozen 文件 SHA 不变、v1 FAIL 保留、v1 protocol/design SHA 与预期一致，生成
`results/magi_hg/etgi_v2_protocol.json`。

## 1. P0-LINK：exact-vs-smooth `exp_linear` 一致性审计

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_p0_link formal
```

交付 `results/magi_hg/etgi_v2_p0_link.json`：
- v2 单一平滑链接常量与实现声明；
- 配置 `tau=2.0` 与 6 个 selected fitted tau 的 exact/smooth 值/一阶/二阶/三阶导数对照；
- 6 个动物 eta 范围与 kink 距离、within 0.05/0.01 单元计数；
- C1 72 单元 exact 复算与 smooth NLL/profile 对照（GH64/GH128），保留单元级记录；
- 一致性网格 exact/smooth 条件均值与二阶矩；
- 12 个 C2 保存拟合逐动物审计（selected: exact/smooth 目标、固定 z NLL、logdet、exact Cholesky 失败显式记录；
  baseline: `link_split_applicable=false`）。

## 2. P0-GRAD：ZFM replay + FD + 独立 torch 隐式梯度验证

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_p0_grad formal
```

交付 `results/magi_hg/etgi_v2_p0_grad.json`：
- 简单合成点（all-free nb/exp_linear）v1 tight vs torch 隐式梯度、Hessian、logdet、下降方向检查；
- ZFM-02373 保存参数重建（`init_raw` 精确复现）；默认 replay 与保存 v1 产物核对；默认 vs tight z 差；
- tight 模式 Hessian 特征值/条件数与分量分解（partial、0.5*ld_p、g_imp、backprop raw）；
- ZFM 全 73 维 FD（epsilon 表、逐次拒绝/Cholesky 失败/非收敛原因、逐坐标判定）；
- 代表坐标多尺度敏感性格（含显式失败记录）；
- ZFM torch 隐式梯度逐坐标对照；
- 显式保留 v1 FAIL，不重跑 v1 拟合。

## 3. P0-COV：完整联合解析协方差验证

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_g_eval formal
```

交付 `results/magi_hg/etgi_v2_g_eval.json`：
- 合成参数下 NB/Poisson 同时间跨 probe、跨时间、累计 H=8 完整协方差；
- 对称/PSD/有限、条件噪声仅对角 `(h,i)`、对角混合方差一致；
- GH32 vs GH96 收敛与独立 MC（N=200000, seed=20261221）验证；
- 明确 v1 G 未修改且仍 blocked。

## 4. P0 评分与验证

```bash
PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_score formal

PYTHONPATH="$(pwd)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -W error::RuntimeWarning \
  -m experiments.magi_hg_round.etgi_v2_score validate
```

交付 `results/magi_hg/etgi_v2_p0_score.json` 与 `results/magi_hg/etgi_v2_validation.json`；
严格有限扫描、v1 不变、无 P1/P2、无真实数据联合拟合、无 promotion。

## 5. 交付检查

- 所有 v2 JSON 严格有限；显式失败记录完整；v1 文件 SHA 不变。
- 临时 `/tmp` 诊断脚本不进入仓库；提交时只包含 v2 文档、freezer、模块、协议与结果。
- P0 全部通过后才允许设计 D1 合成恢复；P0 失败则停止后续阶段并记录失败门。
