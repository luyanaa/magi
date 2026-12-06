# Toyoshima pattern-window 实验

## 当前状态

冻结协议下的主记录 sample6 与独立 refit sample4 已依序各运行一次；两次 CLI 退出码均为 0，结果状态均为 `complete`。Oracle Gate2 独立数值重放已通过技术核验（29,798 项比较、20,250 个数值数组比较、0 失败）；这不是统一科学接受门槛，也不改变四项预设对比。

## 问题与范围

在固定有限的 Gaussian ridge 模型族中，检验 15 维 PCA-mode 历史是否能在“完整瞬时神经向量 + 强名义时钟”之上改善未来 6 维窗口摘要的预测。四项预先规定的对比分别是 sample6/sample4 × H10/H30；逐项报告，不挑选记录或时域。主要量为每周期配对的 normalized joint-NLL 差（history − baseline）的等周期均值；ES 为互补评分而非否决条件。

这只是对已暴露记录的预先冻结再分析，不是盲法验证。样本仅有两只动物（sample6、sample4）；每只动物内的周期是相关序列 block，不是独立动物重复，因此不能据此估计动物总体。结果不支持物理 Markov 不足、因果控制、closure、行为解释、跨记录迁移或未见样本复制的主张。上游预处理的时间支持未知；不计算 iid 帧 p 值、独立周期检验或总体置信区间。更多结果、支持数及限制见 [RESULTS.zh-CN.md](RESULTS.zh-CN.md)。冻结定义在 [EXPERIMENT_CARD.md](EXPERIMENT_CARD.md) 与 [protocol.json](protocol.json)。

## 可复现文件

- 实现：`pattern_window_core.py`；CLI：`run_pattern_window.py`；聚焦测试：`test_pattern_window_core.py`。
- 预运行证据：`preflight_record6.json`、`preflight_record4.json`。原始候选 `release_manifest.json` 未修改。
- Gate1 批准绑定：`gate1_approval.json`，SHA-256 `5d65735eadfe3a7b0bdc184666385bd7fac45b39b45228589f26ae90709d45a7`。它绑定原候选 release SHA `47123e310d2d8ab18791dd4aef9ed868275bf0b5dfed7a489b889208c71ab206`、protocol SHA `751d0cede9b54f2560377be77a8a91ae8b1cb335b1c425a73e6ff440063be735`、core SHA `4b234a4d331078340c2e31384f34118deaeaf8beff33f42eb82a7d90efa826bd`、runner SHA `852cac618e991995b795ed237e781a20754099202b2b6f5743dc0d1709df12e5`、两条 preflight/source-bundle 身份及 Oracle Gate1 decision。批准文件与原候选分别保存；后者未覆盖。
- 运行产物：`runs/record6_pattern_window/` 与 `runs/record4_pattern_window/`，各含 `run_receipt.json`、`cli_command_receipt.json`、`results.json` 和四个外层 fold × horizon 的 NPZ。receipt 保存原始输入、依赖代码、协议和运行时身份；NPZ 保存逐 origin 的目标、预测、评分及可重放参数。逐文件 SHA 与大小见 [RESULTS.zh-CN.md](RESULTS.zh-CN.md) 及 deepwork 进度记录。
- 变更历史：[CHANGELOG.md](CHANGELOG.md)。

## 实际启动与 Gate1 文件绑定

两次均通过冻结的 `run_pattern_window.py main(argv)` 入口调用。实际启动中唯一被覆盖的 runner 模块变量是 `r.RELEASE_PATH=pathlib.Path("experiments/toyoshima_pattern_window_round/gate1_approval.json").resolve()`；它仅将 release 文件 I/O 指向 Gate1 批准 artifact，没有覆盖任何科学全局、参数、实现或协议常量。receipt 将它记录为 `release_path_override="gate1_approval.json"`。CLI 的 `--gate1-release-manifest-sha` 使用该批准文件 SHA（而不是原候选 release 文件 SHA）。实际 argv、批准文件 SHA、路径覆盖、环境、完整 stdout/stderr 与真实 Python 退出码，分别保存在各自 `cli_command_receipt.json`。

共同环境：现有 `.venv` Python 3.11.17、NumPy 2.4.6、SciPy 1.17.1；`PYTHONPATH=experiments/toyoshima_pattern_window_round`、`PYTHONDONTWRITEBYTECODE=1`，`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=VECLIB_MAXIMUM_THREADS=NUMEXPR_NUM_THREADS=1`。未安装依赖、未联网、未修改配置。两份 command receipt 均记载 Python exit `0`、stdout 53,960 bytes、stderr 0。

执行先后与精确 CLI argv：

1. `record6_pattern_window`：
   `run --sample-id 6 --gate1-protocol-sha 751d0cede9b54f2560377be77a8a91ae8b1cb335b1c425a73e6ff440063be735 --gate1-preflight-sha 8da2a53be57037ec62f2a66892be8eed979b48c2457efaf0796a02f2bb287941 --gate1-source-bundle-sha cb9206470f18600a87d4c0517a79f67b1773ad2436248e82222b11ca97ab89bd --gate1-release-manifest-sha 5d65735eadfe3a7b0bdc184666385bd7fac45b39b45228589f26ae90709d45a7`
2. 随后 `record4_pattern_window`：
   `run --sample-id 4 --gate1-protocol-sha 751d0cede9b54f2560377be77a8a91ae8b1cb335b1c425a73e6ff440063be735 --gate1-preflight-sha b2929ac4d55e4a1fa451ebf0ec3fd58d635c1c6936dcb91faee081f38a9e98c3 --gate1-source-bundle-sha 8961aa8c7a157e5c0b42c24d5d91c96cc1201abe9ae6a2342914089fda87c016 --gate1-release-manifest-sha 5d65735eadfe3a7b0bdc184666385bd7fac45b39b45228589f26ae90709d45a7`

这两个既有 CLI 兼容 run ID 是冻结 runner 默认名；无额外真实运行、结果调参或重跑。

### 实际 Python 启动器原文（历史记录；仅审计，不执行）

以下两条 shell 字符串由本 agent 的真实工具调用历史逐字取回，未在本轮重放。仅用于精确复现记录的运行/收据封装；再次执行会重新处理真实数据，**不得作为本轮验证命令**。

sample6：
```sh
PYTHONPATH=experiments/toyoshima_pattern_window_round PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python -c 'import io,json,pathlib,sys; import run_pattern_window as r; r.RELEASE_PATH=pathlib.Path("experiments/toyoshima_pattern_window_round/gate1_approval.json").resolve(); args=["run","--sample-id","6","--gate1-protocol-sha","751d0cede9b54f2560377be77a8a91ae8b1cb335b1c425a73e6ff440063be735","--gate1-preflight-sha","8da2a53be57037ec62f2a66892be8eed979b48c2457efaf0796a02f2bb287941","--gate1-source-bundle-sha","cb9206470f18600a87d4c0517a79f67b1773ad2436248e82222b11ca97ab89bd","--gate1-release-manifest-sha","5d65735eadfe3a7b0bdc184666385bd7fac45b39b45228589f26ae90709d45a7"]; runid="record6_pattern_window"; out,err=io.StringIO(),io.StringIO(); oldout,olderr=sys.stdout,sys.stderr; sys.stdout,sys.stderr=out,err; code=r.main(args); sys.stdout,sys.stderr=oldout,olderr; receipt={"schema":"toyoshima_pattern_window_cli_command_receipt_v1","run_id":runid,"program":"run_pattern_window.py main(argv)","argv":args,"release_path_override":"gate1_approval.json","approval_sha256":"5d65735eadfe3a7b0bdc184666385bd7fac45b39b45228589f26ae90709d45a7","environment":{"PYTHONPATH":"experiments/toyoshima_pattern_window_round","PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","VECLIB_MAXIMUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"},"python_exit_code":code,"stdout":out.getvalue(),"stderr":err.getvalue()}; path=r.EXPERIMENT_DIR/"runs"/runid/"cli_command_receipt.json"; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(receipt,indent=2,ensure_ascii=False,allow_nan=False)); print(json.dumps({"run_id":runid,"python_exit_code":code,"stdout_bytes":len(out.getvalue().encode()),"stderr_bytes":len(err.getvalue().encode()),"receipt_path":path.relative_to(r.ROOT).as_posix()},allow_nan=False)); sys.exit(code)'; rc=$?; printf 'PYTHON_EXIT_CODE=%s\n' "$rc"; exit 0
```

sample4：
```sh
PYTHONPATH=experiments/toyoshima_pattern_window_round PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python -c 'import io,json,pathlib,sys; import run_pattern_window as r; r.RELEASE_PATH=pathlib.Path("experiments/toyoshima_pattern_window_round/gate1_approval.json").resolve(); args=["run","--sample-id","4","--gate1-protocol-sha","751d0cede9b54f2560377be77a8a91ae8b1cb335b1c425a73e6ff440063be735","--gate1-preflight-sha","b2929ac4d55e4a1fa451ebf0ec3fd58d635c1c6936dcb91faee081f38a9e98c3","--gate1-source-bundle-sha","8961aa8c7a157e5c0b42c24d5d91c96cc1201abe9ae6a2342914089fda87c016","--gate1-release-manifest-sha","5d65735eadfe3a7b0bdc184666385bd7fac45b39b45228589f26ae90709d45a7"]; runid="record4_pattern_window"; out,err=io.StringIO(),io.StringIO(); oldout,olderr=sys.stdout,sys.stderr; sys.stdout,sys.stderr=out,err; code=r.main(args); sys.stdout,sys.stderr=oldout,olderr; receipt={"schema":"toyoshima_pattern_window_cli_command_receipt_v1","run_id":runid,"program":"run_pattern_window.py main(argv)","argv":args,"release_path_override":"gate1_approval.json","approval_sha256":"5d65735eadfe3a7b0bdc184666385bd7fac45b39b45228589f26ae90709d45a7","environment":{"PYTHONPATH":"experiments/toyoshima_pattern_window_round","PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","VECLIB_MAXIMUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"},"python_exit_code":code,"stdout":out.getvalue(),"stderr":err.getvalue()}; path=r.EXPERIMENT_DIR/"runs"/runid/"cli_command_receipt.json"; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(receipt,indent=2,ensure_ascii=False,allow_nan=False)); print(json.dumps({"run_id":runid,"python_exit_code":code,"stdout_bytes":len(out.getvalue().encode()),"stderr_bytes":len(err.getvalue().encode()),"receipt_path":path.relative_to(r.ROOT).as_posix()},allow_nan=False)); sys.exit(code)'; rc=$?; printf 'PYTHON_EXIT_CODE=%s\n' "$rc"; exit 0
```

## Gate2 数值重放与产物恢复

Oracle 使用 `.venv/bin/python experiments/toyoshima_pattern_window_round/review/gate2_reference.py`，退出码 0；最大绝对误差 `1.1198153515579179e-11`（`rtol=5e-8, atol=2e-10`）。重放覆盖两条记录的输入身份、8 个 fold×horizon 产物、逐阶段 PCA/scalers/targets、特征、144 个候选、最终拟合与校准协方差，以及逐 origin 评分、周期/相位/within-cycle/equal-cycle 汇总。独立报告见 [Gate2 数值复核](review/gate2_numerical_review.json)；先前 pre-decode 阻断报告保留于 [gate2_predecode_blocker.json](review/gate2_predecode_blocker.json)。

四个暂缺 NPZ 从 DriveFS `canceled_uploads` 中按原路径映射 lines 253–256 恢复到缺失的运行目录；未重跑 producer，也未作确定性重构。用户指定的 `lost_and_found/lost_and_found_data.txt` lines 27–30 映射的是运行目录中原已存在的四个产物，未用于覆盖或恢复，来源文件均保留。恢复记录见 [artifact_recovery_receipt.json](artifact_recovery_receipt.json) 与 [artifact_recovery_search_addendum.json](artifact_recovery_search_addendum.json)。后者记录 record4/outer_2_H30 SHA 的纯抄录修正；权威值 `79369e5b124638b4c719ce0f38cd655d2f94edf3809098c53026ef560144f545` 来自冻结 run receipt 的 artifact index 与 Gate2 输入身份核验，旧恢复收据保持不变。无模型/科学参数或输出更改。
