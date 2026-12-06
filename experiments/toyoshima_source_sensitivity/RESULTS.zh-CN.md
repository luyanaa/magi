# 来源动物敏感性：全量结果与假说更新

_Toyoshima 冻结 cohort；producer 为 `FULL_COMPLETED`，独立 full audit 为 `PASSED_TECHNICAL_AUDIT`、零差异。_

---

## 研究范围与计分

本报告依据 [results.json](results.json)（SHA-256 `affdd1cb0332d14327e9ff2336ff169f08d34164c5e7efb177a1fe4360ae04d9`）和 [audit/full_independent_receipt.json](audit/full_independent_receipt.json)（SHA-256 `5557aa443fcde6cb90a8c2026373ab8e2fb029a35ca9847bf3bf6274c03893e6`）。Full audit 对预期的来源 joint、预测/评分/状态、M0/M*、endpoint、$[0m\rho$与 tie、有限风险范围、TV、receipt/hash 和固定槽做了 `PASSED_TECHNICAL_AUDIT`/`differences=[]` 核对。

固定队列包含 17 个 target animals 与 17 个全局来源动物情景；8 个 AN×literal-neuron strata 彼此重叠，不视作独立样本。每情景输出 80 record、76 unit、8 stratum slots。M0 是原始 primary paired unit mask（全队列 51 units）；M* 是在 full-source 与全部预声明适用删除情景下，target 完整且 H/C/prior 的所有 expected repeats 均有定义的共同支持集（33 units）。M* 仅由 support 与 target completeness 决定，不依风险分数。

`S0=[N-11,N-8)`、`S1=[N-7,N-4)`、`S2=[N-3,N)`；三类 `-1/0/+1` 表示各窗局部斜率变化符号，不是活动水平升降，也不是控制输入。H=`P(S2|S0,S1)`，C=`P(S2|S1)`，prior=`P(S2)`。先按 record 计算三类 Brier 平方误差和，再平均 expected repeats，最后对完整 unit 等权平均；`Δ=H−C`，负值表示 H 的 Brier 较低。下表显示值四舍五入至 6 位；精确分数保留在 JSON。风险范围为预声明 active source-deletion 情景均值的有限枚举范围，不是 CI。

## 固定 mask 与同域风险

第一张表并列原始 M0 baseline 与在同一 M* mask 上重新计算的 full-source baseline；不把 M0 的风险直接与缩小后的 M* 风险冒充同域比较。Active 情景只按 M* 至少一个原 fold 对来源动物 j eligible 且实际删除正质量定义；`n=0` 表示该层没有 active deletion，null 保持 null。

| 层 | M0 unit n | M0 baseline Δ mean | M* unit n | full-source M* Δ mean |
| --- | ---: | ---: | ---: | ---: |
| AN0×ASEL | 5 | -0.133333 | 3 | -0.222222 |
| AN0×ASER | 6 | +0.055556 | 0 | null |
| AN0×BAGL | 10 | +0.199556 | 10 | +0.199556 |
| AN0×BAGR | 11 | -0.036636 | 7 | +0.085367 |
| AN1×ASEL | 6 | 0.000000 | 4 | 0.000000 |
| AN1×ASER | 3 | +0.185185 | 3 | +0.185185 |
| AN1×BAGL | 5 | +0.300000 | 3 | -0.125000 |
| AN1×BAGR | 5 | +0.066667 | 3 | +0.111111 |

Full-source `M*` absolute Brier risk means（H/C/prior）如下，均为同一 M* units 上的等 unit 平均；空域不造 0。

| 层 | H | C | prior |
| --- | ---: | ---: | ---: |
| AN0×ASEL | 0.000000 | 0.222222 | 0.080000 |
| AN0×ASER | null | null | null |
| AN0×BAGL | 0.932889 | 0.733333 | 0.588000 |
| AN0×BAGR | 0.784257 | 0.698889 | 0.496429 |
| AN1×ASEL | 0.000000 | 0.000000 | 0.000000 |
| AN1×ASER | 1.000000 | 0.814815 | 0.720000 |
| AN1×BAGL | 0.000000 | 0.125000 | 0.055556 |
| AN1×BAGR | 1.000000 | 0.888889 | 1.000000 |

对同一 M* mask，以下是每层 active deletion 情景下 H/C/prior 与 Δ 的 scenario-mean range。它们是有限 cohort 枚举值，no-op 情景不计作 active 扰动，但其 raw 状态仍保留在 results.json。

| 层 | active n | active Δ mean range |
| --- | ---: | ---: |
| AN0×ASEL | 6 | -0.407407–0.000000 |
| AN0×ASER | 0 | null |
| AN0×BAGL | 11 | +0.149333–+0.277333 |
| AN0×BAGR | 11 | +0.028341–+0.207292 |
| AN1×ASEL | 7 | 0.000000–0.000000 |
| AN1×ASER | 6 | 0.000000–+0.592593 |
| AN1×BAGL | 7 | -0.222222–0.000000 |
| AN1×BAGR | 7 | 0.000000–+0.370370 |

| 层 | active H range | active C range | active prior range |
| --- | ---: | ---: | ---: |
| AN0×ASEL | 0.000000–0.000000 | 0.000000–0.407407 | 0.000000–0.125000 |
| AN0×ASER | null | null | null |
| AN0×BAGL | 0.832889–1.082889 | 0.655556–0.805556 | 0.575704–0.605556 |
| AN0×BAGR | 0.641399–0.998542 | 0.613058–0.791251 | 0.469356–0.514109 |
| AN1×ASEL | 0.000000–0.000000 | 0.000000–0.000000 | 0.000000–0.000000 |
| AN1×ASER | 0.666667–1.500000 | 0.666667–1.000000 | 0.666667–0.750000 |
| AN1×BAGL | 0.000000–0.000000 | 0.000000–0.222222 | 0.000000–0.080000 |
| AN1×BAGR | 0.666667–1.500000 | 0.629630–1.129630 | 0.927407–1.156296 |

### S2 endpoint 计数

`unit n` 与 `S2 record n/expected record n` 是不同分母。每个计数格按 `S2=-1/0/+1` 顺序列 record counts；例如 AN0×BAGR 的 M0 有 11 个 units、12 个 target records。

| 层 | M0 unit n | M0 S2 counts; records n/expected | M* unit n | M* S2 counts; records n/expected |
| --- | ---: | --- | ---: | --- |
| AN0×ASEL | 5 | 0/0/5; 5/5 | 3 | 0/0/3; 3/3 |
| AN0×ASER | 6 | 1/0/5; 6/6 | 0 | 0/0/0; 0/0 |
| AN0×BAGL | 10 | 6/0/5; 11/11 | 10 | 6/0/5; 11/11 |
| AN0×BAGR | 11 | 4/0/8; 12/12 | 7 | 2/0/5; 7/7 |
| AN1×ASEL | 6 | 0/0/6; 6/6 | 4 | 0/0/4; 4/4 |
| AN1×ASER | 3 | 2/0/1; 3/3 | 3 | 2/0/1; 3/3 |
| AN1×BAGL | 5 | 4/0/1; 5/5 | 3 | 3/0/0; 3/3 |
| AN1×BAGR | 5 | 3/0/2; 5/5 | 3 | 1/0/2; 3/3 |

### Per-scenario prior zero-loss guard

Prior ceiling 状态按每个预声明来源情景报告，来源 ID 集为 `{1,2,4,5,6,7,9,10,11,12,13,14,15,17,20,22,23}`。`observed_zero_prior_loss_ceiling` 仅表示该 scenario/domain 的 prior unit loss 均为零；它是 endpoint guard，不是机制判据。`unknown_empty_domain` 是空域，不能当作零 prior loss。

| 层 | M0 guard（17 情景） | M* guard（17 情景） |
| --- | --- | --- |
| AN0×ASEL | observed ceiling: j=20；not-zero: 16 | observed ceiling: j=20；not-zero: 16 |
| AN0×ASER | not-zero: 17 | unknown_empty_domain: 17 |
| AN0×BAGL | not-zero: 17 | not-zero: 17 |
| AN0×BAGR | not-zero: 17 | not-zero: 17 |
| AN1×ASEL | observed ceiling: all 17 | observed ceiling: all 17 |
| AN1×ASER | not-zero: 17 | not-zero: 17 |
| AN1×BAGL | not-zero: 17 | observed ceiling: j=10；not-zero: 16 |
| AN1×BAGR | not-zero: 17 | not-zero: 17 |

## AN0×BAGR 与四个 M* 支持排除

AN0×BAGR 的原始 M0 primary paired mean 为 `Δ=-0.036636`（11 units；6 negative、1 zero、4 positive）。在完全相同的 7-unit M* 上重新计算的 full-source baseline 已为 `Δ=+0.085367`；11 个 active 单源删除的 M* Δ means 全在 `+0.028341` 至 `+0.207292`。M0 与 M* mask 的组成不同，因此这里的负到非负是 mask/domain composition effect，不是删源造成的 flip；比较删源时使用的始终是重算后的同一个 M* full-source baseline。

M0 中四个后来因 sole-donor query 支持而不进入 M* 的 unit，原始 baseline 预测依旧是 defined 且 Δ 为负；这保留了它们在 M0 的观测，不把 scenario 删除后的 undefined 说成错误预测。

| target unit | 原始 M0 Δ | sole source animal；query pair | target record；ρ_ijq |
| --- | ---: | --- | --- |
| `1:AN0:BAGR` | -32/49 (-0.653061) | 23；(-1,+1) | record 1；1 |
| `7:AN0:BAGR` | -8/121 (-0.066116) | 15；(+1,-1) | record 7；1 |
| `15:AN0:BAGR` | -8/121 (-0.066116) | 7；(+1,-1) | record 18；1 |
| `23:AN0:BAGR` | -31/144 (-0.215278) | 1；(-1,+1) | record 24；1 |
+
以上 query 的 `rho_ijq=rho_max_iq=1`，删除 sole donor 后 pair mass 为 0。尤其 `23:AN0:BAGR` 的 record 24 在 full source 下是 target-supported（`S2=-1`，H/C/prior 都 scored）；它的 query `(-1,+1)` 唯一由 source animal 1 支持。删掉 1 后该 history query 失去来源支持，所以 unit 不在 M*，并非 target record 24 数据缺失或原预测“错误”。四个被排除动物与 sole donor 对应为 `1←23, 7←15, 15←7, 23←1`。

其他层的边界读法也应保持保守：AN0×ASER 的 M* 为空（n=0，H/C/prior 与 Δ 风险均 null，active n=0），不能记为零风险；AN0×ASEL 与 AN1×BAGL 的负 M* Δ 分别发生在只观察到 S2=+1、只观察到 S2=-1 的 endpoint；AN1×ASEL 的 full-source M* H/C/prior 均为 0，M* S2 仅有 +1，且全部 17 个 scenario 都触发 prior zero-loss guard，不能据此区分历史与其他解释。

## 假说更新、限制与后续设计

候选假说“AN0×BAGR 的 H 优势在共同支持域对单一来源删除稳健”被本 cohort 结果削弱：原 M0 的 AN0×BAGR Δ 均值为负，但 M* 的 full-source baseline 已转为正，且所有 active deletion 的同域均值也为正。此处首先是共同支持 mask 组成差异，不能称作删除导致的符号翻转；有限枚举也不等于总体稳健性证明。

本结果只研究这轮既定的有限 cohort 来源稳健性。它不能确定 S0 是否有信息，也无法据此确定内在 memory 有无或 Markov 阶数（包括是否为二阶齐次 Markov），更不能识别因果控制律。未知静态 context、未知输入、处理/测量误差与有限样本估计仍是竞争解释。没有总体分数或全局 winner，没有统一科学验收阈值、p 值、置信区间、bootstrap/permutation、外部复制或盲预注册。

下一步可设计状态充分性与上下文竞争解释的区分研究，沿用已有信号并预先界定可辨识的比较；这只是后续设计建议。本轮没有增加模型、正则化、窗口或新采集。

## 证据索引

- 实际数值、所有 scenario raw 状态与精确分数：[results.json](results.json)。
- 独立 full parity 与 M* sole-donor explanation：[audit/full_independent_receipt.json](audit/full_independent_receipt.json)。
- frozen input/code binding：[input_receipt.json](input_receipt.json)。
- 方法与固定边界：[CARD.zh-CN.md](CARD.zh-CN.md)、[protocol.json](protocol.json)。
