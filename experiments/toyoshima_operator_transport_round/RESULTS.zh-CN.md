# Toyoshima operator-transport round — two-card technical closure

**状态：Card 1 与 Card 2 的 smoke/full 均 exit 0；两卡 formal technical
review 均 PASS_TECHNICAL_REVIEW_ONLY；Parent 已完成最终源码/claim/数值
复核。** 本文是技术闭环记录，不是 scientific PASS、独立复制、因果/
控制律或机制结论；无 global scientific PASS。

## 1. 冻结输入与协议

- DESIGN `8e643f7a1199f385f74463f0bef114fccf41d45cd26acb04a657a8341c89c294`
- protocol `ff14165cc6405847f0ded321f0d53ddb1c1c912459dd4ca877a1e5a277ad7f53`
- preflight `a0f11607801c9503934fb0ee06435c789069805079af406f1c011f6261066c1f`
  （script `13cfb2f6b4fbf4e79b1cfe4eea75f3c63c00c35aa392d533ce3d6be0d8e04020`），
  未修改。
- 接受输入：state cache `45f2472…ab3a`、accepted predictive protocol
  `dadc2f22…22eb`、accepted predictive C3 `089dada…e380`、source plan
  `9500b98…bafe`、temporal protocol `5d3c13d…16e2`、temporal C3
  `bd55b2d…6605`；均由 `core.verify_protocol_pins` 在真实运行前核验。

## 2. Card 1 hypothesis

若 source animals 上的固定 affine 一步算子主要反映可跨期转运的
state→next-state 结构，则只用每条 source trace 首个转移 `S0→S1` 拟合的
`T_E`，在同一 held-out animal 的末端相对转移 `S_(L−2)→S_(L−1)` 上应保留
预测效用。诊断参考 `T_L`（只用 source final transitions、同样本数、同
early 坐标）与常数/持久化基线共同限制该解释。

## 3. 方法（冻结摘要）

- 76 unit slots、63 scored/13 unsupported；target animal 全部 AN/records 从
  对应同 AN×neuron source pool 排除；missing label 不补零、不进入 `R_a`。
- 每条 source trace 一个 early row `S0→S1` 和一个 final row
  `S_(L−2)→S_(L−1)`，权重 `1/(D_s R_a)`。
- early moments 只用 source `S0,S1`，donor→record→两 state 等权，
  weighted population variance `ddof=0`；inner split 从 inner-training
  donors 重算；target 无 moments/校准。
- `T_E` own λ：source-animal inner LOAO，early 训练 + early 验证；`T_L` own
  λ：final 训练 + final 验证；两者共用 early 坐标。固定完整 6-grid，
  精确并列取较大 λ。
- Ridge：`Σ w_i||Y−(b+AX)||² + λ||A||²_F`；slope 罚、截距不罚。
- `P` current state；`M_E` source early `S1` 常数均值；`M_L` source final
  `S_(L−1)` 常数均值（仅 final）。
- 评分：同一 early-derived `MSE3=(1/3)Σ_k(Z_target,k−Z_pred,k)²`；
  record→unit→AN→animal 等权；animal-equal 汇总。

## 4. 实际执行

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B \
  experiments/toyoshima_operator_transport_round/run.py card1 --phase smoke --overwrite
# exit 0; 24 unit slots, 18 scored, 6 unsupported; 20 early + 20 final rows

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B \
  experiments/toyoshima_operator_transport_round/run.py card1 --phase full
# exit 0; 76 unit slots, 63 scored, 13 unsupported; 65 early + 65 final rows
```

Synthetic tests（exit 0，13 tests）：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m unittest \
  experiments.toyoshima_operator_transport_round.test_transport_core \
  experiments.toyoshima_operator_transport_round.test_card1 -v
```

测试覆盖：独立权重 oracle；L=3/4/6 early/final 索引；L=3 early/final 共享
`S1`；source `j≥2` 扰动保持 early μσ / early CV λ / `T_E` coeff / early+TE
final predictions 不变，而 `T_L`/`M_L` 可改变；target animal 全 records
排除；target 全状态扰动不改变 source fit；零尺度 moments 与非有限 target
保留 unsupported；少于两个 donor 时 tuning unsupported；非有限 validation
target 的 CV cell 必须为 `None`；constant held-out target 可评分且
`P_early/P_final` 精确为 0。

### 4.1 Post-run CV guard（正式 review 前修正）

真实实现审阅发现 `transport_core.inner_cv` 只拒绝 `prediction is None`，
未检查 normalized validation target、MSE 与加权 total 的有限性。合成
consumer regression（3 source animals，animal 3 final target 置 NaN）在修正
前实际复现：`animal_losses["3"]` 六个 λ 全部为 `NaN`，`mean_loss` 为
`None`，无异常。修正仅增加 validation target/loss/contribution/total 的
有限性 guard，使未知 cell 变为 `None` 并记录
`nonfinite_validation_target` / `nonfinite_validation_loss`，保持完整 grid
failure；不改有效数学分支、不加 fallback。

修正前 canonical 四 JSON 与旧 `transport_core.py` 已 byte-exact 保存在
`superseded/card1_nonfinite_cv_contract/`（含 provenance），未删除、未覆盖。
修正后 13/13 synthetic tests 通过，真实 4-animal smoke 与 full 均 create-only
重建 canonical：smoke 24 units / 18 scored / 6 unsupported / 20+20 rows；
full 76 / 63 / 13 / 65+65。与修正前结果逐项比较：unit/mask 完全一致，
λ 最大差 `0`，per-prediction 最大差 `0`，per-loss 最大差 `0`；两个
numeric result 文件 byte-identical（SHA 不变），仅 receipts 的
`transport_core.py` code pin 更新。Guard 只处理异常输入。

## 5. 覆盖与执行检查

| 项 | full |
|---|---:|
| unit slots | 76 |
| scored | 63 |
| unsupported_no_present_record | 13 |
| animals | 17 |
| AN×neuron strata | 8 |
| record slots | 80（65 present / 15 missing_label） |
| early target rows | 65 |
| final target rows | 65 |
| early inner CV selected | 63/63 |
| final inner CV selected | 63/63 |
| outer fits ok | 63/63 + 63/63 |
| max abs source weight-sum deviation | 2.22e−16 |

13 unsupported units 保留原 status/reason（`no_present_target_trace`），
无零值、无删除、无 fit。

## 6. 实际结果

Animal-equal mean/median（17 animals；loss 越小越好）：

| field | mean | median |
|---|---:|---:|
| `TE_early` | 1.5737348202 | 0.8147189364 |
| `TE_final` | 1.5607054266 | 0.8824051856 |
| `TL_final` | 1.3596805433 | 0.8950954848 |
| `P_early` | 2.2426428117 | 0.7853924901 |
| `P_final` | 1.4594778084 | 0.7899395759 |
| `ME_early` | 1.6822543773 | 0.9625746954 |
| `ME_final` | 1.7797446378 | 0.9521525278 |
| `ML_final` | 1.7648250605 | 0.9184546907 |

预定义 contrast（animal-equal mean；negative animals 为该差为负的动物数）：

| contrast | mean | median | negative |
|---|---:|---:|---:|
| `Δ_late = TE_final−TL_final` | +0.2010248833 | −0.0226394771 | 10/17 |
| `Γ = (TE_final−P_final)−(TE_early−P_early)` | +0.7701356098 | +0.2830241417 | 6/17 |
| `TE_final−P_final` | +0.1012276182 | +0.1463555467 | 6/17 |
| `TE_final−ME_final` | −0.2190392112 | −0.0744194843 | 12/17 |
| `TE_final−ML_final` | −0.2041196339 | −0.1765146674 | 11/17 |
| `TE_final−TE_early` | −0.0130293936 | +0.0011744460 | 8/17 |

λ counts：

- `T_E`：`1e-3:1`、`1e-2:1`、`1e-1:14`、`1:20`、`10:27`。
- `T_L`：`1e-2:1`、`1e-1:19`、`1:19`、`10:24`。

## 7. 解释

- `T_E` 的 final animal-equal mean 为 `1.5607`，高于 `T_L` 的 `1.3597`
  （`Δ_late=+0.2010`）；10/17 动物差为负、median 小负。组均值方向不支持
  “early-only 算子优于同样本 final 算子”；动物异质明显，且末尾位置随 trace
  length 改变，不能把该差解释为 operator nonstationarity。
- `T_E` 相对 persistence 的 early 优势在 final 消失/反转：
  `Γ=+0.7701`（6/17 负）。这是描述性 risk change，不是 time-stationarity
  test。
T_E 在末段相对 M_E 和时间匹配 M_L 均有动物等权平均预测收益，说明在这两个常数均值基线之外仍有可用预测信息；但其末段风险高于 persistence 和 T_L，未保留相对持久性的早期优势，也不支持把它作为无需时段校准的充分转运算子。这些都是该队列的描述性点估计，不识别机制、因果或时间平稳性。
- 36 条 L=3 的 early `(S0,S1)` 与 final `(S1,S2)` 共享 `S1`，不是严格
  disjoint transfer；29 条 disjoint traces 只作几何描述，未做 gap 子集分析。
- 无 p 值、CI、bootstrap、等效性/显著性检验或结果驱动阈值；旧 positive/
  negative 结果保持只读，本轮不构成 global scientific PASS。

## 8. 产物与 hashes

| 产物 | SHA-256 |
|---|---|
| `transport_core.py` | `07e3cfd32b150e8c59440cb7b31965b6039c6147d07cd9ffea315d4dbf2763fc` |
| `card1.py` | `c6a183454d295b1a698d8ac3a33f1f0a11660db0a349517afc28f908243e3750` |
| `run.py` | `9994ae0b0e8c37c535593a6caa1fa7e2b513e1eef6de45e4861d01176e09a081` |
| `test_transport_core.py` | `d7146f47d3aaf17e8a1edc01acecc4d697338e144d4e2fe14bbe35b5eb86c7c7` |
| `test_card1.py` | `a7f8df6b3795a149cd5bbebfa9e7b6256151d065221296c29339b28b31d077b3` |
| `card1_smoke_results.json` | `e07f10a994175480bb7912356905b8ef53d2abc0129bc32394e119c266e597a0` |
| `card1_smoke_receipt.json` | `c844bda47e3e814c843a5df69d7b498de368608a206f45642cb5ed7133e8d7c8` |
| `card1_results.json` | `5cebf76825117cd5d8a15f5e7b5c23e62d8d7753ce7a07cf59d769a06b266777` |
| `card1_receipt.json` | `8cb6fa9ad47daefc4d31866f219a9f4ec64dc680dc38d4f514e41340a020ac27` |

Full receipt 记录实际 command/exit 0/runtime、protocol/design/preflight pins、
6 个 frozen input pins、`transport_core.py`/`card1.py`/`run.py` code pins、
coverage/status/lambda/metrics/checks。结果 JSON 保存每 fold 的 source
`μ/σ`、`D_s/R_a`、record weights、逐 source early/final rows、inner CV 全
λ cell/animal losses、outer `b/A/B/rank`、逐 target raw/input_z/target_z/
predictions/losses/row ids，以及 record→unit→AN→animal→summary。

## 9. Card 2 — 固定 mask 与实现

Card 2 只取 accepted temporal C3 的**相邻一步** `j≥1` mask：100 rows
（`j={1:65,2:29,3:3,4:3}`）、65 traces、63 scored units、17 animals、8
strata、80 record slots（65 present / 15 missing_label）、13 unsupported
units。它不是 old 165-row h1，也不是 direct-h2 rows。

C 的 source-only `μ/σ`、λ、C predictions、persistence、source-mean 与 losses
逐项复用，不重拟合、不重做 CV；C binding 的 target_z / C loss /
persistence loss / source-mean loss / unit C 最大差均为 `0`。

实现（`background.py` + `card2.py` + `run_card2.py`）：

- `G`：source record weights `w_r=1/(D_sR_a)`；record states 均匀；
  `W` 为 within-record ddof1 weighted 二阶矩；`V` 为 record-mean
  covariance；`q=Σw_r/L_r`；`B_raw=V−qW` 后一次 PSD clip。
- `C_n=B+W/n` 对称化；`W/C_n` roundoff 容差
  `64 eps max(1,||A||₂)`；`C_n^+` 只保留 `>3 eps λmax` 的正特征值；
  `K=B @ C_n^+` 顺序固定，不交换/不对称化；null space → `μ`。
- `S/R` 各为 3-input→3-output affine residual correction，own 6-grid λ，
  source-animal inner LOAO，3×3 slope penalty、unpenalized intercept。
- Source residual 使用 nested source-animal cross-fit：每个 animal 的
  `μ_cf/σ_cf/B/W/G_cf` 只用其他 source-training animals；先还原
  `G_raw=μ_cf+σ_cf G_cf`，再用 common `σ_c` 除差值（不再减 `μ_c`），
  `g_c=(G_raw−μ_c)/σ_c`。inner validation nuisance 只用 inner-training
  animals；outer target 只用 outer-source animals。
- Source row weight `1/[D_sR_a(L_r−2)]`，record→row 等权；inner/source-CF
  子集重新计算 D/R。target/validation 每个 record 内部 row 等权，再
  record→unit→AN→animal。
- 记录每 CF source IDs、`μ_cf/σ_cf/B_cf/W_cf/G_cf/G_raw/g_c/d_S/d_R/u/
  weight`、common `μ_c/σ_c`、λ、b/A、raw 与 Z predictions；target 保存
  prefix、raw/Z target、G/S/R/C/P/mean predictions 与 losses。

Card 2 smoke（[1,15,17,23]，full source pool）exit 0：24 units、
18 scored / 6 unsupported、29 prefix target rows；仅接线/序列化检查。

## 10. Card 2 实际 full 结果

Full exit 0：76 units、63 scored / 13 unsupported、100 target rows、17
animals、8 strata、80 record slots；63/63 S 和 R inner CV 选 λ、outer fit
ok；126 fits / 5544 CV cells；source repeated triple rows 757；
`max_abs_source_residual_weight_sum_deviation=2.22e−16`。

Animal-equal mean/median（17 animals；loss 越小越好）：

| field | mean | median |
|---|---:|---:|
| `C` | 1.3321093905 | 0.8773907587 |
| `G` | 1.0236042925 | 0.6415160052 |
| `S` | 1.3011957095 | 0.8380750693 |
| `R` | 1.0982159963 | 0.7846367843 |
| `P` | 1.5089184660 | 0.7495976186 |
| `source_mean` | 1.6375457479 | 0.7887625219 |

预定义 contrast（mean / median / negative animals）：

| contrast | mean | median | negative |
|---|---:|---:|---:|
| `G−C` | −0.3085050980 | −0.1606173950 | 12/17 |
| `S−G` | +0.2775914170 | +0.1264639440 | 7/17 |
| `R−G` | +0.0746117038 | +0.0606154433 | 7/17 |
| `R−S`（main recency） | −0.2029797132 | +0.0198067326 | 6/17 |

17 个 paired animal 值（`G−C`, `S−G`, `R−G`, `R−S`）：

| animal | G−C | S−G | R−G | R−S |
|---:|---:|---:|---:|---:|
| 1 | −0.358039 | +0.398410 | +0.077105 | −0.321306 |
| 2 | −0.065823 | +0.199651 | +0.348349 | +0.148698 |
| 4 | −0.056350 | +0.126464 | −0.013013 | −0.139477 |
| 5 | −0.324877 | +0.041285 | +0.057958 | +0.016674 |
| 6 | +0.104180 | −0.091435 | −0.018866 | +0.072569 |
| 7 | −0.214017 | −0.254096 | −0.726407 | −0.472311 |
| 9 | +0.002393 | −0.176034 | −0.121442 | +0.054592 |
| 10 | +0.120031 | −0.286894 | −0.234489 | +0.052405 |
| 11 | −0.142150 | −0.043632 | −0.035541 | +0.008091 |
| 12 | +0.018334 | +3.016171 | +0.060615 | −2.955555 |
| 13 | −2.389592 | +0.146780 | +0.243551 | +0.096770 |
| 14 | −1.773696 | +0.786707 | +0.198943 | −0.587764 |
| 15 | −1.517920 | +0.701578 | +0.751771 | +0.050192 |
| 17 | −0.315136 | +0.275820 | +0.399591 | +0.123770 |
| 20 | −0.160617 | +0.214246 | +0.234053 | +0.019807 |
| 22 | +2.194724 | −0.146158 | −0.188184 | −0.042026 |
| 23 | −0.366030 | −0.189809 | +0.234405 | +0.424214 |

λ counts：

- `S`：`1e-4:3`、`1e-3:3`、`1e-2:7`、`1e-1:19`、`1:5`、`10:26`。
- `R`：`1e-4:6`、`1e-3:2`、`1e-2:2`、`1e-1:18`、`1:13`、`10:22`。

解释：`G` 的 animal-equal mean 低于 `C`、`S`、`R`；`S/R` 的组均值均未低于 `G`。
`R−S` 的动物等权组均值为负（−0.202980），R 在这个预定比较上优于 S；
median、多数方向及 animal 12 的尾部差异（S=3.221431、R=0.265876）只描述
异质性，不否定该均值结果，也不作为科学 veto。与此同时 `R−G` 为正
（+0.074612）、`S−G` 也为正（+0.277591），所以两项自由校正均未改善 G；
R 比 S 好不能写成在 G 之上的 recency 增益。`G−C` 为负（−0.308505），当前
可优先保留 G 作为该任务工作模型。G 包含 prefix 当前及历史输入，比 C 的
信息/正则结构也不同，因此不是纯 history 因果效应，更不能量化“X% 真实
背景”。G 训练使用 source 全时段，尚未测试 early-only G 的末段迁移，不能
说 G 已解决 Card 1 的时间迁移。`W` 只是静态模型的 within-record
variation/noise component，不是已识别物理噪声。无 p 值/CI/bootstrap/
显著性/等效性检验，无 median/majority/all-animal veto，不构成 global
scientific PASS 或 control law。

## 11. Card 2 产物与状态

| 产物 | SHA-256 |
|---|---|
| `background.py` | `82df6e4e902c3fb77d6509d80142f6598ed3cd13c0b4653c94f1ad1a4cda9c82` |
| `card2.py` | `49e86e2f7203ace6f93b145f7fe9ef27544813377a5b5c6d24832a55dd5a3c86` |
| `run_card2.py` | `521f4953f0b6941166ad3122a17b60f91595403862eb9acf54c56cd35309adb9` |
| `test_background.py` | `4afded11e338a6a67fbf5fa4d33cad0d715d54f5f3dbbdafbcab3fe9dd2b6de6` |
| `test_card2.py` | `e5610d7068416e0fae7f1653e6f26f62976f25a54ddbc9b55d5940c3e7cd32cb` |
| `card2_smoke_results.json` | `8dd6e9a8b7dd8d2b961c5d3444ce021e354b41861b5af22a31ccdf6f24b2e1e5` |
| `card2_smoke_receipt.json` | `2376e1608a0b159e4af556f1cb45bd0a0833b6a0f602590eff60484be6a9cf42` |
| `card2_results.json` | `6045fe1333e717ee3ff3839c1ede447f9044dd55b74c8a6c81dda1c3e24dad57` |
| `card2_receipt.json` | `2f637069408be075d008d2809b37c6bba6732499be4819752ef62e0584d09cb2` |
| `card2_audit_regression.json` | `212c10fe8ed1593ab1a65452de3af32df80c4e5f81184f754baf507e77d82a6d` |
| `review/card2_reference.py` | `6650fdcbb0eb6e649d079d06cf39e84d877cb9c001c4c6e13524e00f3ce2aaae` |
| `review/card2_reference.json` | `2a173a4e09c678d334500d387357fd78fd3d730f9fdeadff2ba7bce231c2f1f3` |
| `review/card2_comparator.py` | `b9fbe5955c52766cd1564fc3dc75f475bd55875715cdef87da25f4726f8edca3` |
| `review/card2_comparison.json` | `2ea2539d5acd45dab9a60d9cf2274d65c0114a7d78f86dac5578f8bf1668b41e` |
| `review/card2_review.json` | `8cd4e6f03a9149e36c1e5cbdd2c03f454c13185b4bf5442bc18e3c660a4e4019` |

Card 2 receipt 记录实际 command/exit 0/runtime、review gate、frozen pins、
code pins、coverage/status/lambda/metrics/checks；results 保存 source C
binding、每 fold D/R、common moments、每 CF nuisance、source residual rows
（含所有 used `u/d/weights/λ/b/A/G`）、target raw/Z predictions/losses/
17 paired values。Pre-review audit 补齐 nested inner-CV replay：每个
validation split 保存 training source IDs/record map、common μσ、training
crossfit nuisance + actual residual rows、validation nuisance
（μ/B_raw/B/W/V/q/IDs）与 validation prefix/G/d/target/weights；462 splits
（smoke 142）只存一次，`cv_S`/`cv_R` 共享 `source.inner_audit`，不按 λ
复制。修正前四 JSON+源码已 byte-exact 存档于
`superseded/card2_inner_audit_contract/`（provenance
`fc09ab62…ffb`）；修正后 23 synthetic tests、smoke/full exit 0，mask/λ/
predictions/losses/means 对旧版最大差均为 0，仅 result hash 因 audit 字段
变化（smoke `8dd6e9a8…e1e5`，full `6045fe13…ad57`）。现行 suite 为 23；
清理前曾有 24（含一个 wiring-only 审计测试），已删除，不构成科学证据。
Card 1 的旧 positive/negative 与 C3 O negative 结果保持原报告，不被本轮
改写或抹除。

## 12. Technical review 2 closure

实际 comparator（Good 初版，ToyoshimaOperatorExecution/Fast 机械执行与字段
映射）在 post-audit canonical 上 exit 0，comparison status
`PASS_TECHNICAL_COMPARISON_ONLY`：provenance 0 failures；full 448,182
numeric / 195,295 exact / 0 failures，max abs `2.90825141746609e−11`，
worst path `full.animal=20|AN=0|neuron=ASEL.cv_S.animal_losses.2[0.0001]`；
smoke 145,924 / 63,401 / 0，max abs `7.176481631177012e−13`；63 G outer、
126 S/R fits、5,544 CV cells、757 source rows、100 target rows；smoke
18/36/1,704/238/29。

`review/card2_review.json` 为 `PASS_TECHNICAL_REVIEW_ONLY`；角色记录为：
独立 reference 与 comparator 初版作者 Good；最终机械运行/字段映射
ToyoshimaOperatorExecution (Fast)；最终源码、科学 claim 与数值审阅 Parent。
未声称 Good 运行了它未运行的 comparator，也没有 global scientific PASS。
临时 review ownership handoff 仅限最终机械比较与字段映射，不改变科学结论。

## 13. 闭环与下一步

Card 1 保留末段相对 `M_E`/`M_L` 的动物等权平均预测效用，但相对
persistence 的早期优势未保持，且末段风险高于 `T_L`；因此不把 `T_E` 当作
无需时段校准的通用算子。Card 2 保留 `R−S` 的组均值优势（R 在该预定比较
上优于 S），但 `R−G` 与 `S−G` 均为正，R/S 均不胜 G；保留 G 作为观测/
背景估计的工作基线，暂不加入自由残差项。

后续只建议固定同一 G 结构，用 source early-only 估计再作 held-animal
relative-final 评估；本轮未执行该检验，G 的全时段 source 结果不能替代
这一 early-only 迁移检验。旧 scalar-H positive 与 C3 O negative 结果继续
按原报告保留，不跨卡比较绝对 MSE，不增加控制律或真实噪声机制 claim。
