# MAGI-HG ETGI v1 实验启动计划
状态：待实现及冻结；非正式 score。基线 7f3d0b4c4c2f218d54f75bbbae8759eb5794a372。
保留 AMEI P1-FREEGEN=false、P1 HOLD、全部历史 SHA/FAIL；scored=false, promotion=none, real_panel_joint_fit_authorized=false, real_panel_joint_fit_executed=false。HNU1、高维非线性、真实联合漂移继续 HOLD。六鼠同历史 cohort，不是独立复制。
## A 传递审计
72 probes，lag 1,2,4,8,16,32。解析 alpha=Var(lambda)/Var(Y)，rho_Y=alpha*rho_lambda，NB Var(Y)=(1+1/r)Var(lambda)+mu+mu²/r。标准 softplus 上界用 Vmax=dt² c Pinf c^T，alpha<=Vmax/((1+1/r)Vmax+mu+mu²/r)。零方差相关记为未定义，不伪造零。对比训练与评估，block bootstrap 不确定性；不宣称排除有限样本噪声。
## B matched clamp
复现 STCA T2/T4 逐格匹配，分别扫描 r=max(rhat,rmin) 与固定 r=rmin，rmin=.001,.01,.05,.1,.5,1,2,5,10,100，Poisson 极限单列。报告 clamp 命中率、同均值误差、NLL、PIT、tail、解析 covariance、lag。条件逐格参数不可作为生成模型。训练选择，测试只报告。
## C 发射候选
Exp、Softplus、gain-softplus a*softplus(x)、Exp-linear g_tau(x)=exp(x) if x<=tau else exp(tau)*(1+x-tau)。Poisson/NB factorial。固定 A/Q/C 时训练 b/a/tau/r；随后允许 C 重拟合。tau 候选 -2,0,2,4；gain .25,1,4,16。固定尺度或 gauge 约束，报告 profile likelihood，避免 a/C/b 冗余。解析一维/二维矩，独立积分及 PMF/CDF/PIT 一致性；J3 增加目标加权 ESS、相对 SE，不以宽 CI 作为高精度证据。
## D 合成研究准入
d=1,2,4，每种发射真值至少5独立种子，多个计数率/投影方差/dispersion；检查多尺度方向 FD、mode 收敛、外层 KKT、恢复 gauge-invariant moments 和预测分布；不能以迭代耗尽作收敛。预先冻结数值容差及种子。先通过数值正确性才进入 E。
## E/F 研究性拟合
E 固定 A/Q，重新拟合 C/b/r 及发射参数；F 仅在 D 数值门和 E 收敛门通过后研究性联合拟合 A/Q/C/b/r（单动物共享潜态模型，非真实联合漂移）。相同初始化预算、训练目标、记录失败；原 exp 基线同优化器重拟合。训练 0:440 内部时间切分 0:330/330:440，选择后可重拟合 0:440；440:720 只报告。历史六鼠测试已反复使用，仅开发评价，不称独立确认。
## G 评价
边际 NLL、tail、未裁剪 PIT、解析条件/总体/累计 covariance、lag 1..32、平稳及 train-end freegen 分开；报告每动物与每 probe，独立种子和 MC CI。保留 AMEI 阈值作历史对照，另行预注册新科学门，不因观察测试结果改阈值。区分 Gate A 研究性拟合、B 候选评价、C 晋升；本轮无晋升。未通过则停止下游并归档。
## 交付
新 etgi_v1_protocol.json、独立模块、score/validation JSON、中文结果报告；冻结设计/代码/输入 SHA、完整命令、运行时间、随机种子、所有失败与非有限数值记录。先实现 A/B/C，再 D/E，F/G 条件执行。此文仅启动计划，未执行计算，正式协议须在运行前冻结。