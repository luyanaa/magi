# MAGI-HG｜Z-map 斑马鱼图谱桥

独立复核 Légaré 等在 Borealis 发布的 22 条鱼与 mapZebrain 1.0 区域接口。先冻结 [协议](../results/magi_hg/zmap_v1_protocol.json)，再读荧光或运行评分；不接入 Palieri、ZAPBench、Blind-6 或硬件。[^data][^paper]

## 复核口径

1. 从发布坐标复算脑区成员关系；横轴镜像用坐标和图谱核对，不能用功能分数反选。左右分箱核验不等于独立解剖定向或重新运行 ANTs。
2. 只用训练前缀建立双侧区域的全局状态和区域私有状态。逐鱼留出，训练载荷只在固定脑区对齐；不同脑区和独立 ROI 探针评分。与身份映射及前后位置分层错配比较。自发与暗闪时段分开，不输入未来已知刺激或行为。
3. 另以固定持续性点预测比较本地、各向同性群体和无需区域配对的群体时间协方差。脑区对齐、点预测转移、协方差转移分别裁决。

[^data]: Légaré、Desrosiers 与 De Koninck，Borealis 数据发布 1.1：[10.5683/SP3/IIVGOB](https://doi.org/10.5683/SP3/IIVGOB)，CC BY 4.0，见发行 README。
[^paper]: Légaré 等（2025），*Structural and genetic determinants of zebrafish functional brain networks*：[10.1126/sciadv.adv7576](https://doi.org/10.1126/sciadv.adv7576)，见 brain atlas registration 与 visual stimulation。
