# 数据管线说明（2026-12-13 核对后更正）

`labelgen.py` 是生成已交付 S0 数据集（`../dataset/`，8496 条样本）的
一次性脚本，**不是通用 CLI**：路径写死在
`~/workspace/.scratch-beadnet/data`（需含 `mard.csv`、`twemoji-master/`、
`toonout/`），直接运行会覆盖 `../dataset/`。早期草稿里写的
`--images/--palette` 参数、三教师共识、黑/白封边、形状遮罩均未实现，
不要按旧说明调用。

实际教师管线（单算法）：掩码加权格内平均色 → CIE76 Lab 最近可用色；
随机网格 29/32/50/52/58/64、随机档位（近似子集）、随机禁色 0–5、
去背景/满格两模式、maxColors 贪心合并、边缘格权重 ×8；
按 source_id 分 train/val（7652/844），ToonOut 翻转样本同 split。
色板向量 lab(L/100,a/128,b/128)+rgb(/255)+attrs4 = 10 维，
cond 10 维定义见 `../dataset/README.md`。

主训练扩数据前需要新写通用版管线（多教师、封边、形状、非方形网格），
并逐个确认新数据源授权。S0 直接用已交付数据集跑，见
`../../beadnet-v2-s0-run-guide.md`。
