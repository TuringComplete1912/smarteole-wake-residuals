# 模型与权重

模型估计同一分钟的 SMV5 功率。F 使用两台 Senvion MM82 的 [FLORIS 标定配置](../outputs/run-001/physics/floris_calibrated.yaml)。除直接估计组 D1–D3，其余学习模型训练或构造的都是加回 F 的有符号校正量。下游真残差定义为 SMV5 实测减 FLORIS。

## 最终版：上游实测校正

| 模型 | 计算方式 | 神经参数量 |
|---|---|---:|
| G0 / G1 | 全局 / 角带受限增益 | — |
| G2 / G3 | Ridge / 直方图 GBDT 学习受限增益 | — |
| G4 | 当前工况 MLP | 17,537 |
| G5 | 历史编码后拼接当前工况的 MLP | 28,865 |
| G6 | 全连接历史分支与当前分支组成的 DeepONet | 114,305 |
| G7 | 以一维 U-Net 替换 G6 的历史分支 | 45,601 |
| U2 | 直方图 GBDT 直接学习下游残差 | — |

架构见 [upstream_networks.py](upstream_networks.py)，模型尺度、残差、增益和推理规则见 [upstream_v2.py](upstream_v2.py)。G0–G3 与 U2 保存为 `<组>_upstream_v2.joblib`。G4–G7 按种子 17、42、2026 保存 12 个 `<组>_upstream_v2_<种子>.pt`。同目录的 `upstream_v2_transform.joblib` 保存标准化与先验增益，G4–G7 推理时需要同时加载。上游读数无效时九组均回退 F。

## 原版：直接估计与残差对照

| 模型 | 计算方式 | 神经参数量 |
|---|---|---:|
| D1 / R1 | 当前三维输入，Ridge | — |
| D2 / R2 | 当前三维输入，直方图 GBDT | — |
| D3 / R3 | 当前三维输入，MLP | 各 2,017 |
| H1 | 历史编码后拼接当前工况 | 2,001 |
| H2 | 历史 MLP 分支和当前分支 | 1,985 |
| H3 | 一维 U-Net 历史分支和当前分支 | 1,993 |

网络由 [src/models.py](../src/models.py) 定义。D、R 组的当前输入依次为风速、相对来向、SMV6 偏航。H 组另读过去八个连续分钟的同三通道，输入形状为 `(批量, 8, 3)`。15 个神经 checkpoint 和 4 个经典回归文件按 `<组>_<种子>` 命名，经典回归的种子字段为 0。模型输出乘 2,050 恢复 kW。R 和 H 组再加回对应分钟的 F。标准化参数保存在 [standardization.json](standardization.json)。

## 两组加宽诊断

[R3_w128](mlp_128.py) 是 17,153 参数的当前工况 MLP，[H2_114k](deeponet_114k.py) 是 113,921 参数的历史 DeepONet。两组各保留三个种子的验证最优权重，共 6 个 `.pt`，共用原版标准化。两组验证结果见 [MLP](../outputs/large-mlp-128/validation_summary.csv) 与 [DeepONet](../outputs/deeponet-114k/validation_summary.csv)。

发布版共含 42 个学习模型文件、1 个 Joblib 转换工件以及上述 JSON 标准化参数和 FLORIS YAML。命令与输入格式见[推理与复核说明](../docs/reproduction.md)。
