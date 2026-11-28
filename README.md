# SMARTEOLE 双风机尾流功率校正

以标定后的 FLORIS 为基线，利用同期上游 SMV6 功率观测估计下游 SMV5 的**同一分钟有功功率**。固定留出集含 1,215 个共同分钟，覆盖六个有效日。九种上游实测校正均降低 MAE，U2 将 MAE 从 **162.91 kW 降至 124.33 kW**，减少 **38.58 kW（23.68%）**。结果适用于已筛选的常规控制工况和这对机组。见[实验报告](outputs/upstream-v2/experiment_report.md)、[正式评分表](outputs/upstream-v2/test/main_scores.csv)和[结果图](outputs/upstream-v2/figures/figure_03_holdout.pdf)。

## 目录

| 路径 | 内容 |
|---|---|
| [src/](src/) | 数据筛选、FLORIS、原版训练与评分，及发布版推理和核验入口 |
| [models/](models/README.md) | 三套模型的 Python 架构、权重及转换参数 |
| [configs/](configs/) | 实验口径和 FLORIS 4.6.6 GCH 模板 |
| [outputs/run-001/](outputs/run-001/) | 原版冻结清单、标定配置及验证和留出预测 |
| [outputs/upstream-v2/](outputs/upstream-v2/) | 新版完整冻结工件、开发折、正式评分、九张图和图表数据 |
| [outputs/diagnostics/](outputs/diagnostics/) | 原版失败诊断与对账记录。两次加宽试验位于同级结果目录 |
| [examples/](examples/) · [tests/](tests/) | 真实风况示例及原实验单元测试 |
| [docs/](docs/reproduction.md) · [release_manifest.json](release_manifest.json) | 数据来源、复算说明和发布文件 SHA-256 |

## 快速运行

在仓库根目录使用 Windows PowerShell。先安装 Python 3.12。原环境使用 FLORIS 4.6.6 和 CPU PyTorch，完整版本见 [requirements-lock.txt](requirements-lock.txt)。

~~~powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
& $python -m pip check
& $python -m src.verify_release --full
& $python -m pytest -q
& $python -m src.predict --variant upstream-v2 --minutes examples/minutes.csv --targets examples/targets.csv --output local/upstream-v2.csv
~~~

可用模型版本为 upstream-v2、original 和 widened。输出包含 SMV5 的 FLORIS 功率、模型估计及两者之差，单位均为 kW。模型与随机种子逐行保存。数据字段、时间窗口、上游缺测处理和复核范围见[推理与复核说明](docs/reproduction.md)。

仅检查文件哈希时，直接用 Python 3.12 执行 `python -m src.verify_release`，无需安装科学计算依赖。

## 数据与引用

现场数据由 ENGIE Green 在法国国家项目 SMARTEOLE 中采集，项目资助编号为 ANR-14-CE05-0034。公开数据的原始 ZIP、许可和引用信息见 [Duc 与 Simley 的 Zenodo 发布记录](https://doi.org/10.5281/zenodo.7342466)。现场试验描述见 [Simley 等（2021）](https://doi.org/10.5194/wes-6-1427-2021)。本仓库公开了选定的实验衍生量和示例。数据与 FLORIS 第三方声明见 [NOTICE.md](NOTICE.md)。
