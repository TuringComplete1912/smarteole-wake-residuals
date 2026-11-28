# 推理输入与结果复核

## 输入契约

在本仓库根目录调用 `python -m src.predict`。`--minutes` 是已完成质量筛选的分钟输入，`--targets` 给出需要估计的分钟。两表用同一时标，时间戳唯一且精确到整分钟，格式为 `YYYY-MM-DD HH:MM:SS`。字段单位与实验一致。

| 文件 | 字段 | 定义 |
|---|---|---|
| minutes | timestamp | 发布数据时标的分钟键 |
| minutes | wind_speed_ms | 四台参考机组的平均来流风速，m/s |
| minutes | wind_from_deg | 同四台机组气象风向的圆周平均，角度属于 [0, 360) |
| minutes | yaw_offset_deg | SMV6 机舱方位减气象来向，顺时针为正，绕回 [-180, 180) |
| minutes | observed_upstream_kw | 可选，SMV6 同期实测有功功率，kW。缺失、非有限或负值触发新版回退至 FLORIS |
| targets | timestamp | 待估计 SMV5 的分钟键。应提供同日从 t−8 至 t−1 连续八分钟的风况 |
| targets | split | 可选，随结果传播的分组标签，默认 inference |

目标分钟限定在 [4,13) m/s、[195,241)°。同日历史可跨这些风况范围。来流三通道按「风速、相对 207.34041° 的来向、SMV6 相对偏航」传入原模型，历史按最早到最近排列。当前与历史应预先按实验规则去除限功率和控制切换分钟。`src/data.py` 与 [experiment.yaml](../configs/experiment.yaml) 记录生成规则。接口接受上述字段，SMV5 实测仅用于离线评价。

FLORIS 按 SMV6、SMV5 的顺序重算有尾流与无尾流功率，输出由 W 转为 kW。新版计算 SMV6 实测减 FLORIS SMV6 功率，再按各组既定规则读出校正量。输出 `correction_kw` 等于模型估计减 SMV5 FLORIS 功率，对直接估计组 D1–D3 表示估计与基线的差值。结果沿用未经裁剪的实验口径。

本仓库的 Joblib 文件使用 Python pickle 序列化。只加载来自可信仓库且通过发布哈希核验的文件。PyTorch checkpoint 以 CPU 模式和 `weights_only=True` 加载。

## 结果复核

`python -m src.verify_release` 校验发布清单、最终版全部冻结输入及正式评分文件，同时将已发布的原版权重映射到原冻结路径逐字节对比。`--full` 另执行以下检查。

- CPU 运行两代模型和两组加宽模型，对照冻结的原验证或留出预测。随附示例包含 92 条原始公开数据衍生的风况记录，支持 15 个估计分钟。三条上游读数无效的留出分钟用于核验回退。推理比较容差为 0.001 kW。
- 从正式逐分钟明细确认每个留出键有 18 条模型和种子序列。独立重算十组的 MAE、RMSE、偏差、能量误差以及相对 F 的改善。神经组先逐种子评分，再平均指标。
- `python -m pytest -q` 运行原实验的筛选、物理、训练、评分和上游方案测试。pytest 配置使用仓库内临时目录，供原版路径隔离测试使用。

原版和最终版的冻结清单均按字节保留。原版清单中有些历史路径指向工作站环境、课程材料记录或本地数据缓存，具体路径列于 [release_manifest.json](../release_manifest.json)。发布版支持从固定参数运行推理及重新汇总正式测试成绩。原实验训练与冻结代码随仓库保留，其历史训练流程依赖独立的实验工作区和已归档数据。

## 官方数据与图表

完整原始档案可从 [Zenodo 数据发布页](https://zenodo.org/records/7342466) 获取，文件名为 `SMARTEOLE-WFC-open-dataset.zip`。若单独准备本地实验区，实验配置引用的相对路径为 `data/raw/SMARTEOLE-WFC-open-dataset.zip`。

| 校验 | 值 |
|---|---|
| 字节 | 150226596 |
| MD5 | ffecd4b8cfe3ef3c744a5e0ff4a981c2 |
| SHA-256 | c3c309b198c815b14f160b502a5f1d0d6b74a5414852ff737f6f7e13834eed9a |

[最终图件索引](../outputs/upstream-v2/figures/README.md)包含 PDF、PNG、说明和底层数据。FLORIS 烟测与标定记录见 [smoke_checks.json](../outputs/run-001/physics/smoke_checks.json) 和 [calibration.json](../outputs/run-001/physics/calibration.json)。
