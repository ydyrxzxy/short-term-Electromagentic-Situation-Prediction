# 第三题实现状态与运行说明

> 状态日期：2026-12-20
>
> 本文件记录第三题从“方案设计”进入“代码实现”后的真实现状。当前**已完成代码闭环、通用提交包和合成数据验证**，但**尚未接入官方数据、尚未得到官方口径成绩、尚未适配最终提交模板**。

## 1. 当前结论

- 已保留并冻结 `baseline/`，新实现与 legacy baseline 隔离；
- 已实现统一输入适配层、三任务回退引擎、三任务轻量学习残差模型、验证集门控、统一推理服务、本地评分器和通用提交包导出；
- 已用合成数据跑通“生成 → 训练 → 预测 → 评分 → 提交包导出”全流程；
- 当前 28 项单元测试全部通过；
- 训练前固定 NumPy/PyTorch 随机种子，smoke 的模型损失和门控结果可复现；
- 已实现按时间顺序的训练/验证切分、轨迹恒加速度基元与零间隔限速修复；
- 仍需在 202 GB 官方数据上传后做真实训练、调参、官方口径复评和提交模板适配；
- 本文件中的合成评分只能说明链路正确，**不能作为竞赛成绩或“高于指标”的证据**。

## 2. 代码地图

入口与公共层：

| 路径 | 作用 |
|---|---|
| `src/ctp3/cli.py` | `predict` / `train` / `score` 命令行入口 |
| `src/ctp3/service.py` | 统一推理编排、模型门控、输出文件生成 |
| `src/ctp3/config.py` | 默认配置合并与读取 |
| `src/ctp3/schema.py` | Canonical 数据模型、网格、目标格和单位定义 |
| `src/ctp3/timeutil.py` | 时区解析、UTC 输出、时间桶处理 |
| `src/ctp3/io.py` | JSON/CSV/表格读取与路径工具 |
| `src/ctp3/calibration.py` | dBm/dBV/m 场强标定与单位换算 |
| `src/ctp3/scoring.py` | 场强、占用度、轨迹三任务本地评分器 |
| `src/ctp3/submission.py` | 通用提交包导出、时区转换、校验和与单位/校准门禁 |

输入适配：

| 路径 | 作用 |
|---|---|
| `src/ctp3/adapters/legacy_csv.py` | 读取旧版 `field_*.csv`、`occupancy_*.csv`、`track_*.csv` |
| `src/ctp3/adapters/official.py` | 读取带 `manifest.json` 的官方/交接包（CSV/JSON 表格） |
| `src/ctp3/adapters/_parse.py` | 列名别名、单位、时间戳、布尔值和百分数解析 |

三任务引擎：

| 路径 | 作用 |
|---|---|
| `src/ctp3/engines/field.py` | 场强锚点、趋势、空间先验、学习残差和绝对单位输出 |
| `src/ctp3/engines/occupancy.py` | 逐源占用度 EWMA/趋势、稀疏频段回退、学习残差 |
| `src/ctp3/engines/track.py` | IMM 五运动基元、学习 GRU 轨迹残差 |
| `src/ctp3/models.py` | TemporalResidualNet、TrackSequenceNet、checkpoint 存取 |
| `src/ctp3/training.py` | 三任务训练、masked Huber/Gaussian NLL、验证门控 |

脚本与测试：

- `scripts/make_synthetic.py`：生成可复现的合成场强、占用度、轨迹和真值；
- `scripts/smoke_pipeline.py`：一条命令跑完整训练/推理/评分闭环；
- `tests/test_scoring.py`：评分公式、阈值、线性衰减和边界测试；
- `tests/test_adapters.py`：带 manifest 的官方/交接包适配器测试；
- `tests/test_service.py`：输出契约、manifest、目标格、单位拒绝、目录覆盖保护；
- `tests/test_models.py`：模型形状、门控和 checkpoint roundtrip；
- `tests/test_training.py`：三任务训练、门控元数据、禁用模型的服务行为；
- `tests/test_submission.py`：提交文件、单位换算、时区、非 dBV/m/未校准输入拒绝。

## 3. 数据流与接口

```text
官方/交接数据或 legacy history
        ↓
load_dataset() -> CanonicalDataset
        ↓
FieldEngine / OccupancyEngine / TrackEngine
        ↓
run_predict()
        ↓
predictions.json
场强预测.csv
占用度预测.csv
轨迹预测.csv
manifest.json
diagnostics.json
        ↓
score() 或 export_submission()
        ↓
submission/：field_strength.csv, occupancy.csv, trajectory.csv,
             submission.json, submission_manifest.json
```

`predictions.json` 保留原兼容字段：`schema_version`、`field`、`occupancy`、`track`、`method`；新增 `engine_version`、`warnings`、`fallback_used` 等增量字段。CSV 表头不变：

```text
场强预测.csv:   snapshot_utc,east_m,north_m,p10,p50,p90,basis
占用度预测.csv: t_utc,source,pct,p10,p90,basis
轨迹预测.csv:   trajectory_id,t_utc,east_m,north_m,conf,basis
```

输出目录必须事先不存在，避免覆盖旧结果；退出码约定：3 为输入/时间/文件契约错误，4 为模型/运行环境错误，2 为命令行参数或常规校验错误。

## 4. 运行命令

在 `D:\电磁态势预测` 根目录、已设置 `PYTHONPATH` 的情况下：

```powershell
$env:PYTHONPATH = "D:\电磁态势预测\src"
$env:PYTHONUTF8 = "1"

# 完整合成闭环（训练三个轻量模型并评分）
& "D:\python3\python.exe" scripts\smoke_pipeline.py --root data\smoke_pipeline --fresh

# 单元测试
& "D:\python3\python.exe" -m unittest discover -s tests -v

# 单次预测
& "D:\python3\python.exe" -m ctp3.cli predict `
  --history data\smoke_pipeline\history `
  --output data\manual_run `
  --config data\smoke_pipeline\config.json `
  --submission data\manual_submission `
  --evaluation-id manual-001

# 从已有 predictions.json 重新导出通用提交包
& "D:\python3\python.exe" -m ctp3.cli export `
  --predictions data\manual_run\predictions.json `
  --manifest data\manual_run\manifest.json `
  --diagnostics data\manual_run\diagnostics.json `
  --config data\smoke_pipeline\config.json `
  --output data\manual_submission `
  --evaluation-id manual-001

# 本地评分（注意传入 predictions.json，不是单个 CSV）
& "D:\python3\python.exe" -m ctp3.cli score `
  --task field `
  --predictions data\manual_run\predictions.json `
  --truth data\smoke_pipeline\history\truth.json
```

单独训练：

```powershell
& "D:\python3\python.exe" -m ctp3.cli train `
  --task field `
  --history data\smoke_pipeline\history `
  --output models\field.pt
```

配置中的 `field.model_path`、`occupancy.model_path`、`track.model_path` 必须是文件绝对路径或相对于当前工作目录的路径；配置了路径但文件不存在时，服务以退出码 4 失败。配置为空时不加载模型，走回退路径。

## 5. 合成验证结果

最近一次 `scripts/smoke_pipeline.py --fresh` 的结果：

| 任务 | 验证门控 | 合成本地评分 |
|---|---|---|
| 场强 | 模型 0.395067 < 持久化 0.428034，启用 | 10 / 10 |
| 占用度 | 模型 0.997780 > 持久化 0.985513，禁用并回退 | 5 / 5 |
| 轨迹 | 模型 4.513175 > 常速度 0.013343，禁用并回退 | 约 4.9979 / 5 |

这里的“评分”来自 `src/ctp3/scoring.py` 对合成真值的本地计算；轨迹约 4.998 分来自回退的恒加速度基元，不代表模型本身好；阈值和公式按白皮书可判定部分实现，但白皮书自身存在若干歧义（见 `docs/01_task_and_scoring.md`），最终以组委会模板和官方评分平台为准。每次 smoke 还会生成 `submission/` 目录，见 `docs/11_submission_adapter.md`。

## 6. 模型和回退策略

- 没有配置权重或权重被门控禁用时，场强走锚点 + 多源几何/IDW 回退，占用度走逐源历史统计回退，轨迹走 IMM 五运动基元；
- 模型不是无条件替换：训练脚本在按时间顺序切出的 held-out 验证集上计算 Huber 点损失；场强/占用度与 persistence 比较，轨迹与常速度外推比较，只有模型更优才在 checkpoint metadata 中标记 `model_gate.enabled=true`；
- 服务加载 checkpoint 时会再次检查门控；被禁用的模型不会静默参与预测，并写入 `warnings` 和 `disabled_models`；
- 门控只解决“是否比简单 anchor 好”，不等于官方得分一定高；最终选择仍需用官方口径评分；
- 当前实现尚未引入 LightGBM、CatBoost、sklearn 等依赖，训练/推理基于 NumPy、PyTorch 和 SciPy。

## 7. 尚未完成与已知限制

1. **官方数据未上传**：当前没有任何真实竞赛数据、官方训练集/验证集/测试集或官方真值；
2. **场强单位**：官方场强要求 `dBV/m`；没有校准数据时不能声称完成绝对标定，`--require-calibrated` 会拒绝无校准的官方场强输出；
3. **5 个评分网格**：当前目标格由配置或 manifest 提供，尚未拿到组委会最终坐标和网格 ID；
4. **占用度**：模型是逐源时间序列模型，但源—信道关联和 `S` 个未知源名单仍依赖输入数据；没有这些字段时只能回退到按现有 `source_id` 的统计；
5. **轨迹**：当前轨迹模型面向 2D 坐标和 5 秒采样；`up_m` 只保留在 schema 中，尚未进入 3D 运动模型；预测窗口默认 5 分钟、采样 5 秒；
6. **官方提交模板**：已生成通用 `generic` 提交包，但不代表组委会最终要求的文件名、列顺序、单位、5 网格取舍或压缩包结构；官方模板确认后只需扩展 `submission.py`；
7. **B/S 集成**：尚未把新 `ctp3` 服务接回原 B/S 的 `app/adapters.py`；
8. **算力**：当前 PyTorch 为 CPU 版本，RTX 4060 8 GB 尚未装配 CUDA；真实训练前需确认 GPU 环境和数据盘容量；
9. **数据适配**：`OfficialAdapter` 当前面向 `manifest.json + CSV/JSON` 的交接包；IQ、WAV、SHR、SQL 等原始格式需要后续 `iq_spectrum`/专用解码适配器，不能假设已经接入；
10. **提交口径**：通用导出器当前按 5 个目标格、逐分钟场强、源级占用度和 5 秒轨迹输出；官方若要求 5 分钟聚合、信道级占用度或不同 `L_pred`，需在提交适配层调整。

## 8. 下一步实现顺序

1. 上传 202 GB 数据后，先做数据清单、时间基准、轮次隔离和官方真值对齐；
2. 用官方数据重训三任务模型，保存数据版本、种子、训练日志和官方口径评测；
3. 获取 5 个网格、`S`、`L_pred` 和提交模板后，补齐正式提交适配器；
4. 对场强做 dBV/m 标定验证，对占用度做逐源关联验证，对轨迹做 2D/3D 与时间戳一致性验证；
5. 将新服务接入 B/S，并在提交前执行完整契约测试和计时演练。
