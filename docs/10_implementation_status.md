# 第三题实现状态与运行说明

> 状态日期：2026-12-21
>
> 本文件记录第三题从“方案设计”进入“代码实现”后的真实现状。当前**已完成真实数据首轮闭环、官方 7-JSON 输入/输出适配、官方口径本地评分器、轨迹自适应 AR 增强，以及竞赛总软件 `t3.predict` / `t3.predict_official` 接口接入**；但**尚未拿到隐藏真值/官方反馈、场强绝对校准、逐源占用度标签和最终平台验签结果**，不能把本地参考分当作官方成绩。

## 1. 当前结论

- 已保留并冻结 `baseline/`，新实现与 legacy baseline 隔离；
- 已实现统一输入适配层、三任务回退引擎、三任务轻量学习残差模型、验证集门控、统一推理服务、本地评分器和通用/官方提交包导出；
- 已用合成数据跑通“生成 → 训练 → 预测 → 评分 → 提交包导出”全流程；
- 已用 `F:\随州电磁态势实验数据` 完成真实首轮：场强 83,006 行、占用度 1,485 行、轨迹 8,953 行；三个模型重训、验证与真实时点预测均已完成（详见 `docs/12_real_data_run_report.md`）；
- 当前 41 项单元测试全部通过；训练前固定 NumPy/PyTorch 随机种子，smoke 的模型损失和门控结果可复现；
- 已实现按时间顺序的训练/验证切分、轨迹恒加速度基元与零间隔限速修复、轨迹长回看 GRU 配置和自适应 AR 分支；
- 已适配官方 7-JSON 的 `field.json`/`occupancy.json`/`track.json` 输入和 `pred_field.json`/`pred_occupancy.json`/`pred_track.json` 输出，并实现白皮书阈值的本地评分器；
- 已在 `E:\竞赛软件` 中接入 `t3.predict` 与 `t3.predict_official`，两者通过 Python 子进程调用 `engine/launch.py`，服务端 API 验证通过（UI 按钮尚未做浏览器人工点击确认）；
- 仍需获取隐藏预测真值/官方评分反馈，在真实 5 网格上做场强绝对校准，补充逐源占用度标签，并完成最终平台提交验签；
- 本文件中的合成评分、真实内部验证分和样例参考分只能说明链路与指标趋势，**不能作为竞赛成绩或“高于指标”的证据**。

## 2. 代码地图

入口与公共层：

| 路径 | 作用 |
|---|---|
| `src/ctp3/cli.py` | `predict` / `train` / `score` / `export` / `score-official` 命令行入口 |
| `src/ctp3/service.py` | 统一推理编排、模型门控、输出文件生成、官方 JSON 自动导出 |
| `src/ctp3/config.py` | 默认配置合并与读取 |
| `src/ctp3/schema.py` | Canonical 数据模型、网格、目标格和单位定义 |
| `src/ctp3/timeutil.py` | 时区解析、UTC 输出、时间桶处理 |
| `src/ctp3/io.py` | JSON/CSV/表格读取与路径工具 |
| `src/ctp3/calibration.py` | dBm/dBV/m 场强标定与单位换算 |
| `src/ctp3/scoring.py` | 场强、占用度、轨迹三任务内部格式评分器 |
| `src/ctp3/official_scoring.py` | 官方 `pred_*.json` 口径本地评分器（白皮书阈值） |
| `src/ctp3/submission.py` | 通用/官方提交包导出、时区转换、校验和与单位/校准门禁 |
| `engine/launch.py` | 竞赛软件调用的第三题启动器，写 `运行摘要.json` |

输入适配：

| 路径 | 作用 |
|---|---|
| `src/ctp3/adapters/legacy_csv.py` | 读取旧版 `field_*.csv`、`occupancy_*.csv`、`track_*.csv` |
| `src/ctp3/adapters/official.py` | 读取带 `manifest.json` 的官方/交接包（CSV/JSON 表格） |
| `src/ctp3/adapters/official_json.py` | 读取无 manifest 的官方案例 JSON（`field.json`/`occupancy.json`/`track.json`） |
| `src/ctp3/adapters/_parse.py` | 列名别名、单位、时间戳、布尔值和百分数解析 |

三任务引擎：

| 路径 | 作用 |
|---|---|
| `src/ctp3/engines/field.py` | 场强锚点、趋势、空间先验、学习残差和绝对单位输出 |
| `src/ctp3/engines/occupancy.py` | 逐源占用度 EWMA/趋势、稀疏频段回退、学习残差 |
| `src/ctp3/engines/track.py` | 自适应 AR、学习 GRU 轨迹残差、IMM 五运动基元回退 |
| `src/ctp3/models.py` | TemporalResidualNet、TrackSequenceNet、checkpoint 存取 |
| `src/ctp3/training.py` | 三任务训练、masked Huber/Gaussian NLL、验证门控 |

脚本与测试：

- `scripts/make_synthetic.py`：生成可复现的合成场强、占用度、轨迹和真值；
- `scripts/smoke_pipeline.py`：一条命令跑完整训练/推理/评分闭环；
- `scripts/build_real_history.py`：从随州原始缓存/源4记录构建 `data/history_real`；
- `scripts/evaluate_real_models.py`：真实数据按时间切分的模型/基线评测；
- `tests/test_scoring.py`：评分公式、阈值、线性衰减和边界测试；
- `tests/test_adapters.py`：带 manifest 的官方/交接包、官方 JSON 案例、`dBμV` 未校准单位测试；
- `tests/test_service.py`：输出契约、manifest、目标格、单位拒绝、目录覆盖保护、过期轨迹过滤；
- `tests/test_models.py`：模型形状、门控和 checkpoint roundtrip；
- `tests/test_training.py`：三任务训练、门控元数据、禁用模型的服务行为；
- `tests/test_submission.py`：通用提交文件、单位换算、时区、非 dBV/m/未校准输入拒绝；官方 JSON 导出测试；
- `tests/test_official_scoring.py`：官方格式场强/占用度/轨迹阈值评分、文件读取、时间窗口与轨迹匹配。

## 3. 数据流与接口

```text
官方 JSON 案例、带 manifest 的交接包或 legacy history
        ↓
load_dataset() -> CanonicalDataset
        ↓
FieldEngine / OccupancyEngine / TrackEngine（含自适应 AR）
        ↓
run_predict()
        ↓
predictions.json + manifest.json + diagnostics.json + 中文 CSV
        ↓
├─ score-official -> 官方阈值本地评分
├─ export_submission generic -> field_strength.csv / occupancy.csv / trajectory.csv
└─ export_submission official -> official/pred_field.json / pred_occupancy.json / pred_track.json
        ↓
engine/launch.py -> 运行摘要.json / 竞赛总软件 t3.predict(_official)
```

`predictions.json` 保留原兼容字段：`schema_version`、`field`、`occupancy`、`track`、`method`；新增 `engine_version`、`warnings`、`fallback_used` 等增量字段。CSV 表头不变：

```text
场强预测.csv:   snapshot_utc,east_m,north_m,p10,p50,p90,basis
占用度预测.csv: t_utc,source,pct,p10,p90,basis
轨迹预测.csv:   trajectory_id,t_utc,east_m,north_m,conf,basis
```

输出目录必须事先不存在，避免覆盖旧结果；退出码约定：3 为输入/时间/文件契约错误，4 为模型/运行环境错误，2 为命令行参数或常规校验错误。

## 4. 运行命令

在 `E:\短时电磁预测` 根目录、已设置 `PYTHONPATH` 的情况下：

```powershell
$env:PYTHONPATH = "E:\短时电磁预测\src;E:\短时电磁预测\.deps"
$env:PYTHONUTF8 = "1"

# 完整合成闭环（训练三个轻量模型并评分）
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" scripts\smoke_pipeline.py --root data\smoke_pipeline --fresh

# 单元测试（torch/scipy 来自仓库 .deps）
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m unittest discover -s tests -v

# 官方案例 JSON 预测（自动导出 official/pred_*.json）
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli predict `
  --history review_inputs\案例_zip\案例 `
  --output outputs\official_sample `
  --config configs\official_pipeline.json

# 官方口径本地评分（样例 pred_* 只作参考真值）
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli score-official `
  --predictions outputs\official_sample\official `
  --truth review_inputs\案例_zip\案例 `
  --output outputs\official_sample\score.json

# 单次预测
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli predict `
  --history data\smoke_pipeline\history `
  --output data\manual_run `
  --config data\smoke_pipeline\config.json `
  --submission data\manual_submission `
  --evaluation-id manual-001

# 从已有 predictions.json 重新导出通用提交包
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli export `
  --predictions data\manual_run\predictions.json `
  --manifest data\manual_run\manifest.json `
  --diagnostics data\manual_run\diagnostics.json `
  --config data\smoke_pipeline\config.json `
  --output data\manual_submission `
  --evaluation-id manual-001

# 本地评分（注意传入 predictions.json，不是单个 CSV）
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli score `
  --task field `
  --predictions data\manual_run\predictions.json `
  --truth data\smoke_pipeline\history\truth.json
```

本机沙箱曾出现 Python 3.12 `tempfile` 的 `0o700` 目录不可列；测试在同一解释器里把 `os.mkdir` 的 mode 参数忽略后 41/41 通过，这是环境 ACL 兼容处理，不修改推理逻辑。

竞赛软件中的调用等价于：

```powershell
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -X utf8 -I -B engine\launch.py `
  --history review_inputs\案例_zip\案例 `
  --config configs\official_pipeline.json `
  --output E:\竞赛软件\runs\<时间戳>-t3-predict_official
```

`engine/launch.py` 会把仓库的 `.deps` 和 `src` 加入 `sys.path`，不依赖外部 `PYTHONPATH`；`E:\竞赛软件\config.json` 通过 `t3_package`/`t3_official_package` 和 `t3_python` 定位本仓库与解释器。

单独训练：

```powershell
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli train `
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

官方样例（`review_inputs/案例_zip/案例`）只做格式与回归检查：把样例 `pred_*` 当参考真值时，加入自适应 AR 多阶集成后当前输出的本地参考分为 field 9.2/10、occupancy 3.5/5、track 4.85/5、合计 17.55/20（单阶 AR 时为 17.12/20）。样例 `pred_*` 与历史末点存在不连续且轨迹只有 2 分钟，因此这些数值**不是官方成绩**；但它们可用于检测官方 JSON 字段、坐标/时间风格、轨迹匹配和评分器实现。最近一次单元测试为 41/41 通过。

## 6. 模型和回退策略

- 没有配置权重或权重被门控禁用时，场强走锚点 + 多源几何/IDW 回退，占用度走逐源历史统计回退，轨迹走 IMM 五运动基元；
- 模型不是无条件替换：训练脚本在按时间顺序切出的 held-out 验证集上计算 Huber 点损失；场强/占用度与 persistence 比较，轨迹与常速度外推比较，只有模型更优才在 checkpoint metadata 中标记 `model_gate.enabled=true`；
- 服务加载 checkpoint 时会再次检查门控；被禁用的模型不会静默参与预测，并写入 `warnings` 和 `disabled_models`；
- 门控只解决“是否比简单 anchor 好”，不等于官方得分一定高；最终选择仍需用官方口径评分；
- 轨迹预测在 GRU/回退之前增加自适应 AR：对每条活跃轨迹在历史尾部做 hold-out，只有当 AR 的官方阈值口径得分不低于持续化时才启用；同时检查 AR 特征根、最小历史长度、覆盖率和速度限幅；官方配置还按 `ar_orders` 多阶拟合，以验证得分排序后对最优前三阶做等权集成，降低单阶阶数选择风险；
- 轨迹还提供长回看 GRU 训练配置 `configs/track_lookback60.json`（60 个 5 秒点）和 `models/track_real_l60.pt`；真实数据上它 ADE 更低但点得分与持续化接近，未发现对所有轨迹都稳定占优；
- 官方样例轨迹连续运动时 AR 4/4 启用，真实 RTK 大量静止/跳变时多数轨迹不启用 AR，自动回到 GRU 或 IMM 五基元；这属于按轨迹验证而非全局硬替换；
- 当前实现尚未引入 LightGBM、CatBoost、sklearn 等依赖，训练/推理基于 NumPy、PyTorch 和 SciPy。

## 7. 尚未完成与已知限制

1. **真实数据已接入但隐藏真值仍缺**：`F:\随州电磁态势实验数据` 已完成首轮规范化、训练和预测（见 `docs/12_real_data_run_report.md`）；官方 5 个评分网格、逐源占用度标签、场强绝对标定和隐藏预测真值仍未拿到；样例 `pred_*` 不是隐藏真值；
2. **场强单位**：官方场强要求 `dBV/m`；没有校准数据时不能声称完成绝对标定，`--require-calibrated` 会拒绝无校准的官方场强输出；官方案例 JSON 的 `field.json` 没有单位字段，当前按配置单位使用原值并保留警告，禁止自动做 −120 dB 换算；
3. **5 个评分网格**：真实数据当前只有 `G78_75`/`G18_35` 两个接收器网格；官方样例的直接输入覆盖 5 个 `grid_id`，但真实数据尚未映射到 5 个官方目标格；
4. **占用度**：模型是逐源时间序列模型，但源—信道关联和 `S` 个未知源名单仍依赖输入数据；官方样例只有单快照时只能回退到按现有 `source_id` 的统计，真实数据的占用度是接收机信道均值代理，不是逐源真值；
5. **轨迹**：当前轨迹模型面向 2D 坐标和 5 秒采样；`up_m` 只保留在 schema 中，尚未进入 3D 运动模型；真实 RTK 存在静止后突然机动和 >200 m/s 跳变，5 分钟窗口内 ADE 约 250 m，自适应 AR 只在平稳轨迹上启用；
6. **官方格式已适配但平台验签未做**：`official` profile 输出组委会 7-JSON 中的三个 `pred_*` 文件，字段/时间/坐标风格与样例一致；但重建文件需另配 `submission.reconstruction_dir`，且尚未在组委会平台做格式/字段验签；
7. **B/S 集成**：`E:\竞赛软件` 已接入 `t3.predict` 与 `t3.predict_official`，健康检查、模块预检和运行 API 已验证；UI 运行按钮尚未在浏览器中人工点击确认，`t1`/`t2` 交接包不在当前克隆的 `handoff/` 中；
8. **算力与本机依赖**：CPU 版 PyTorch 2.6.0 和 SciPy 1.18.1 已安装在仓库 `.deps/`（不进入 Git），通过 `PYTHONPATH` 使用；GPU 为 RTX 5060 8 GB，尚未安装 CUDA 版 PyTorch；本机 Python 3.12 在沙箱内需绕过 `tempfile` 的 0o700 ACL 问题；
9. **数据适配**：`OfficialAdapter` 面向 `manifest.json + CSV/JSON` 的交接包，`OfficialJsonAdapter` 面向官方 7-JSON 案例；真实数据接入通过 `scripts/build_real_history.py` 完成首轮转换，IQ、WAV、SHR、SQL 的完整解码仍未覆盖；
10. **提交口径**：官方导出当前按样例：场强每网格 5 个值、占用度每源 5 分钟均值、轨迹保留输入时间/坐标风格并附最后观测点；这些点是否与最终平台真值的时间戳完全一致仍需真实平台反馈。

## 8. 下一步实现顺序

1. 用比赛平台/组委会反馈获取隐藏真值或评分结果，校验 `pred_field.json`、`pred_occupancy.json`、`pred_track.json` 的真实得分和字段细节；
2. 将真实随州数据映射到 5 个官方目标网格，寻找绝对场强校准因子；在没有校准前保持单位警告和门禁，不伪造 dBV/m；
3. 补充逐源占用度标签与真实未来占用度，验证按源预测而不是接收机信道代理；
4. 用真实 RTK 的时序 hold-out 继续改进轨迹：对静止后机动、跳变和长时间预测做鲁棒状态估计，评估逐轨迹自适应选择/融合，避免用样例 `pred_*` 训练；
5. 在 `E:\竞赛软件` 的浏览器界面人工点击 `t3.predict` 和 `t3.predict_official`，确认渲染、产物列表和错误提示；再补齐 `t1`/`t2` 交接包；
6. 提交前执行完整测试、API 计时演练、格式校验和最终平台验签。

## 9. 真实数据首轮结果

首轮运行使用 `F:\随州电磁态势实验数据` 生成 `data/history_real/`：场强 83,006 行（2 个观测网格）、占用度 1,485 行（4 个设备/scope 源、340 个设备级信道统计）、轨迹 8,953 行（39 条 RTK 轨迹）。三个模型均已重训并通过验证门控；内部节点指标为 field MAE 0.6482 dBμV（持久化 0.7506）、occupancy MAE 1.8667 pp（持久化 2.0733）、track ADE 254.35 m / FDE 348.60 m（常速度 2188.05/4690.98）。预测原点为 `2026-08-29T02:05:00Z`，结果在 `outputs/real_pred_20260829_0205_v3/`（过滤 35 条过期轨迹）；长回看 GRU 与自适应 AR 的细节见 `docs/12_real_data_run_report.md`。当前场强仍是未校准 `dBμV`，只有 2 个观测网格，不能作为官方 `dBV/m` 提交。

官方 JSON 样例预测结果在 `outputs/official_sample_ensemble_1/`，总软件运行结果在 `E:\竞赛软件\runs\20261221-182914-t3-predict_official/`；官方样例本地参考分 17.55/20 不是官方成绩。当前真实数据、官方样例和总软件三条链路均已跑通，剩余工作集中在隐藏真值验证、场强校准/5 网格、逐源占用度和轨迹鲁棒性。
