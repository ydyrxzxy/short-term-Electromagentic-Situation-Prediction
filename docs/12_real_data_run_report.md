# 真实数据首轮运行报告（随州电磁态势）

本报告记录一次基于 `F:\随州电磁态势实验数据` 的真实数据闭环：原始数据审计、规范化历史构建、三个任务重训、验证集指标、真实时点预测和已知边界。当前结果是“真实数据可运行的工程闭环”，不是官方成绩；官方 7-JSON 提交格式与案例输入已适配，但隐藏预测真值、场强绝对标定和官方 5 个评分网格仍未拿到。

## 1. 原始数据

| 数据源 | 内容 | 文件/记录 |
|---|---|---|
| 数据源1 | SHR 扫频频谱、IQ 记录、WAV、XML | 204 个文件 |
| 数据源2 | 便携接收机 IQ/WAV | 908 个文件 |
| 数据源3 | RTK 航迹 CSV | 10 个文件 |
| 数据源4 | `.dp` 频谱监测记录、站点/track 表、压缩归档 | 52,549 个文件 |

合计约 188 GiB（约 202 GB）。数据源4经基线读取器审计：49,454 帧、7,186,841 条信号行；数据源3 RTK 共 39 条轨迹，设备 33/42/43/52/54，时区 UTC+8。

原始数据不在本仓库内；仓库只保存可复现脚本和运行报告。

## 2. 规范化历史

`scripts/build_real_history.py` 使用基线缓存和源4读取器生成 `data/history_real/`：

| 文件 | 行数 | 说明 |
|---|---:|---|
| `field.csv` | 83,006 | 基线 `data_field_delta.npz` 的接收电平，2 个网格 `G78_75`、`G18_35`，单位 `dBμV`，未校准 |
| `occupancy.csv` | 1,485 | 由数据源4重建的 60 秒窗口源级占用度，4 个源 `D1_S0/D1_S1/D2_S0/D2_S1` |
| `track.csv` | 8,953 | 基线 `data_trajectory.npz` 的 RTK 轨迹，39 条轨迹 |

占用度口径：对每个接收机和每个信道计算 60 秒窗口内有效信号行的占空比，再在同一接收机的信道之间取平均；`window_s=60`。这是“接收机信道占用度”，不是物理辐射源占用度。源4共 340 个设备级信道（设备 1：1 个 scope 0 + 203 个广播信道；设备 2：1 个 scope 0 + 135 个广播信道；scope 1 为 87.5–108 MHz 广播信道）。

## 3. 训练结果

命令示例：

```powershell
$env:PYTHONPATH = "E:\短时电磁预测\.deps;E:\短时电磁预测\src"
$py = "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe"
& $py -X utf8 -m ctp3 train --task field --history data\history_real --output models\field_real.pt --config configs\real_pipeline.json
& $py -X utf8 -m ctp3 train --task occupancy --history data\history_real --output models\occupancy_real.pt --config configs\real_pipeline.json
& $py -X utf8 -m ctp3 train --task track --history data\history_real --output models\track_real.pt --config configs\real_pipeline.json
```

本机环境：Python 3.12.14，CPU PyTorch 2.6.0，SciPy 1.18.1，NumPy 2.5.5，pandas 3.0.1；依赖安装在仓库 `.deps/`，不进入 Git。

三个模型的门控都在按时间切出的 held-out 验证集上通过（比较 Huber 点损失）：

| 任务 | 窗口数 | 训练/验证 | 模型损失 | 基线损失 | 门控 |
|---|---:|---:|---:|---:|---|
| 场强 | 637 | 507/130 | 0.444177 | 0.540555（persistence） | 启用 |
| 占用度 | 1,189 | 953/236 | 1.633232 | 1.841105（persistence） | 启用 |
| 轨迹 | 8,960 | 6,632/2,328 | 2.802177 | 25.197744（constant velocity） | 启用 |

独立验证指标（`scripts/evaluate_real_models.py`，同一验证切分）：

| 任务 | 模型 MAE/ADE | 基线 MAE/ADE | 模型 FDE | 基线 FDE |
|---|---:|---:|---:|---:|
| 场强（dBμV） | 0.6482 | 0.7506 | — | — |
| 占用度（百分点） | 1.8667 | 2.0733 | — | — |
| 轨迹（m） | 254.35 | 2,188.05 | 348.60 | 4,690.98 |

说明：门控按 Huber 损失判断，MAE 并不是门控准则；场强和占用度模型在 MAE 上优于 persistence，轨迹模型明显优于常速度基线。轨迹 ADE 254.35 m 与冻结基线在自身测试集上的 256.95 m 接近，但两者验证切分不同，不能直接排名。场强 MAE 的单位是未经绝对标定的 `dBμV`，不能当作官方 `dBV/m` 误差。

### 3.1 轨迹增强：长回看 GRU 与自适应 AR

- 使用 `configs/track_lookback60.json` 训练 `models/track_real_l60.pt`：60 个 5 秒历史点、60 个 5 秒预测点，7,990 个窗口、2,089 个时间切分验证窗口；验证点得分 0.6338，ADE 243.06 m、FDE 333.19 m，持续化点得分 0.6402、ADE 263.95 m。长回看模型 ADE 更低，但官方阈值口径得分略低于持续化；两者差距很小，说明真实 RTK 存在大量“长期静止后突然机动”和跳变，5 分钟 100 m 阈值在真实数据上仍不稳定。
- 解析式 AR 分支在 `TrackEngine` 中位于 GRU 之前：用每条轨迹最近 hold-out 段的官方阈值得分与持续化比较，通过才使用；使用前检查根稳定性（最大特征根 ≤1.02）、最短历史 36 点、最低覆盖率、预测速度限幅。真实 RTK 上大部分目标不通过 AR，自动回到 GRU/运动基元；官方样例（连续平稳运动）上 4/4 条轨迹通过 AR，明显优于持续化。
- 逐轨迹检查显示 GRU 与持续化互有胜负（例如 `0829_am2:42`、`0829_am2:54`、`0829_am3:52` 模型更好；`0829_am2:43`、`0829_am3:42`、`0829_am3:54` 持续化更高）。当前未做跨轨迹的强选择，只保留 AR 的单轨迹验证门控，以防在真实噪声数据上过拟合。
- 官方样例本地参考评分（把样例 `pred_*` 仅作参考）：field 9.2/10、occupancy 3.5/5、track 4.85/5、total 17.55/20（AR 多阶集成；单阶 AR 为 17.12/20）。样例 `pred_track` 与历史末点存在不连续，且只有 2 分钟，因此这个数只能用于接口/回归检查，不能作为官方成绩或训练标签。

## 4. 真实时点预测

预测命令：

```powershell
& $py -X utf8 -m ctp3 predict `
  --history data\history_real `
  --output outputs\real_pred_20260829_0205_v3 `
  --origin 2026-08-29T02:05:00Z `
  --config configs\real_pipeline.json
```

输出目录 `outputs/real_pred_20260829_0205_v3/`：

- `predictions.json`：场强 2 个网格 × 5 时距、占用度 4 个源 × 5 时距、轨迹 4 条 × 60 个 5 秒点；
- `场强预测.csv` 10 行、`占用度预测.csv` 20 行、`轨迹预测.csv` 240 行；
- `manifest.json` 记录模型哈希、门控状态和警告；
- `diagnostics.json` 记录 35 条过期轨迹被排除，仅 4 条轨迹参与预测。

轨迹活跃规则：最新观测距预测原点超过 `track.max_age_s=300` 秒的轨迹不参与预测；预测原点 `2026-08-29T02:05:00Z` 下活跃轨迹为 `0829_am3:33/42/52/54`。

## 5. 已知边界

1. **场强单位不可提交**：原始数据没有绝对场定标因子，当前场强历史是接收电平 `dBμV`，不是 `dBV/m`；`manifest.json` 已标记 `field_unit_status=uncalibrated`，官方提交导出会拒绝。
2. **只有 2 个观测网格**：当前场强只覆盖 `G78_75` 和 `G18_35`，官方要求的 5 个评分网格坐标/编号尚未拿到，不能凭空补出另外 3 个网格。
3. **占用度是接收机代理**：当前源级占用度是同一接收机信道占空比的平均，不是逐辐射源占用度；官方“逐源”口径和 `S` 个源名单仍缺失。
4. **轨迹模型只处理活跃目标**：历史 39 条轨迹中多数在当前原点已过期；模型和回退结果只对最近 5 分钟内有观测的目标负责。
5. **官方格式已适配但隐藏真值未获得**：`official` profile 已生成 `pred_field.json`、`pred_occupancy.json`、`pred_track.json`，字段和时间/坐标风格与样例一致；但样例 `pred_*` 不是真实隐藏真值，不能据此声称达到官方阈值。真实场强的 5 网格和绝对校准、逐源占用度真值仍未获得。
6. **真实轨迹与样例分布不同**：样例轨迹连续运动、存在大量静止段和 RTK 跳变的真实轨迹对 5 分钟 100 m 阈值是更难的分布；当前真实验证 ADE 约 250 m，不能把样例上的高分直接外推到隐藏集。

## 6. 复现入口

- 构建真实历史：`python scripts\build_real_history.py --data-root "F:\随州电磁态势实验数据" --out data\history_real`
- 训练三个任务：见第 3 节命令。
- 验证指标：`python scripts\evaluate_real_models.py --history data\history_real --config configs\real_pipeline.json --output outputs\real_eval.json`
- 预测：见第 4 节命令。
- 官方案例输入/导出：`python -m ctp3 predict --history review_inputs\案例_zip\案例 --output outputs\official_sample --config configs\official_pipeline.json`
- 官方口径本地评分：`python -m ctp3 score-official --predictions outputs\official_sample\official --truth review_inputs\案例_zip\案例 --output outputs\official_sample\score.json`（样例 `pred_*` 仅作参考）
- 相关说明：`docs/02_data_and_environment.md`、`docs/10_implementation_status.md`、`docs/11_submission_adapter.md`。

## 7. 竞赛总软件接入

`E:\竞赛软件` 的 `config.json` 通过 `t3_package` 指向本目录，并在「赛道三 → 预测基准 → 运行调度」中提供
`t3.predict` 入口。后端调用命令等价于：

```powershell
& $py -X utf8 -I -B engine\launch.py `
  --history data\history_real `
  --config configs\real_pipeline.json `
  --output E:\竞赛软件\runs\<时间戳>-t3-predict
```

`engine\launch.py` 会自行把仓库 `.deps` 和 `src` 加入模块搜索路径，调用 `ctp3.service.run_predict`，
并写入 `运行摘要.json`。已通过 `/api/modules`、`/api/run` 端到端验证，返回退出码 0；输出回退/模型状态与
`uncalibrated` 警告均原样保留。总软件 `t1`/`t2` 交接包仍需按原说明放入 `handoff` 后才能在界面中实际运行。

官方 JSON 入口使用同一 launcher 和 `configs/official_pipeline.json`，软件的 `t3.predict_official` 等价于：

```powershell
& $py -X utf8 -I -B engine\launch.py `
  --history review_inputs\案例_zip\案例 `
  --config configs\official_pipeline.json `
  --output E:\竞赛软件\runs\<时间戳>-t3-predict_official
```

已通过服务端 `/api/health`（`t3_official=true`）、`/api/modules`（`t3.predict_official` precheck=true）和 `/api/run`（exit 0、1.477 s、11 项产物）验证；UI 的实际运行按钮仍需在浏览器中做一次人工点击确认。
