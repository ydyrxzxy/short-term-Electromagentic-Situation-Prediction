# 提交适配器与导出契约

> 状态日期：2026-12-21
>
> 本文件说明 `src/ctp3/submission.py` 的两种提交 profile：内部一致性检查用的 `generic` CSV 包，以及按组委会 DOCX/样例 JSON 实现的 `official` 7-JSON 包的第三题部分。官方格式已适配，但隐藏真值和平台验签仍未获得，不能把样例 `pred_*` 当官方真值。

## 1. 设计目标

- 保持 `predictions.json` 为内部唯一事实源；
- 把三个任务拆成单位、时间基、ID 都显式的 CSV；
- 默认拒绝非 `dBV/m` 或未校准的场强，避免“内部数值正确但官方单位错误”；
- 在包内记录模型版本、输入指纹、警告、行数、文件和 SHA-256；
- 支持配置时区（例如 `Asia/Shanghai`），同时保留 UTC 时间列；
- 为最终官方模板留出薄适配层，而不把模板逻辑扩散到引擎；
- `official` profile 只负责第三题三个 `pred_*` JSON，并保留输入的时间/坐标风格（ISO/数值、`lon/lat/alt` 或 `x/y/z`）；需要时可通过 `submission.reconstruction_dir` 合并重建文件。

## 2. 输出文件

调用 `export_submission` 或 CLI `predict --submission` 后，提交目录包含：

| 文件 | 作用 |
|---|---|
| `field_strength.csv` | 场强预测，每个时刻 × 每个目标格一行 |
| `occupancy.csv` | 逐源频谱占用度预测 |
| `trajectory.csv` | 轨迹点，默认 5 秒间隔 |
| `submission.json` | 带 `evaluation_id`、时区和完整 predictions 的机器包 |
| `submission_manifest.json` | 行数、单元 ID、时间基、模型来源、warnings、文件 SHA-256 |

### 2.1 `field_strength.csv`

列：

```text
cell_id,east_m,north_m,time,time_utc,field_strength_dBv_m,field_strength_V_m,p10_dBv_m,p90_dBv_m,basis,quality
```

- `field_strength_dBv_m` 是 `p50` 点预测；
- `field_strength_V_m = 10 ** (dBV/m / 20)`，是同一预测的线性电场值；
- `p10` / `p90` 是分位区间，原样以 dB 单位保存；
- `time` 按配置时区输出，`time_utc` 始终为 UTC，保证可回溯；
- 当前第三题要求 5 个网格，导出器会在 `cell_ids` 数量不是 5 时写入 warning；这不会悄悄改变输出，官方模板若要求恰好 5 个应在上层拒绝或补齐。

### 2.2 `occupancy.csv`

列：

```text
source_id,time,time_utc,occupancy_pct,p10_pct,p90_pct,basis,quality
```

当前占用度输出是**源级**时间序列。白皮书对“源级”与“信道/频段级”的聚合仍有歧义；在获得官方模板和信道级真值前，本导出器不伪造频道列，也不把源级值改名为频段级。

### 2.3 `trajectory.csv`

列：

```text
trajectory_id,source_id,time,time_utc,east_m,north_m,confidence,basis
```

- 轨迹是 2D 局部笛卡尔坐标（east/north，米）；
- 默认每个轨迹按 5 秒输出 60 个点，覆盖未来 5 分钟；
- 不凭空添加高度或经纬度；官方若要求三维或 WGS84，必须在外层转换并记录坐标系；
- `confidence` 保留引擎的 `A/B/C/D` 字符串，便于上层筛选。

### 2.4 `official` profile 输出

| 文件 | 内容 |
|---|---|
| `pred_field.json` | `{"grids":[{"grid_id":..., "values":[5 个场强值]}]}`，每分钟 p50 |
| `pred_occupancy.json` | `{"channel":[{"source_id":..., "occupancy":...}]}`，取 5 分钟预测均值 |
| `pred_track.json` | `{"tracks":[{"source_id":..., "points":[{"t":..., "lon/lat/alt" 或 "x/y/z"}]}]}` |
| `submission_manifest.json` | 文件校验和、来源、时间/坐标风格、warnings |

- 字段/时间/坐标风格来自输入适配器写入的 `input_style`；
- 轨迹输出会附最后观测点，与样例的“历史末点 + 未来点”连续格式保持一致；
- 场强输出采用当前输入量级，**不会**自动对无单位官方 JSON 做 dBμV→dBV/m 的 −120 换算；
- 样例中的 `pred_occupancy.json` 只有 `channel`、没有 `band`；当前官方导出同样只写 channel，频段预测留给重建任务。

## 3. 场强门禁

`generic` 导出器有两道检查：

1. `field_unit` 必须是 `dBV/m`；
2. `unit_status` 存在时必须是 `calibrated`。

数值内部若来自 dBm 接收功率，必须先在输入适配/标定层转换为 dBV/m 并带标定依据；导出器不会擅自做 dBm→dBV/m 的“魔法换算”。对应地，`predict --require-calibrated` 会在推理阶段提前失败。

`official` profile 的 `field.json` 没有单位字段；当前策略是按配置单位 `service.official_field_unit`（默认 `dBV/m`）保留输入数值、写入 warning，**不自动改数值或标定**。如果上游是未校准 `dBμV`，官方输出会保留量级并明确标注未校准假设。

## 4. CLI

在 `predict` 时同时导出：

```powershell
$env:PYTHONPATH = "E:\短时电磁预测\src;E:\短时电磁预测\.deps"
$env:PYTHONUTF8 = "1"

& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli predict `
  --history data\candidate_history `
  --output data\candidate_predictions `
  --config configs\candidate.json `
  --require-calibrated `
  --submission data\candidate_submission `
  --evaluation-id eval-001 `
  --submission-timezone Asia/Shanghai
```

也可以从既有 `predictions.json` 重新导出：

```powershell
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli export `
  --predictions data\candidate_predictions\predictions.json `
  --manifest data\candidate_predictions\manifest.json `
  --diagnostics data\candidate_predictions\diagnostics.json `
  --config configs\candidate.json `
  --output data\candidate_submission `
  --evaluation-id eval-001
```

官方 JSON 预测与导出：

```powershell
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli predict `
  --history review_inputs\案例_zip\案例 `
  --output outputs\official_sample `
  --config configs\official_pipeline.json

# 官方口径本地评分
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli score-official `
  --predictions outputs\official_sample\official `
  --truth review_inputs\案例_zip\案例 `
  --output outputs\official_sample\score.json
```

官方输入目录没有 `manifest.json` 时，`load_dataset` 会自动使用 `OfficialJsonAdapter`；`run_predict` 会自动在输出目录下写入 `official/pred_*.json`。

## 5. 验证与测试

- `tests/test_submission.py` 覆盖：通用文件生成、dBV/m→V/m 换算、时区转换、完整 `run_predict` 结果输入、非 dBV/m 拒绝、未校准拒绝，以及官方 `pred_*.json` 文件、数量、坐标与数值时间风格；
- `tests/test_adapters.py` 覆盖带 manifest 的交接包、无 manifest 的官方 JSON 输入、`dBμV` 保持未校准；
- `tests/test_official_scoring.py` 覆盖场强 3/6 dB、占用度 3/5/10 pp、轨迹 100/300 m 的官方阈值及目录级评分；
- 合成 smoke 会自动生成 `submission/` 并写入 `summary.json`；
- `submission_manifest.json` 中的 `sha256` 用于提交后复核文件完整性；
- 官方样例回归输出在 `outputs/official_sample_ensemble_1/official/`，本地参考分 17.55/20，仅用于格式/回归检查。

## 6. 仍未确定

1. 隐藏真值的精确时间戳、5 分钟预测窗口与样例 `pred_*` 是否同一生成规则；
2. 场强 5 个网格的真实坐标、单位绝对校准和官方平台数值量级（样例为 68–88，不能擅自减 120）；
3. 占用度提交是否只按 source 级 `channel` 评分，是否需要同时提交 `band` 预测；
4. 轨迹 `L_pred` 上限、真实轨迹数量、是否要求经纬度/高度、以及样例 2 分钟轨迹与白皮书 5 分钟的关系；
5. 平台是否要求 7 个 JSON 分开提交、ZIP 打包或在线提交，以及提交时间排名规则。

在拿到隐藏真值/平台反馈前，`official` profile 只能按已提取的 DOCX 与样例结构交付，不能声称已达到官方阈值或通过平台验签。
