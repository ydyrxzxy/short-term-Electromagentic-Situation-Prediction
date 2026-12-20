# 提交适配器与导出契约

> 状态日期：2026-12-20
>
> 本文件说明 `src/ctp3/submission.py` 的通用提交包。它是**可验证的通用适配器**，不是组委会最终模板的替代品；拿到官方模板后，只需替换这一层，不应改动预测引擎。

## 1. 设计目标

- 保持 `predictions.json` 为内部唯一事实源；
- 把三个任务拆成单位、时间基、ID 都显式的 CSV；
- 默认拒绝非 `dBV/m` 或未校准的场强，避免“内部数值正确但官方单位错误”；
- 在包内记录模型版本、输入指纹、警告、行数、文件和 SHA-256；
- 支持配置时区（例如 `Asia/Shanghai`），同时保留 UTC 时间列；
- 为最终官方模板留出薄适配层，而不把模板逻辑扩散到引擎。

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

## 3. 场强门禁

导出器有两道检查：

1. `field_unit` 必须是 `dBV/m`；
2. `unit_status` 存在时必须是 `calibrated`。

数值内部若来自 dBm 接收功率，必须先在输入适配/标定层转换为 dBV/m 并带标定依据；导出器不会擅自做 dBm→dBV/m 的“魔法换算”。对应地，`predict --require-calibrated` 会在推理阶段提前失败。

## 4. CLI

在 `predict` 时同时导出：

```powershell
$env:PYTHONPATH = "D:\电磁态势预测\src"
$env:PYTHONUTF8 = "1"

& "D:\python3\python.exe" -m ctp3.cli predict `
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
& "D:\python3\python.exe" -m ctp3.cli export `
  --predictions data\candidate_predictions\predictions.json `
  --manifest data\candidate_predictions\manifest.json `
  --diagnostics data\candidate_predictions\diagnostics.json `
  --config configs\candidate.json `
  --output data\candidate_submission `
  --evaluation-id eval-001
```

## 5. 验证与测试

- `tests/test_submission.py` 覆盖：文件生成、dBV/m→V/m 换算、时区转换、完整 `run_predict` 结果输入、非 dBV/m 拒绝、未校准拒绝；
- 合成 smoke 会自动生成 `submission/` 并写入 `summary.json`；
- `submission_manifest.json` 中的 `sha256` 用于提交后复核文件完整性；
- 官方模板确认后，应新增 profile（例如 `official-2026`）并在该 profile 中完成列名、文件名、压缩包结构、坐标系和 5 网格/L_pred 取舍的适配。

## 6. 仍未确定

1. 官方是否要求 5 个网格逐分钟值还是 5 分钟聚合值；
2. 占用度提交是源级、信道级还是频段级；
3. 轨迹的 `L_pred`、坐标系、时间戳格式与是否要求高度；
4. 平台是否要求单个 JSON、多个 CSV 或 ZIP 结构；
5. 提交时间窗口、改名规则和可提交次数。

在确认这些字段前，`generic` profile 只能作为内部一致性与回归测试的提交包，不能冒充组委会最终格式。
