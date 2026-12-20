# 第三题接口契约与集成方案

> 版本：v1.0（2026-12-20）  
> 状态：**接口设计，不包含实现代码。**  
> 目标：确保第三题新引擎可以替换现有 `engine3` 参考实现，不破坏总软件调用链；同时为官方提交模板预留适配层。

## 1. 这个契约解决什么问题

现有总软件已经围绕 `engine3/entry.py` 形成了固定调用方式：

```text
B/S 作业
  └─ app/adapters.py
       └─ python engine3/entry.py predict --history ... --output ... --minutes 5 --grid-step 10
            └─ predictions.json + 三个 CSV
                 ├─ app/normalize.py 入库
                 ├─ web/app.js 展示
                 └─ app/report.py 生成报告
```

新算法如果直接改变文件名、JSON 结构、CSV 表头或命令行参数，会破坏前端、入库和报告。因此必须先冻结兼容层，再在里面替换算法。

本契约同时规定三件事：

1. **兼容接口**：现有 `engine3`、总软件和前端继续可用；
2. **正确语义**：场强单位、时间、坐标、轨迹数量等不能静默出错；
3. **官方适配**：组委会的最终提交格式可以不同，但只影响最后一层适配器，不影响模型内核。

## 2. 现有接口事实

### 2.1 总软件调用方式

`app/adapters.py` 对 `t3.predict` 的调用参数为：

```text
<engine_python> <engine_root>/engine3/entry.py predict \
  --history <history_dir> \
  --output <output_dir> \
  --minutes <minutes> \
  [--grid-step <grid_step>]
```

约束：

- `--minutes` 默认 5，允许 UI 传入；
- `--grid-step` 默认 10；
- 当前 UI 不向引擎传 `--origin`；
- `t3.predict` 超时 300 秒；
- 输出目录必须不存在，否则作业在 `app/jobs.py` 中提前失败；
- 需要产出 `predictions.json`、`场强预测.csv`、`占用度预测.csv`、`轨迹预测.csv`；
- 输出目录路径由 B/S 作业分配，引擎不能假设固定路径。

`app/adapters.py` 对 `t3.score` 的调用参数为：

```text
<engine_python> <engine_root>/engine3/entry.py score \
  --predictions <pred_dir> \
  --truth <truth_dir> \
  --output <output_dir>
```

### 2.2 前端和入库消费的字段

`app/normalize.py` 读取：

- 顶层 `predictions.json`；
- `field[]` 数组，展平 `cells[]`，读取 `east_m`、`north_m`、`snapshot_utc`、`p10`、`p50`、`p90`、`basis`；
- `occupancy[]` 数组，读取 `t_utc`、`source`、`pct`、`p10`、`p90`、`basis`；
- `track[]` 数组，读取 `trajectory_id`、`points[]` 的 `t_utc`、`east_m`、`north_m`、`conf`；
- `sufficiency` 中的 `snapshots` 等统计。

`web/app.js` 读取：

- `field[].t_minutes`、`field[].cells[].east_m/north_m/p50`；
- `occupancy[].t_minutes`；
- `track[].trajectory_id`、`track[].points[].east_m/north_m`、`t.basis`。

特别注意：`app/normalize.py` 第 328 行当前把场强 `unit` 硬编码为 `"dBm"`，而白皮书要求的场强单位是 `dBV/m`。这是**接口语义问题**，不是显示细节；新方案必须在集成阶段处理，见第 7 节。

### 2.3 现有 `predictions.json` 结构

现有顶层字段：

```json
{
  "schema_version": 1,
  "origin_utc": "2026-08-28T10:23:10+08:00",
  "horizon_minutes": 5,
  "step_minutes": 1,
  "step_s": 60,
  "grid_step_m": 10,
  "method": {
    "field": "...",
    "occupancy": "...",
    "track": "...",
    "baseline": "..."
  },
  "sufficiency": {
    "snapshots": 11,
    "field_cells": 10000,
    "field_state": "ok",
    "occupancy_sources": 10,
    "track_count": 60
  },
  "field": [
    {
      "t_minutes": 1,
      "snapshot_utc": "2026-08-28T10:24:10+08:00",
      "cells": [
        {
          "east_m": 0,
          "north_m": 0,
          "p10": 0.0,
          "p50": 0.0,
          "p90": 0.0,
          "basis": "..."
        }
      ]
    }
  ],
  "occupancy": [
    {
      "t_minutes": 1,
      "t_utc": "2026-08-28T10:24:10+08:00",
      "sources": [
        {
          "source": "S-001",
          "pct": 0.0,
          "p10": 0.0,
          "p90": 0.0,
          "basis": "..."
        }
      ]
    }
  ],
  "track": [
    {
      "trajectory_id": "T-001",
      "basis": "...",
      "confidence": "C",
      "velocity_mps": 0.0,
      "points": [
        {
          "t_utc": "2026-08-28T10:24:10+08:00",
          "east_m": 0.0,
          "north_m": 0.0,
          "conf": "C"
        }
      ]
    }
  ]
}
```

## 3. 兼容性硬约束

新引擎必须满足以下“不破坏”约束：

1. `engine3/entry.py` 仍然可以用 `python entry.py predict ...` 调用；
2. 参数名、顺序、默认值保持兼容；
3. 输出目录已存在时仍然失败，退出码 2；
4. 输出文件名称不变；
5. `predictions.json` 顶层必需字段不删除、不改名；
6. `field[].cells[]`、`occupancy[].sources[]`、`track[].points[]` 的结构不删除、不改名；
7. CSV 表头保持现有顺序和拼写；
8. `schema_version` 保持 `1`；新语义通过增量字段和 `engine_version` 表达；
9. 旧 `history` 目录结构继续可读；官方数据的其他格式通过适配器进入，不强迫前端理解新格式；
10. 无模型权重、无校准数据、历史不足时，仍然能输出可用的 L0/L1 结果。

### 3.1 允许的新增字段

只允许**增量**字段，例如：

- 顶层：`engine_version`、`model_version`、`calibration_id`、`field_unit`、`unit_status`、`warnings`、`quality`；
- 顶层：`validation`、`provenance`（输入哈希、数据版本、模型哈希）；
- 每个 block：`quality`、`confidence`、`fallback_reason`；
- 单元格：`source_component`、`quality`（可选）；
- 轨迹：`source_id`、`confidence_numeric`、`quality`；
- 额外独立文件：`manifest.json`、`diagnostics.json`。

旧消费者忽略未知字段不会报错；新消费者可按字段存在性读取。不得把旧字段改成新含义。

## 4. 输入契约

### 4.1 旧版 history 目录

现有 `engine3` 递归查找所有 `*.csv`，并按文件名前缀分类：

```text
history/
  field_*.csv        # snapshot_utc, east_m, north_m, power_dbm
  occupancy_*.csv    # t_utc, source, pct
  track_*.csv        # trajectory_id, t_utc, east_m, north_m
```

#### field

必需列：

```text
snapshot_utc  east_m  north_m  power_dbm
```

兼容别名：

```text
timestamp / t_utc / time; east; north; power / p_dbm
```

时间格式支持带/不带冒号时区、带/不带微秒、空格分隔；解析失败的行必须被统计并跳过，而不是让整个作业崩溃（除非没有任何有效行）。

#### occupancy

必需列（或别名）：

```text
t_utc / timestamp / window_utc / time
source / signal / case
pct / filtered_pct / occupancy_pct / value
```

#### track

必需列：

```text
trajectory_id / track_id / id
t_utc / timestamp / time
east_m / east
north_m / north
```

### 4.2 新数据入口（不影响旧接口）

新引擎的 `OfficialAdapter` 可以接收：

- 官方目录/压缩包/CSV/JSON；
- 新格式 `manifest.json`；
- 赛题一/二的交接结果；
- 带显式 `unit` 的场强数据；
- 带 source metadata、信噪比、信道、DOA 的数据。

适配器统一转换为第 4.3 节 canonical 数据，再去调用公共特征和模型层。`engine3` 的旧 `history` 目录是 `LegacyAdapter` 的一种特例。

### 4.3 Canonical 数据契约

详细字段见 `docs/04_third_task_solution.md` 第 4 节。接口层必须保证：

- `field_history` 中 `value_dbv_m` 和 `unit_original` 同时存在；
- `occupancy_history` 包含窗口长度和单位；
- `track_history` 包含轨迹 ID、时间戳、二维/三维坐标；
- 数据进入模型前必须经过 `validate()`；
- 任何行缺失必填字段时进入质量统计，不得用 `0` 静默填充。

### 4.4 `origin_utc` 解析规则

优先级：

1. 显式 `--origin`（如果调用方提供）；
2. `history/manifest.json` 中的 `prediction_origin_utc`（如果官方提供）；
3. `field` 中最大有效 `snapshot_utc`；
4. `occupancy` 中最大有效 `t_utc`；
5. `track` 中最大有效 `t_utc`；
6. 都没有则失败，退出码 3。

目标时刻统一为：

```text
origin_utc + 1..minutes 分钟
```

如果官方模板要求“第 0 分钟”或“下一个整分钟”，由 `OfficialAdapter` 调整，不改变内部 `origin_utc` 的语义。

### 4.5 输入错误处理

| 情况 | 行为 |
|---|---|
| 参数错误、路径不存在、输出目录已存在 | 退出码 2，stderr 给出原因 |
| 历史目录为空或无有效行 | 退出码 3，stderr 给出源类型 |
| 部分行非法 | 记录 `warnings`/`quality`，继续；有效行数为 0 时失败 |
| 单位未标定且要求官方 dBV/m | 退出码 4（专用错误）或生成标记为 `uncalibrated` 的兼容输出；不得生成官方提交包 |
| 模型文件缺失/损坏 | 回退 L0/L1，正常退出，写入 `fallback_reason` |
| 输出写入失败/权限不足 | 退出码 5，清理半成品或明确报告 |
| 推理超时 | 交由上层作业超时处理；日志中保留阶段 |

## 5. 输出契约

### 5.1 固定文件

每次成功预测至少生成：

```text
predictions.json
场强预测.csv
占用度预测.csv
轨迹预测.csv
```

新增推荐文件：

```text
manifest.json
diagnostics.json
```

`manifest.json` 至少包含：

- `schema_version`
- `engine_version`
- `model_versions`
- `calibration_id` / `field_unit_status`
- `origin_utc`
- `target_cells`（如已知）
- `source_ids`
- `track_ids`
- `input_files` / `input_hash`
- `model_hashes`
- `warnings`
- `fallback_used`
- `created_at`

### 5.2 `predictions.json` 顶层字段

| 字段 | 必填 | 兼容性 | 说明 |
|---|---|---|---|
| `schema_version` | 是 | 保持 1 | JSON 结构版本，不因算法更新而变 |
| `engine_version` | 否 | 新增 | 新引擎版本，如 `ctp3-1.0` |
| `origin_utc` | 是 | 保持 | 预测起点 ISO 8601 |
| `horizon_minutes` | 是 | 保持 | 预测时长，默认 5 |
| `step_minutes` | 是 | 保持 | 输出步长，默认 1 |
| `step_s` | 是 | 保持 | 输出步长秒 |
| `grid_step_m` | 是 | 保持 | 网格步长，默认 10 |
| `field_unit` | 否 | 新增 | 本文件 `p50` 的单位：`dBV/m` 或 `dBm` |
| `unit_status` | 否 | 新增 | `calibrated`/`uncalibrated`/`legacy` |
| `method` | 是 | 保持 | 三部分方法描述 |
| `sufficiency` | 是 | 保持 | 数据充足度 |
| `field` | 是 | 保持 | 场强 block 数组 |
| `occupancy` | 是 | 保持 | 占用度 block 数组 |
| `track` | 是 | 保持 | 轨迹数组 |
| `warnings` | 否 | 新增 | 数据/单位/回退警告 |

`field_unit` 的具体规则：

- 新引擎在 `field_unit` 存在时以该字段为准；
- 新引擎写出的正式结果应始终写 `field_unit`；
- 只有旧兼容输出可省略；省略时 UI 沿用历史行为（当前为 dBm）；
- 官方模式必须为 `dBV/m`，否则 `unit_status=uncalibrated`，官方提交适配器拒绝。

### 5.3 场强 block

```json
{
  "t_minutes": 1,
  "snapshot_utc": "2026-08-28T10:24:10+08:00",
  "unit": "dBV/m",
  "cells": [
    {
      "east_m": 0,
      "north_m": 0,
      "p10": 40.1,
      "p50": 42.3,
      "p90": 44.5,
      "basis": "field=anchor+gp+lowrank; model=...; q=ok",
      "quality": "ok"
    }
  ]
}
```

约束：

- `p50` 是点预测，用于官方评分和 UI；
- `p10`、`p90` 必须满足 `p10 <= p50 <= p90`；
- `east_m`、`north_m` 为数值；`z_m` 只在官方要求三维时增加；
- 如果官方只要求 5 个网格，提交适配器筛选；UI 兼容输出可保留全网格；
- 不能有空数组；不能所有格值相同却没有说明；
- `basis` 保留可读的模型/回退来源。

### 5.4 占用度 block

```json
{
  "t_minutes": 1,
  "t_utc": "2026-08-28T10:24:10+08:00",
  "sources": [
    {
      "source": "S-001",
      "pct": 12.4,
      "p10": 10.0,
      "p90": 15.0,
      "basis": "state-space+gbm; model=...; q=ok",
      "quality": "ok"
    }
  ]
}
```

约束：

- `pct` 在 [0,100]；
- 每个 `(t_utc, source)` 唯一；
- 源 ID 与历史中的稳定 ID 一致；新建源需要记录 `source_created=true`；
- 如果官方要求源级 5 分钟聚合，`OfficialAdapter` 在提交包中输出单值，内部仍保留逐分钟便于诊断。

### 5.5 轨迹 block

```json
{
  "trajectory_id": "T-001",
  "source_id": "S-001",
  "basis": "imm+residual; model=...; q=ok",
  "confidence": "B",
  "confidence_numeric": 0.82,
  "velocity_mps": 12.3,
  "points": [
    {
      "t_utc": "2026-08-28T10:24:10+08:00",
      "east_m": 100.0,
      "north_m": 200.0,
      "conf": "B"
    }
  ]
}
```

约束：

- 每个 `trajectory_id` 内的 `t_utc` 单调递增；
- 轨迹点必须覆盖预测时段；缺失点不能直接省略而不说明；
- `confidence` 保留现有字符串形式（如 `A/B/C/D`），`confidence_numeric` 为可选扩展；
- `L_pred` 限制由提交适配器处理；内部可保留全部候选，附带 `selected_for_submission` 标志。

### 5.6 CSV 表头

必须保持：

```text
场强预测.csv:
snapshot_utc,east_m,north_m,p10,p50,p90,basis

占用度预测.csv:
t_utc,source,pct,p10,p90,basis

轨迹预测.csv:
trajectory_id,t_utc,east_m,north_m,conf,basis
```

说明：

- 表头顺序和拼写不变；
- 不新增 `unit` 列到旧 CSV，避免破坏已有消费者；单位由 `predictions.json` 的 `field_unit` 和 `manifest.json` 表达；
- 如果官方模板要求不同列，由 `OfficialAdapter` 输出到独立提交目录，不直接改旧 CSV；
- CSV 编码使用 UTF-8（带 BOM 或不带均可，但必须和现有读取方式兼容）；
- 缺失值不能是空字符串、`nan` 或 `inf`；无法预测的轨迹不应写入伪造数值。

### 5.7 `manifest.json` 和 `diagnostics.json`

`manifest.json` 是机器可读的版本与质量记录；`diagnostics.json` 保存可选诊断：

- 输入缺失/清洗统计；
- 每源/每网格样本数；
- 覆盖率、回退原因；
- 模型验证得分；
- 运行时间/内存；
- 单位校准残差。

这些文件不被前端强制读取，但提交前审计和复现必须依赖它们。

## 6. 内部接口（实现时遵循）

### 6.1 模块划分

```text
src/ctp3/
  config.py                  # 配置解析和校验
  schema.py                  # canonical 数据模型、枚举、校验
  adapters/
    legacy_csv.py            # 旧 engine3 history
    official.py              # 官方数据/交接包适配
    iq_spectrum.py           # 必要时从 IQ 提取频谱/占用度特征
  calibration.py             # 场强单位换算/标定
  features/
    field.py
    occupancy.py
    track.py
  engines/
    field.py
    occupancy.py
    track.py
  fusion/
    source_graph.py
    selector.py
  evaluation/
    scorer.py                # 官方口径评分器
    metrics.py
    reports.py
  service/
    predict.py
    fallback.py
    manifest.py
    submit.py
  cli.py
```

实现可以调整文件组织，但以下边界不能混：

- 数据清洗/单位转换不写进模型；
- 模型不直接读原始官方目录；
- 官方提交格式只出现在 `service/submit.py` 和 `evaluation/`；
- `engine3/entry.py` 只做 CLI 和兼容包装，不承载算法。

### 6.2 关键接口

实现阶段建议使用以下 Python 接口（伪代码只定义语义）：

```text
FieldPredictor.fit(dataset: CanonicalDataset, cfg: FieldConfig) -> FieldArtifacts
FieldPredictor.predict(history: CanonicalDataset, request: PredictRequest) -> FieldBundle

OccupancyPredictor.fit(dataset, cfg) -> OccupancyArtifacts
OccupancyPredictor.predict(history, request) -> OccupancyBundle

TrackPredictor.fit(dataset, cfg) -> TrackArtifacts
TrackPredictor.predict(history, request) -> TrackBundle

PredictionService.predict(request: PredictRequest) -> PredictionBundle
PredictionService.score(predictions: Path, truth: Path, profile: str) -> ScoreReport
```

约束：

- `predict` 只读 `origin_utc` 之前的数据；
- `fit` 不读取测试轮次；
- 所有产物带版本/哈希；
- `predict` 失败时返回结构化错误，不向 stdout 打印非 JSON 噪声；
- 模型可选，不能因可选模型缺失而让 L0/L1 失败。

### 6.3 命令行兼容层

最终集成时，`engine3/entry.py` 可以是：

```text
engine3/entry.py -> 解析旧参数 -> 调用 ctp3.cli -> 生成旧兼容输出
```

也可以直接替换 `entry.py` 内容，但必须保留：

- 命令名；
- 参数；
- 退出码；
- 输出文件；
- 输出目录检查；
- 标准输出摘要 JSON。

### 6.4 训练/评测命令行（建议）

```text
python -m ctp3.train field --config configs/field.yaml --data <root> --out <run_dir>
python -m ctp3.train occupancy --config configs/occupancy.yaml --data <root> --out <run_dir>
python -m ctp3.train track --config configs/track.yaml --data <root> --out <run_dir>
python -m ctp3.predict --history <dir> --output <dir> --minutes 5 --grid-step 10
python -m ctp3.score --predictions <dir> --truth <dir> --output <dir> --profile auto
```

训练命令只用于研发/复核，不进入 B/S 推理路径。

## 7. 单位、时间与坐标的接口语义

### 7.1 场强单位

必须区分三个值：

1. `value_original`：原始文件读数；
2. `unit_original`：原始单位；
3. `value_dbv_m`：canonical 场强。

规则：

- `unit_original == "dBV/m"`：可直接进入 canonical；
- `unit_original == "dBm"`：必须有校准函数；没有校准不允许输出 `unit_status=calibrated`；
- 未知单位：进入质量检查，默认不允许官方提交；
- 同一批数据中不同接收机/频段的单位或校准不同，要按接收机/频段分别转换；
- 校准函数必须单调、可追溯、带版本；
- 不允许用“固定加 107”“固定乘 2”之类的常数假装统一换算，除非确认仪器定义和频段适用。

### 7.2 前端兼容问题

当前 `app/normalize.py` 第 328 行：

```text
"unit": "dBm"
```

这是硬编码。集成时至少二选一：

**方案 A（推荐，长期正确）**

- 修改 `normalize.py` 从 `predictions.json` 读取 `field_unit`；
- 修改 `report.py` 中标题/单位显示，不写死 `dBm`；
- 旧数据没有 `field_unit` 时保留旧行为；
- 新数据写 `field_unit=dBV/m` 时，入库和报告显示 dBV/m。

**方案 B（临时兼容）**

- 旧兼容输出继续使用 dBm，并显式标记 `field_unit=dBm`；
- 官方提交包独立输出 dBV/m；
- 前端在界面明确显示“兼容值/未标定”，避免把 dBm 当作官方场强。

无论哪种方案，都不允许：

- `predictions.json` 写 dBV/m，但 `normalize.py` 入库标成 dBm；
- 场强 CSV 用 dBm，但提交包声称是 dBV/m；
- 没有校准却生成官方场强文件。

### 7.3 时间

- 内部比较全部使用 UTC；
- 输出 ISO 8601；现有实现输出的偏移不带冒号或带冒号均可，但新契约要求固定带冒号，且全文件一致；
- 禁止把无时区的本地时间直接与 UTC 比较；
- `origin_utc` 和每个 `snapshot_utc`/`t_utc` 必须能被同一个解析器解析；
- 时间戳重复时，使用最近有效值并在 `manifest` 记录去重数量。

### 7.4 坐标

- 统一 `east_m`/`north_m`，原点由 `origin_lla` 决定；
- 如需经纬度输入，在适配器入口转换，不把经纬度交给模型参与欧氏距离计算；
- 目标网格的 `east_m`/`north_m` 必须与历史网格同坐标系；
- 3D 数据通过可选 `up_m` 字段表达；没有高度时不要伪造成 0 米参与了真实三维计算而不加说明。

## 8. 评分器接口

### 8.1 必须支持的命令

```text
python entry.py score --predictions <dir> --truth <dir> --output <dir>
```

以及可选：

```text
--profile strict|normalized|auto
```

`auto` 在规则未确认时输出两套结果并标记 `score_profile=auto`。

### 8.2 输出结构

`score.json` 至少包含：

```text
schema_version
profile
field: { matched, within3_pct, within6_pct, mae_db, bias_db, raw_score_5, normalized_10 }
occupancy: { matched, lt3_pct, lt5_pct, lt10_pct, mae_pp, source_scores, raw_score_5, normalized_5 }
track: { tracks, mean_normalized, per_track, ade_m, fde_m, raw_score_... }
total_prediction_score
warnings
```

### 8.3 现有参考评分器需要修正的地方

参考 `engine3/entry.py` 的 `score()` 存在以下与白皮书不完全一致之处，新评分器应独立实现并用测试用例固定：

- 场强 `score_share` 以 10 分为上限还是 5 分为上限不明确；
- 轨迹使用最近时间戳而非“插值到真实时间戳”，且没有实现未标注 ID 时的一对一匹配；
- 轨迹归一化后再平均再乘 5，和“单条轨迹 0.5 分、L_pred 条求和”的官方描述不同；
- 占用度使用平均通过率乘 5，是否对应“逐源得分汇总”需要确认；
- 没有处理 3 dB/6 dB、3%/5%/10% 的边界（`<` 与 `<=`）差异。

新评分器必须把这些写成可配置规则和测试用例，而不是沿用旧实现。

## 9. 官方提交适配层

### 9.1 原则

- 内核只产生 canonical 预测；
- 官方模板变化只改 `service/submit.py` 的映射和校验；
- 官方提交包独立目录，例如：

```text
<output_dir>/official/
  <官方要求的文件名>
  manifest.json
```

或：

```text
<output_dir>/submission/
```

具体目录名以模板为准，不写死在模型里。

### 9.2 提交前校验

必须检查：

- 文件名、文件编码、分隔符、列顺序；
- 目标网格数量和坐标与官方配置一致；
- 时间戳格式、时区、起始时刻、未来时刻数量；
- 场强单位 `dBV/m`（或官方指定单位）；
- 占用度范围 [0,100]；
- 每个源/时刻唯一；
- 轨迹数量 `L_pred`、ID 规则、时间覆盖、点间距；
- 轨迹点有限、速度合理；
- 无 NaN/Inf/空值/重复；
- 文件大小和行数限制；
- 校验和。

### 9.3 接口预留

最终官方字段尚未确定时，适配器通过配置映射：

```yaml
official_submission:
  template: unknown
  field_unit: dBV/m
  target_cells: []            # 空表示使用 history 中的 target_cells
  track_count: null           # null 表示按 history/官方配置补齐
  time_format: iso8601
  files: {}
```

不允许在模型内部写死“只能输出某种格式”。

## 10. 测试与验收

### 10.1 契约测试

必须覆盖：

- 旧 `history` 样例可以预测并生成四个文件；
- `predictions.json` 必需字段存在；
- CSV 表头逐字匹配；
- B/S `t3.predict` 调用成功；
- `normalize.py` 能读取场强/占用度/轨迹；
- 输出目录已存在时退出码 2；
- 空历史时退出码 3；
- 单位未标定时不会生成虚假的官方 dBV/m 包；
- 缺失模型时回退 L0/L1 且仍产出合法文件；
- `--minutes` 为 5、`--grid-step` 为 10 的默认行为不变；
- 新字段存在时旧消费者仍可读取。

### 10.2 评分器测试

至少人工计算以下用例：

- 场强 3 dB、6 dB 的边界；
- 占用度 3%、5%、10% 的边界；
- 轨迹 100 m、300 m 边界；
- 轨迹时间戳插值正确性；
- 未标注 ID 的一对一匹配；
- 缺失轨迹/缺失网格不得隐形得高分；
- 两种场强评分 profile 的差异。

### 10.3 系统测试

- 通过 B/S API 启动 `t3.predict`，检查作业状态、输出路径、日志和产物；
- 通过 `t3.score` 复算并检查报告；
- 页面热力图、占用度图、轨迹图显示正常且单位标签正确；
- 启动失败、超时、磁盘满、权限不足时有明确报错；
- 仅 CPU 环境可运行；
- 输出目录内无多余大文件。

## 11. 版本和变更管理

- `schema_version` 保持 `1`，只做向后兼容的增量字段；
- 任何删除/重命名字段或改变单位语义，都需要升级主版本并同步修改 `normalize.py`、`report.py` 和前端；
- 模型版本、数据版本、校准版本分别记录，不把三者混成一个“版本号”；
- 接口变更必须附带契约测试和迁移说明；
- 公开接口冻结后，算法迭代只允许通过模型产物和配置开关控制，不在模型代码里偷偷改变输出结构。

## 12. 待确认清单

接口实施前必须向组委会/队友确认：

1. 官方提交文件名、字段、单位、时间格式和排序；
2. 官方是否读取 `predictions.json`，还是只接收 CSV/平台文件；
3. 5 个目标网格坐标和网格编号；
4. 场强是 5 分还是 10 分折算；
5. `S` 与未知源列表；
6. `L_pred` 与轨迹 ID 规则；
7. 占用度的窗口定义和源级聚合方式；
8. 轨迹二维/三维及时刻要求；
9. 是否允许模型/权重在离线环境加载，是否需要随包提交；
10. 官方输入目录是否固定使用现有 `history` CSV 结构。

确认前，接口实现只应完成兼容层和校验逻辑；不要在“猜测的官方格式”上训练最终提交模型。
