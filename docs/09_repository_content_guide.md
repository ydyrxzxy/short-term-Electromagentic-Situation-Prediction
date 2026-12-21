# 仓库内容说明（新方案 + 基线）

> 本文件是 2026-12-20 归档后的总入口说明：解释仓库里有什么、新方案与基线分别在哪、如何运行、哪些内容不能用于最终提交。
>
> 项目：电磁态势数据智能处理竞赛 · 第三题（短时电磁态势预测）
>
> 当前阶段：**v2 竞赛方案已进入代码实现，第三题在合成数据上完成端到端闭环；legacy baseline 已冻结并复现；官方数据与提交模板尚未获取。**

## 1. 一句话定位

- **新方案**（`src/ctp3/`、`docs/04`、`docs/06` 等）：面向满分和高分指标的“主路线”，代码骨架、模型和闭环已实现，官方数据训练仍待完成。
- **基线**（`baseline/`）：2026-12-08 交付的已有第三题工程，**能跑通、可保底、可做对照**，但只满足白皮书的部分要求。
- **结论**：比赛以新方案为主，基线为 fallback；不要把基线直接当作最终答案。

## 2. 仓库目录总览

```text
.
├─ README.md                         # 项目总览与当前状态
├─ docs/
│  ├─ 01_task_and_scoring.md         # 第三题要求与评分口径
│  ├─ 02_data_and_environment.md     # 数据与环境盘点
│  ├─ 03_development_plan.md         # 开发计划与验收清单
│  ├─ 04_third_task_solution.md      # 总体技术方案（场强 / 占用度 / 轨迹）
│  ├─ 05_interface_contract.md       # 接口契约与集成方式
│  ├─ 06_competition_max_strategy.md # v2 竞赛最大化方案
│  ├─ 07_existing_code_audit.md      # 基线代码审计与使用边界
│  ├─ 08_baseline_run_report.md      # 首次基线运行报告
│  ├─ 09_repository_content_guide.md # 本文件
│  └─ 10_implementation_status.md    # 实现状态、模块地图与运行说明
├─ baseline/                         # 冻结的第三题基线包
│  ├─ README.md                      # 基线包说明与运行命令
│  ├─ *.py                           # 29 个源码文件
│  ├─ weights/                       # 26 个检查点（最终用 3 个）
│  ├─ data_*.npz                     # 3 个小型输入缓存
│  ├─ 训练测试结果_*.txt              # 训练/测试历史日志
│  ├─ 占用度窗口核查_*.txt            # 占用度窗口审计日志
│  ├─ results/                       # 2026-12-20 复现结果
│  ├─ 数据审计/                       # 场强核查、审计 JSON、HAROGIC 资料
│  ├─ 测试热力图/                     # 原始热力图目录
│  ├─ docs/                          # 原 README/交接/算法设计/迁移指南
│  ├─ reference/                     # 规则截图 + 原始 PDF/DOCX
│  └─ artifacts/                     # 原五格场强交付 zip
├─ configs/                          # 配置样例；模型路径由本地/外部数据盘提供
├─ data/                             # 数据说明；原始数据不提交
├─ models/                           # 新方案模型说明；新权重不提交
├─ scripts/                          # 合成数据、真实历史构建、smoke、训练/评测脚本
├─ src/ctp3/                         # 适配器、三任务引擎、模型、训练、服务、CLI
└─ tests/                            # 单元测试与接口契约测试
```

## 3. 新方案入口

按阅读顺序：

1. [赛题要求与评分口径](01_task_and_scoring.md)：先看每个任务的计分规则与待确认项。
2. [总体技术方案](04_third_task_solution.md)：场强的锚点+残差、占用度逐源状态建模、轨迹多假设运动模型。
3. [接口契约](05_interface_contract.md)：输入输出字段、时间语义、评分器接口。
4. [竞赛最大化方案 v2](06_competition_max_strategy.md)：评分对齐、提交分、5 网格仿真、P0/P1 计划。
5. [已有代码审计](07_existing_code_audit.md)：为什么基线只能保底。
6. [首次基线运行报告](08_baseline_run_report.md)：实际复现结果。
7. [基线包说明](../baseline/README.md)：基线文件清单与运行方式。
8. [实现状态与运行说明](10_implementation_status.md)：当前实现范围、命令、合成验收结果和剩余缺口。
9. [真实数据首轮运行报告](12_real_data_run_report.md)：基于 `F:\随州电磁态势实验数据` 的规范化、重训、验证和预测结果。

说明：`docs/` 中的方案已实现为 `src/ctp3/` 中的代码，并在人工合成数据上完成训练、预测、评分闭环；真实采集数据已完成首轮接入（`scripts/build_real_history.py`、`configs/real_pipeline.json`、`scripts/evaluate_real_models.py`），但官方 5 个评分网格、场强绝对标定、逐源占用标签和官方提交模板仍缺失，不能把当前结果当作官方成绩。`scripts/smoke_pipeline.py` 可复现合成闭环。

## 4. 基线包入口与运行

详见 [baseline/README.md](../baseline/README.md)。最小复现命令：

```powershell
cd E:\短时电磁预测\baseline
$env:PYTHONUTF8 = "1"
C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe test.py --checkpoint weights\field_20261119_100909_458043_receiver_delta.pt --data data_field_delta.npz --device cpu
C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe test.py --checkpoint weights\trajectory_20261119_100859_465397_v2.pt --data data_trajectory.npz --device cpu
C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe verify_whitepaper.py
```

已复现指标：

| 任务 | 结果 | 边界 |
|---|---|---|
| 场强 | 2,144 窗口；变化量 MAE 0.8414 dB（对照 0.9691 dB，降低约 13.2%） | 2/5 网格、87.5–108 MHz、相对变化，不是绝对场强 |
| 轨迹 | 418 窗口；ADE 256.9506 m、FDE 331.4835 m | 二维；原始 RTK 缺失；离 100 m 满分线较远 |
| 占用度 | 仅接口冒烟 | 缺原始 T7 `数据源1`/`数据源4`，未复现精度；且非逐源 |
| 契约测试 | 18/18 通过 | 不是比赛精度结论 |

基线包内还保留了：26 个权重、3 个缓存、12 份日志（其中 2 份占用度审计）、数据审计、规则截图、原始白皮书 PDF 和技术方案 DOCX。大日志用于追溯，不必逐份阅读。

## 5. 数据与产物边界

- **原始数据约 202 GB，不进入 Git**。仓库只有场强、频谱、轨迹三个小型 `.npz` 缓存。
- 基线 `.pt`、`.npz` 和 `results/` 是本仓库特意保留的冻结例外；`.gitignore` 已单独放行。**新方案产生的权重、日志、缓存仍按默认规则不提交。**
- 基线占用度需要原始 `数据源4` 与 `数据源1`；当前没有，所以完整精度不能复现。
- `比赛内容/` 的 14 张规则截图已规范为 `baseline/reference/competition_rule_screenshots/rule_01.jpg`–`rule_14.jpg`；原始截图语义保留，不被代码引用。
- `baseline/docs/` 中的原始文档来自 macOS 交付环境，可能含旧绝对路径，仅作来源记录。

## 6. 使用建议

1. **保底**：接口联调或提交前，用 `baseline/` 跑通场强/轨迹并生成兜底结果。
2. **主路线**：正式的场强、逐源占用度、轨迹预测按 `docs/04` 与 `docs/06` 实现，代码在 `src/ctp3/`；官方数据到位后用真实数据重训和复评，不要因为基线“能跑”就停留在基线。
3. **对照**：后续自研模型和基线用同一评分脚本比较；基线不是“差到没有价值”，它的数据审计与合规约束是有用的工程参考。
4. **合规**：不要把基线原样加一个接口就当成最终提交；白皮书对逐源占用度、5 网格绝对场强和预测区间有明确要求。

## 7. 版本与来源

- 基线来源：2026-12-07/08 交付的第三题代码与数据包；2026-12-20 本机复现并归档到 `baseline/`。
- 代码修改：只规范文件/目录名，未修改业务代码；新增 `baseline/README.md`、`requirements.txt`、`checksums.sha256` 与仓库级说明。
- 复现环境：Windows、Python 3.14.10、PyTorch 2.15.0+cpu、SciPy 1.18.1，CPU 运行。
- 官方数据、官方提交模板、官方评分器尚未获取；因此当前“新方案”仅在合成数据上完成闭环，官方成绩和最终提交形态尚不能视为已完成，基线指标也不是最终比赛成绩。
