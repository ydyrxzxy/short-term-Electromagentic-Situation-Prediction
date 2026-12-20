# 短时电磁态势预测

> 电磁态势数据智能处理竞赛 · 第三题
>
> **当前阶段：无官方数据条件下能做的工程与算法工作已完成到可验证版本，官方数据尚未接入。** 已冻结 legacy baseline，完成统一适配器、三任务评分器、场强/占用度/轨迹三个轻量学习模型与回退引擎、时间分段验证、模型验证门控、统一 CLI/文件契约、通用提交包导出和自动化 smoke；下一步用官方数据重训、复评并接入官方提交模板。

- 本地工作目录：`D:\电磁态势预测`
- Git 仓库：<https://github.com/ydyrxzxy/short-term-Electromagentic-Situation-Prediction>
- 远程分支：`origin/main`

## 题目概述

在组委会指定的 `1 km × 1 km × 200 m` 区域内，基于历史时序电磁态势数据与辐射源活动规律，预测未来 5 分钟：

1. 区域网格化场强；
2. 频谱占用度变化趋势；
3. 辐射源运动轨迹。

第三题满分 20 分：场强预测 10 分、频谱占用度预测 5 分、辐射源运动轨迹预测 5 分。另有“任务结果提交时间”10 分，按提交先后排名。决赛最终成绩 = 系统数据分析性能 90% + 现场答辩 10%。

## 本阶段已完成

- [x] 克隆 Git 仓库并绑定 `origin/main`
- [x] 建立目录骨架和 `.gitignore`
- [x] 整理赛题要求、评分口径和待确认问题
- [x] 盘点已有参考材料与归档数据的使用边界
- [x] 检查本机 Python、PyTorch、GPU 与磁盘环境
- [x] 完成第三题总体技术方案和接口契约
- [x] 完成第三题竞赛最大化方案 v2（满分/提交速度/评分对齐）
- [x] 审计已有第三题交付代码与三份权重，明确其作为 legacy baseline 的定位和使用边界
- [x] 完成首次基线运行：场强/轨迹离线结果复现、18 项契约测试通过、占用度接口冒烟
- [x] 将基线代码、权重、缓存、日志、审计材料、原始材料与复现结果冻结归档到 `baseline/`
- [x] 实现第三题统一输入适配层（legacy CSV / 带 manifest 的官方交接包）
- [x] 实现三任务官方口径本地评分器和边界测试
- [x] 实现场强、占用度、轨迹的“锚点/趋势/运动基元 + 轻量学习残差”预测引擎
- [x] 实现模型训练、验证集门控和 checkpoint 元数据
- [x] 实现统一 `ctp3` CLI、输出 JSON/CSV、manifest 与 diagnostics
- [x] 增加按时间顺序的训练/验证切分，避免随机切分造成相邻窗口泄漏
- [x] 修复轨迹在零间隔时被错误限速的问题，并增加恒加速度运动基元
- [x] 实现通用提交包导出（CSV/JSON/manifest/校验和）及 dBV/m 校准门禁
- [x] 完成合成数据全流程 smoke 和提交包生成；当前 28 项单元测试全部通过

## 尚未开始

- [ ] 确定官方提交格式、5 网格/逐源口径与评分细节
- [ ] 接入 202 GB 原始数据和第三题真值，实际训练并验证模型
- [ ] 用官方数据重跑场强/占用度/轨迹训练与模型选择
- [ ] 确认官方提交模板并接入平台（当前只保证通用提交包，不冒充官方模板）
- [ ] B/S 集成与现场答辩材料

## 仓库结构

```text
.
├─ README.md
├─ .gitignore
├─ baseline/         # 冻结的 legacy baseline：代码、权重、缓存、日志、审计、结果
├─ configs/          # 配置样例；模型路径由本地/外部数据盘提供
├─ data/             # 数据说明；原始数据不提交
├─ docs/             # 赛题、方案、接口、审计、基线报告与仓库说明
├─ models/           # 模型说明；权重不提交
├─ scripts/          # 合成数据、smoke 与训练/评测脚本
├─ src/ctp3/         # 适配器、引擎、模型、训练、服务、CLI 与评分器
└─ tests/            # 单元测试与接口契约测试
```

## 数据与版本边界

- 原始数据约 202 GB，不进入 Git。
- 新方案产生的模型权重、运行产物、日志和中间数组默认不进入 Git。
- `baseline/weights/`、`baseline/*.npz`、`baseline/results/` 是冻结基线的明确例外，已在 `.gitignore` 中放行。
- `data/`、`models/` 仅保留说明文件；大文件放外部数据盘，通过配置或环境变量接入。
- 已有的小规模归档数据可用于接口验证和 smoke test，不替代官方训练集、验证集和测试集。

## 本机环境摘要

- Python：`D:\python3\python.exe`，版本 `3.14.10`
- PyTorch：`2.15.0+cpu`，当前不可用 CUDA
- SciPy：`1.18.1`（本轮为轨迹官方评分测试安装）
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，8 GB 显存
- 磁盘：D 盘剩余约 48.3 GB，C 盘剩余约 59.1 GB
- Git 身份已配置，远端仓库已绑定

> 开发正式开始时，需要确认可用的 CUDA PyTorch 版本及必要的训练依赖。202 GB 原始数据无法放入当前 D 盘剩余空间，应提前准备外置硬盘或网络数据盘。
> 运行旧基线评测时，如遇 Windows 默认 GBK 解码问题，设置 `PYTHONUTF8=1`；交付代码未做修改。

## 快速运行与验证

当前实现只依赖 Python、NumPy、PyTorch 和 SciPy；不引入新的重型依赖。以下命令在仓库根目录执行。

```powershell
$env:PYTHONPATH = "D:\电磁态势预测\src"
$env:PYTHONUTF8 = "1"

# 1. 合成数据：生成 -> 训练三个模型 -> 预测 -> 本地评分
& "D:\python3\python.exe" scripts\smoke_pipeline.py --root data\smoke_pipeline --fresh

# 2. 单元测试
& "D:\python3\python.exe" -m unittest discover -s tests -v

# 3. 单独运行预测（示例输入为 smoke 生成的数据）
& "D:\python3\python.exe" -m ctp3.cli predict `
  --history data\smoke_pipeline\history `
  --output data\manual_run `
  --config data\smoke_pipeline\config.json `
  --submission data\manual_submission `
  --evaluation-id manual-001

# 4. 对预测结果做本地评分
& "D:\python3\python.exe" -m ctp3.cli score `
  --task field `
  --predictions data\manual_run\predictions.json `
  --truth data\smoke_pipeline\history\truth.json
```

当前实现的验收结果（仅代表合成数据闭环，不代表官方成绩）：

- 单元测试：28/28 通过；
- 合成 smoke：模型门控按任务独立判断；最新一次运行中场强模型启用，占用度与轨迹模型被门控禁用并分别回退到逐源统计和运动基元；三个任务回退/模型组合分别得分 10/10、5/5、约 4.998/5；固定训练种子后两次 smoke 的模型损失和门控结果一致；
- 模型和回退路径均可审计：每个输出点带 `basis`，manifest 记录模型哈希、门控状态、禁用原因和警告；
- 输入中没有模型权重时，引擎仍可走 L0/L1 回退；配置了权重但权重文件不存在时，服务以退出码 4 明确失败，避免静默降级；
- 官方场强提交要求 `dBV/m`；提交导出器拒绝非 `dBV/m` 或未校准的场强，`--require-calibrated` 会在推理阶段提前拒绝；
- 提交包默认是通用 `generic` profile；组委会最终模板尚未拿到，不能把通用文件结构当作最终官方格式。

## 相关文档

- [赛题与评分口径](docs/01_task_and_scoring.md)
- [数据与开发环境](docs/02_data_and_environment.md)
- [开发计划与验收清单](docs/03_development_plan.md)
- [第三题总体技术方案](docs/04_third_task_solution.md)
- [第三题接口契约与集成方案](docs/05_interface_contract.md)
- [第三题竞赛最大化方案 v2](docs/06_competition_max_strategy.md)
- [已有第三题交付代码审计与基线策略](docs/07_existing_code_audit.md)
- [首次基线运行报告](docs/08_baseline_run_report.md)
- [仓库内容说明（新方案与基线）](docs/09_repository_content_guide.md)
- [基线包说明与运行方式](baseline/README.md)
- [第三题实现状态与运行说明](docs/10_implementation_status.md)
- [提交适配器与导出契约](docs/11_submission_adapter.md)

## 下一步

1. 将 202 GB 原始数据接入外置/网络数据盘，并在 `configs` 中配置数据根目录；
2. 用官方数据按轮次重新训练三个模型，记录数据版本、种子和官方口径指标；
3. 向组委会和队友确认 5 个评分网格、未知辐射源数量 `S`、`L_pred`、提交模板、评分公式、单位口径和提交次数规则；
4. 根据官方模板扩展提交适配器并做平台前最终验签；
5. 将同一套接口接入 B/S 系统，补齐现场答辩与可复现实验记录。
