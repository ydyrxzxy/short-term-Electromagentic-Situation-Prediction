# 短时电磁态势预测

> 电磁态势数据智能处理竞赛 · 第三题
>
## V1.0.1 比赛版

Windows x64 离线包解压后，先双击 `01_赛前自检.cmd`，再把当轮重建文件夹拖到 `02_比赛预测.cmd`。读取本轮 `运行摘要.json`，核对起报时间和源数量后，按平台要求提交 `task3.zip` 或 `official` 内三份预测。原始 IQ 需要先完成上游重建。

源码运行 `python -X utf8 engine/matchday.py .\input`。新入口默认使用比赛配置 `match`。原联调入口 `run_task3.cmd` 默认继续使用 V1.0.0。详见[现场操作](docs/windows_match.txt)、[比赛版验证与限制](docs/25_match.md)及[评测记录](docs/v101_metrics.json)。

## V1.1 RC3.4 候选版

运行 `.\run_task3.cmd .\input rc34` 对照本轮重训的候选模型。默认联调仍使用 V1.0。29 日自然缺测的通道占用度由 RC3.3 的 3.7743 提至 3.8077，63,000 条模拟轨迹均分由 2.2914 提至 2.4698。实测轨迹和八场打包演练得分与 RC3.3 持平。代理电平缺少绝对场强标定，极短历史和部分新频段仍有退步。详见 [训练与复测](docs/24_rc34.md) 和 [分组结果](docs/rc34_metrics.json)。

## V1.1 RC3.3 候选版

默认联调继续使用 V1.0。运行 `.\run_task3.cmd .\input rc33` 对照新模型。RC3.3 处理定位源冲突、断流后的起报位置和分钟数据缺失。63,000 条模拟轨迹的 37 类均分均高于 V1.0。九个实测计划时段的代理总分从 19.0321 增至 19.0338 / 20，与 RC3.2 持平。接收电平未经绝对场强标定，单条轨迹和部分扰动轮次仍有退步。详见 [RC3.3 训练与复测](docs/23_rc33.md) 和 [分组结果](docs/rc33_metrics.json)。

## V1.1 RC3.2 候选版

运行 `.\run_task3.cmd .\input rc32` 可对照新的跨设备预测模型。默认联调仍用 V1.0。沿用 RC3.1 的 29 日窗口，通道场强代理分从 9.7175 提到 9.7300，通道占用度从 4.2045 提到 4.2093，聚合频带占用度从 4.0873 提到 4.1084。原始接收电平缺少绝对场强标定。九个计划时段总分与 RC3.1 持平。详见 [RC3.2 训练与复测](docs/22_rc32.md) 和 [分组结果](docs/rc32_metrics.json)。

## V1.1 RC3.1 候选版

默认联调继续使用 V1.0。运行 `.\run_task3.cmd .\input rc31` 可对照转弯、定位跳点和分钟级无线电预测的新模型。随州九个计划时段的三项代理总分从 19.0321 提到 19.0338 / 20，场强和占用度分数持平，轨迹提升集中在一个目标。21,500 条新种子模拟轨迹的六组均分均高于 V1.0。跨设备回放未见提分。详见 [RC3.1 训练和复测](docs/21_rc31.md) 与 [分组结果](docs/rc31_metrics.json)。

## V1.1 RC3 候选版

竞赛联调默认使用 V1.0。运行 `.\run_task3.cmd .\input rc3` 可对照新增的持续转弯、断测恢复和逐源汇总占用度处理。与 RC2 同批比较，4,000 条模拟断测轨迹均分从 0.4121 到 0.8776 / 5。实测断测 180 秒时从 3.5811 到 3.6558，提升集中在同一时段的两条轨迹。完整历史的随州计划时段回放持平。详见 [RC3 训练与联调指南](docs/20_rc3.md) 和 [分组结果](docs/rc3_metrics.json)。

## V1.1 RC2 候选版

默认联调保持 V1.0。运行 `.\run_task3.cmd .\input rc2` 对照短期轨迹修正模型。与 V1.0 同批复测，9,000 条常规模拟轨迹从 2.7024 到 3.0007 / 5，4,000 条迁移模拟轨迹从 0.8653 到 1.0089 / 5。随州完整历史回放仍持平。查看 [训练与使用说明](docs/19_rc2.md) 和 [分组指标](docs/rc2_metrics.json)。

## V1.1 RC1 候选版

运行 `.\run_task3.cmd .\input v11` 进行对照。新模型在 4,500 条新种子模拟轨迹上从 2.6273 提升到 2.8697 / 5，随州完整计划时段与 V1.0 持平。默认入口保持 V1.0。查看 [使用与训练报告](docs/18_v11_candidate.md) 和 [配对复测结果](docs/v11_metrics.json)。

## V1.0.0 竞赛联调版

将包含 `field.json`、`occupancy.json` 和 `track.json` 的文件夹拖到 `run_task3.cmd`，输出位于本次新建的 `outputs/run_*` 目录。默认启用轨迹和分钟占用度选择器，权重随仓库提供。运行环境、配置切换、分组训练和现场检查见 [V1.0 使用与验证](docs/17_v1_release.md)。

在 PowerShell 执行 `.\run_task3.cmd .\input` 使用默认 V1.0。末尾加 `robust` 使用无权重稳健配置，加 `baseline` 使用 V0.8.1。现场先检查新目录里的 `运行摘要.json`，确认 `demo_input` 为 false、起报时间正确、警告和回退记录可接受。

随州九个计划时段三项代理折算 19.0321 / 20，另六台设备计划时段轨迹从原版 V1.0 的 4.06325 升至 4.06620 / 5。八场演练只有十分钟汇总占用度时约 18.26 分，有分钟历史时约 19.17 分。独立赛事数据和完整标定尚待取得。查看 [联调版复测](docs/v1_integration_metrics.json) 和 [原版结果](docs/v1_metrics.json)。

## 0.8.1 历史记录

0.8.1 增加分时段航向选择、定位冲突处理、周期占用度预测和五网格共同变化检验。随州 9 个计划时段按分项汇总折算为 19.03 / 20，有三项参考的 8 个时段中 5 个达到 19 分。另选设备的计划时段轨迹得分为 3.96 / 5。场强与占用度使用代理数据。运行时将含三份重建 JSON 的文件夹拖到根目录的 `run_task3.cmd`。输入约定、复测和评分限制见 [第三题运行与验收](docs/13_task3_verification.md)。

研发依据见 [竞赛性能与泛化能力优化方案](docs/15_competition_generalization_plan.md) 和 [首轮训练报告](docs/16_selector_training.md)。

下文记录上一版 0.3 的实验，旧分数和模型加载方式仅供对照。

## 0.3 历史记录

> **当前阶段：真实数据首轮闭环、官方 7-JSON 输入/输出适配和竞赛总软件接入均已完成；真实隐藏真值、场强绝对校准与逐源占用度口径仍需确认。** 已冻结 legacy baseline，完成统一适配器、三任务评分器、场强/占用度/轨迹三个轻量学习模型与回退引擎、时间分段验证、模型验证门控、统一 CLI/文件契约、官方 `pred_field.json`/`pred_occupancy.json`/`pred_track.json` 导出、官方口径本地评分器，以及 `t3.predict` / `t3.predict_official` 总软件接口。

- 本地工作目录：`E:\短时电磁预测`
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
- [x] 新增官方 7-JSON 输入适配（无 manifest 的案例目录）与 `official` 提交导出（`pred_field.json`、`pred_occupancy.json`、`pred_track.json`），保留输入时间/坐标风格
- [x] 新增官方口径本地评分器 `score-official`：场强 3/6 dB、占用度 3/5/10%、轨迹 100/300 m，支持 source_id 匹配和无 source_id 一对一匹配
- [x] 新增轨迹自适应 AR 分支：按每条轨迹的近期 hold-out 与持续化比较，稳定根+速度限幅后择优
- [x] 完成竞赛总软件 `t3.predict` 与 `t3.predict_official` 接口对接
- [x] 完成合成数据全流程 smoke 和提交包生成；当前 41 项单元测试全部通过

## 尚未完成

- [ ] 获取官方隐藏预测真值并做最终口径验证（当前本地评分使用案例 `pred_*` 参考，不能替代官方评分）
- [ ] 场强校准到 `dBV/m`，并补齐 5 个网格的场强真值
- [ ] 占用度改为逐辐射源口径（当前真实数据为接收机信道平均）
- [ ] 将最终 7-JSON 包提交到比赛平台并完成验签
- [ ] 现场答辩材料

已完成的关键接入：
- [x] 用 202 GB 随州原始数据重建三任务历史表并完成首轮训练、验证和预测
- [x] 与竞赛总软件完成第三题运行调度接口对接（`engine/launch.py` + `/api/run` 的 `t3.predict`）

## 仓库结构

```text
.
├─ README.md
├─ .gitignore
├─ baseline/         # 冻结的 legacy baseline：代码、权重、缓存、日志、审计、结果
├─ configs/          # 真实数据、官方 JSON 与轨迹增强配置
├─ data/             # 数据说明；原始数据不提交
├─ docs/             # 赛题、方案、接口、审计、基线报告与仓库说明
├─ engine/           # 竞赛总软件调用的第三题 launcher
├─ models/           # 模型说明；权重不提交
├─ scripts/          # 合成数据、真实历史构建、评测与 smoke 脚本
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

- 工作目录：`E:\短时电磁预测`
- Python：`C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe`，版本 `3.12.14`
- 训练依赖：仓库 `.deps/` 中已安装 CPU PyTorch `2.6.0+cpu`、SciPy `1.18.1`、NumPy `2.5.5`；运行前需把 `.deps` 加入 `PYTHONPATH`
- pandas：基础环境 `3.0.1`；matplotlib / scikit-learn / lightgbm 未安装
- CUDA：当前不可用（使用 CPU PyTorch）
- GPU：NVIDIA GeForce RTX 5060，8 GB 显存
- 磁盘：E 盘剩余约 370 GB
- Git：`origin` 已绑定；本机尚未配置 `user.name` / `user.email`

> 202 GB 原始数据位于 `F:\随州电磁态势实验数据`，不进入仓库。当前使用 CPU PyTorch；较新版本的 torch DLL 会被本机 Smart App Control 拦截，因此保留已验证可用的 `2.6.0+cpu`，不要直接覆盖升级。
> 运行旧基线评测时，如遇 Windows 默认 GBK 解码问题，设置 `PYTHONUTF8=1`；交付代码未做修改。

## 快速运行与验证

当前实现只依赖 Python、NumPy、PyTorch 和 SciPy；不引入新的重型依赖。本机依赖已安装到仓库 `.deps/`，以下命令把 `.deps` 和 `src` 一起加入 `PYTHONPATH`；不要覆盖升级 torch。以下命令在仓库根目录执行。

```powershell
$env:PYTHONPATH = "E:\短时电磁预测\.deps;E:\短时电磁预测\src"
$env:PYTHONUTF8 = "1"
$py = "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe"

# 1. 合成数据：生成 -> 训练三个模型 -> 预测 -> 本地评分
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" scripts\smoke_pipeline.py --root data\smoke_pipeline --fresh

# 2. 单元测试
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m unittest discover -s tests -v

# 3. 单独运行预测（示例输入为 smoke 生成的数据）
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli predict `
  --history data\smoke_pipeline\history `
  --output data\manual_run `
  --config data\smoke_pipeline\config.json `
  --submission data\manual_submission `
  --evaluation-id manual-001

# 4. 对预测结果做本地评分
& "C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe" -m ctp3.cli score `
  --task field `
  --predictions data\manual_run\predictions.json `
  --truth data\smoke_pipeline\history\truth.json

# 5. 真实数据闭环：重建规范化历史（读取 F: 原始数据）、验证模型、重跑预测
& $py -X utf8 scripts\build_real_history.py --data-root "F:\随州电磁态势实验数据" --out data\history_real
& $py -X utf8 scripts\evaluate_real_models.py --history data\history_real --config configs\real_pipeline.json --output outputs\real_eval.json
& $py -X utf8 -m ctp3 predict --history data\history_real --output outputs\real_pred_20260829_0205_v3 --origin 2026-08-29T02:05:00Z --config configs\real_pipeline.json

# 6. 官方案例 JSON：读取案例 -> 预测 -> 自动导出 official；再对样例参考做本地评分
& $py -X utf8 -m ctp3 predict --history review_inputs\案例_zip\案例 --output outputs\official_sample --config configs\official_pipeline.json
& $py -X utf8 -m ctp3 score-official --predictions outputs\official_sample\official --truth review_inputs\案例_zip\案例 --output outputs\official_sample\score.json
```

## 真实数据首轮结果（非官方成绩）

- 已接入 `F:\随州电磁态势实验数据`（约 202 GB）；`data/history_real/` 包含 83,006 行场强代理、1,485 行源级占用度、8,953 行轨迹；
- 三个模型均已重训并通过 Huber 验证门控；验证指标和限制见 [真实数据首轮运行报告](docs/12_real_data_run_report.md)；
- 预测原点 `2026-08-29T02:05:00Z` 的结果在 `outputs/real_pred_20260829_0205_v3/`：2 个场强网格 × 5 时距、4 个占用度源 × 5 时距、4 条活跃轨迹 × 60 点；
- 官方样例包已用 `configs/official_pipeline.json` 跑通，自动生成 `official/pred_field.json`（5 网格 × 5 值）、`pred_occupancy.json`（12 源）和 `pred_track.json`（4 条）；加入 AR 多阶集成后，把样例 `pred_*` 仅当参考时，本地检查为 field 9.2/10、occupancy 3.5/5、track 4.85/5、total 17.55/20，**这不是官方成绩**；
- 轨迹增加按轨迹近期 hold-out 选择的 AR 分支：样例上 AR 通过验证并优于持续化；真实 RTK 上 AR 多数不通过，自动回到 GRU/运动基元。当前真实轨迹仍受长期静止后突然机动、RTK 跳变影响，约 250 m 的 ADE 说明 5 分钟 100 m 阈值尚未在真实数据上稳定达到；
- 当前真实场强仍是未校准 `dBμV`（不是官方 `dBV/m`），只覆盖 2 个网格；占用度是接收机信道平均，不是逐辐射源；轨迹已过滤 35 条过期目标。

## 竞赛软件接口

竞赛总软件位于 `E:\竞赛软件`，第三题以配置项 `t3_package` 指向本目录；其「运行调度」通过
`engine\launch.py` 调用本项目的 `ctp3.service.run_predict`，接口名 `t3.predict`；官方 JSON 输入使用
`t3_official_package` / `t3_official_config`，接口名 `t3.predict_official`，每次运行生成独立的预测目录。
本地验证命令：`python -X utf8 -I -B engine\launch.py --history data\history_real --config configs\real_pipeline.json --output outputs\...`。
官方模块的真实历史仍来自随州数据时，场强 manifest 会明确标记 `uncalibrated`；官方 JSON 输入没有单位字段时，
export 会按配置单位 `dBV/m` 原样保留数值并写警告，不自动做 −120 dB 换算。

当前实现的验收结果（合成闭环/官方案例，不代表官方成绩）：

- 单元测试：41/41 通过；
- 合成 smoke：模型门控按任务独立判断；最新一次运行中场强模型启用，占用度与轨迹模型被门控禁用并分别回退到逐源统计和运动基元；三个任务回退/模型组合分别得分 10/10、5/5、约 4.998/5；固定训练种子后两次 smoke 的模型损失和门控结果一致；
- 模型和回退路径均可审计：每个输出点带 `basis`，manifest 记录模型哈希、门控状态、禁用原因和警告；
- 输入中没有模型权重时，引擎仍可走 L0/L1 回退；配置了权重但权重文件不存在时，服务以退出码 4 明确失败，避免静默降级；
- 通用提交导出仍强制 `dBV/m` 且 `calibrated`；`--require-calibrated` 会在推理阶段提前拒绝未校准场强；
- 提交支持 `generic` 与 `official` 两种 profile：`generic` 输出 CSV/JSON/manifest；`official` 输出组委会 7-JSON 中的三个 `pred_*` 文件（并可按 `submission.reconstruction_dir` 合并重建文件）；官方 profile 对没有单位字段的案例不强制标定门禁，但会保留并报告单位假设。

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
- [真实数据首轮运行报告](docs/12_real_data_run_report.md)
- [第三题实现状态与运行说明](docs/10_implementation_status.md)
- [提交适配器与导出契约](docs/11_submission_adapter.md)

## 下一步

1. 用比赛平台提供的隐藏真值/评分反馈验证 `pred_field.json`、`pred_occupancy.json`、`pred_track.json`，确认 `S`、`L_pred` 和字段细节；
2. 在真实数据上持续改进轨迹对“长期静止后突然机动”和 RTK 跳变的鲁棒性，并评估逐轨迹自适应选择；
3. 获取场强绝对校准因子/5 个评分网格，视需要统一真实数据与官方 dBV/m 口径；
4. 补齐逐源占用度标签，替换当前接收机信道代理；
5. 将同一套接口接入 B/S 系统，补齐现场答辩与可复现实验记录。
