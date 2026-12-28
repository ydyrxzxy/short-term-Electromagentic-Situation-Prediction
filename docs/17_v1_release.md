# 短时电磁态势预测 V1.0.0 竞赛联调版

V1.0.1 比赛版新增独立入口。用 `python -X utf8 engine/matchday.py .\input` 运行，或解压 Windows x64 离线包后把本轮目录拖到 `02_比赛预测.cmd`。请先阅读 `docs/windows_match.txt` 和 `docs/25_match.md`。以下命令保留原有的联调默认配置。

运行 `.\run_task3.cmd .\input rc34` 使用 V1.1 RC3.4。默认仍为 V1.0。请确认运行摘要中 `utility_loaded` 为 true，检查 `disabled_models`、`runtime_fallbacks` 和 `drift_tracks`。有真实分钟记录时可提供 `occupancy_minutes.json`，未知分钟填 `null`。仅有汇总值时沿用原有预测。训练、代理分和限制见 `docs/24_rc34.md`。

运行 `.\run_task3.cmd .\input rc33` 对照 V1.1 RC3.3。检查运行摘要中 `resolution_loaded` 和 `transfer_loaded` 均为 true，查看 `identity_tracks`、`disabled_models`、`runtime_fallbacks`。尽量保留真实分钟记录及时间戳。模型可在部分历史缺失时预测，输入仅有汇总值时保持原有单值流程。训练、实测与分场景限制见 `docs/23_rc33.md`。

运行 `.\run_task3.cmd .\input rc32` 对照 V1.1 RC3.2。检查 `transfer_loaded`、`departure_tracks` 和回退记录。分钟级占用度需要真实连续的十分钟历史，单值输入保持 RC3.1 的独立汇总预测。场强单位与标定、分设备复测和限制见 `docs/22_rc32.md`。

运行 `.\run_task3.cmd .\input rc31` 可对照 V1.1 RC3.1。检查摘要中 `correction_loaded` 是否为 true，`corrected_tracks` 记录调整过的轨迹。此版本还校准连续十分钟的场强和占用度。随州九个计划时段的轨迹分小幅提升，场强与占用度分数持平。分场景结果与回退说明见 `docs/21_rc31.md`。

对照新增的连续转弯和断测恢复模型时，运行 `.\run_task3.cmd .\input rc3`。检查 `recovery_loaded` 是否为 true，`recovery_tracks` 显示切换轨迹。RC3 对单值占用度取消了跨源调整。完整历史计划时段回放仍与默认版持平。详见 `docs/20_rc3.md`。

默认联调使用 V1.0。对照短期轨迹修正模型时运行 `.\run_task3.cmd .\input rc2`，检查摘要中的 `near_term_loaded` 和 `near_term_tracks`。使用 `.\run_task3.cmd .\input v11` 可复测上一个候选版。实测计划时段三版持平，详见 `docs/19_rc2.md` 和 `docs/18_v11_candidate.md`。

V1.0.0 为本地软件版本。默认入口完成五分钟预测、结果检查和压缩包导出。已在随州开发数据和模拟数据上验证。当前没有独立赛事真值、绝对场强标定或平台成绩。

## 现场运行

1. 在 Windows 安装 Python 3.12，在解压目录执行以下两条命令。使用已有环境时确保 NumPy 和时区数据可用。默认预测在 CPU 上运行。
2. 把包含 `field.json`、`occupancy.json`、`track.json` 的当轮历史目录拖到 `run_task3.cmd`。无参数启动优先找 `input`。目录缺失时可运行随包演示，目录存在但文件不全时会报错。演示输出禁止用于比赛。
3. 检查新建的 `outputs/run_*/运行摘要.json`，确认起报时刻、输入数量、警告和模型状态。每次只使用本轮的 `official/pred_field.json`、`official/pred_occupancy.json`、`official/pred_track.json`。同一目录上级的 `task3.zip` 只含这三个文件。按平台要求决定上传形式。
4. 如果同时提供 `signals.json`，还会生成含四份原始重建文件和三份预测的 `combined.zip`。上游文件需要相应任务团队核验。程序不会自动上传。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy tzdata
```

### 主备切换

下面三条命令按需选一条。默认用于联调。需要排查权重问题时用稳健版，需要对照早期算法时用 V0.8.1。每次生成新目录，保留各次输出。

```powershell
.\run_task3.cmd .\input
.\run_task3.cmd .\input robust
.\run_task3.cmd .\input baseline
```

`engine/launch.py` 支持 `--profile default`、`--profile robust` 或 `--profile baseline`。也可以用 `--config` 单独指定文件。启动器、`ctp3 predict` 和 `run_predict` 识别无 manifest 的正式历史 JSON 后都默认启用 V1.0 严格模式。旧 CSV 和带 manifest 的输入沿用各自原来的入口默认值。

在运行摘要中核对 `demo_input` 为 false、`config_file` 为所选文件。默认版 `selector_tasks` 应为 `occupancy` 和 `track`，表示已加载可用模型，是否采用预测还取决于历史质量。`fallback_used` 为 true 时检查 `disabled_models`、`runtime_fallbacks` 和 `warnings`。`track_points` 只统计未来点，`submitted_track_points` 含每条轨迹的起报边界。

命令行运行时输出目录必须尚未存在。跨时区的独立起报时间可用带时区的 ISO 时间作为 `--origin` 参数。请在上游截断历史，禁止混入未来位置。

```powershell
.\.venv\Scripts\python.exe -X utf8 -I -B engine/launch.py --history input --config configs/official_pipeline.json --output outputs/case01
```

五网格各需十个历史值，预测输出五个分钟值。每个源输出一个未来五分钟的占用度百分数。每条轨迹保留起报边界和之后每五秒一个点，共 61 点。可选输入为 `track_candidates.json` 及二选一的 `occupancy_minutes.json` 或 `channel_samples.csv`。辅助数据只用起报前的真实观测。具体格式及单位换算要求见仓库内 `docs/13_task3_verification.md`。缺少标定时保留原尺度，不把接收机电平直接转换为绝对场强。

## 配置与回退

| 配置文件 | 用途 |
|---|---|
| configs/official_pipeline.json | 默认。轨迹分时段选择，分钟占用度模型，原有五网格稳健预测 |
| configs/challenger_v11.json | V1.1 RC1，对照实验使用，另需 v11_motion.json |
| configs/robust_v1.json | 无学习权重，保留驻留检查、周期匹配和高度处理 |
| configs/performance_v1.json | 同时启用三项学习模型，仅用于对照。桌面案例场强参考分由 9.8 降至 9.2 |
| configs/baseline_081.json | 冻结的 V0.8.1 预测配置，供同口径回放 |

`configs/v1_selectors.json` 与配置同目录。启动时校验 SHA-256，缺失或不匹配时退回稳健算法。诊断清单 `manifest.json` 记录模型校验值、启用任务、回退状态和输入指纹。原始实测数据与实验逐点误差不进入发布包。

轨迹使用静止、匀速和高机动三种模式的交互多模型滤波，比较末位置、阻尼外推、线性外推、相似历史路径与基准。按 0～30、30～90、90～180、180～300 秒预测相对得分。按时长检查历史中的不重合目标区间，至少两段支持且有足够增益才允许切换。累计不足 60 秒的干预取消。衔接处平滑并限速。多次返回驻留点的特殊保护依赖真实停留时长、离开及返回证据。高度仅在 0～200 米内、近期趋势满足留出检验时阻尼外推。随州高度存在大量异常负值，实测结果仅评价水平距离。

占用度只有一个摘要时沿用原方法。连续十分钟历史才启用学习选择器，候选包括原有预测、近期水平、均值、阻尼变化和按开关持续时间推断的状态模型。校正达到三个百分点时保留原有预测。基于单个汇总值的经验先验在 29 日逐源代理得分由 2.625 降至 2.375，已排除。

## 联调版修复与复测

保留原版 V1.0 的模型权重和任务选择。默认版与稳健版共用以下保护。V0.8.1 保留原预测算法。输入标识和打包检查适用于三种配置。

- 末次定位在 10 秒内跳出可达范围、超过 100 米且超过限速距离的 1.5 倍时，要求之前连续四段可靠，才剔除这一个点。保留持续换站和已确认的多源换站。在 `diagnostics.json` 查看 `track.rejected_terminal_ids` 和 `track.delayed_observations_s`。
- 首段按提交的五秒间隔限速。断测后只有已确认的直线运动才允许按需插算起报位置，单独存为 `origin_estimate`。保留实测的 `last_observed`。遇到突然加速返回旧驻留点时，用近期可信速度约束第一步。历史同一时刻的相同记录只算一次，有冲突的时刻退出历史验证。
- 对疑似错误返航，使用最近 105 秒内的长间隔位移估计速度，保留末 20 秒检验。只有拟合段和检验段均有足够一致的观测、近程预测与当前运动方向冲突时才修正，之后逐渐回到原预测。
- 分钟占用度少于两个有效值或最后两个分钟值均缺失时，该源退回汇总。非法百分比仍会报错。单个源的选择器失效时保留基础预测，单条轨迹数值求解失败时保持最近可信位置，高度预测失败时使用近期中位数。故障按源记录。
- 支持 `source_id`、`trajectory_id` 和 `id`，保留数字 0。打包前检查轨迹身份、坐标及时间格式与输入一致。

下表与原版 V1.0（`bae1a79`）对比，除首行外均为水平轨迹分，满分 5 分。详细结果在 `docs/v1_integration_metrics.json`。随州数据用于研发，不能据此推断赛事分数。

| 同口径测试 | 原版 V1.0 | 联调版 |
|---|---:|---:|
| 九个计划时段三项代理分，满分 20 | 19.0321 | 19.0321 |
| 另六台设备计划时段 | 4.06325 | 4.06620 |
| 134 条非拟合轨迹，原始 | 4.35371 | 4.35403 |
| 提前起报 | 4.13996 | 4.13958 |
| 随机缺失 30% | 4.34713 | 4.34690 |
| 末段断测 60 秒 | 4.06648 | 4.06581 |
| 10 米噪声 | 4.20903 | 4.21003 |
| 随机跳点 | 4.27182 | 4.27380 |
| 每十条抽一条 | 4.13738 | 4.13790 |
| 末点随机方向偏移 800 米 | 3.97222 | 4.31724 |
| 原模拟集 3,000 条 | 2.64300 | 2.66205 |
| 追加模拟集 3,000 条 | 2.66635 | 2.68652 |

八种压力条件共用同一批轨迹，扰动只加在历史侧，缺失目标仍计零。提前起报、随机丢点和末段断测有小幅下降。模拟追加集由 `verify_v1.py` 加 `--seed-offset 3000000` 生成，首个种子为 8000000。其第 10 百分位由 0.03367 提高到 0.05619，仍很低。频繁切换定位并持续移动时均分仅 0.47314。追加集与原模拟集使用同一生成器，仍需新采集批次验证。八场端到端复测分项汇总与原版一致。

## 原版训练与验证结果

训练只使用 27、28 日数据。原设备组为 33、42、43、52、54，另六台设备不参与轨迹模型拟合。29 日、额外设备及交叉组合分别报告。这些分组结果已用于研发决策，同批次不能作为独立盲测。详细数字见 `docs/v1_metrics.json`。

- 轨迹选择器训练生成 14,000 条模拟轨迹。过滤静止、缺少有效运动和未来标签不足的样本后，10 条实测序列提供 45 个滚动样本，模拟样本 4,059 个。每条实测序列权重均分给其滚动样本。模型为 32 棵极端随机树，推理只需 NumPy。初版无保护时原计划轨迹降至 4.2069，加入历史验证并限制短时切换后恢复至 4.2569。
- 从数据源 4 每个接收机、频率、带宽组合中提取不重叠的 15 分钟窗口。29 个训练时段提供 9,226 条电平和 9,218 条占用度完整序列。仅覆盖连续检出的信道，有选择偏差。29 日 7 个时段的 2,078 条信道中，默认占用度得分由 4.1978 提至 4.2040。按时段有放回抽样 5,000 次的差值 95% 区间约为 −0.0065 至 +0.0163，证据不足以证明稳定提分。
- 两份 RTK 原文件中，四组验证合计 13 条无历史轨迹在对应起报前 600 秒均无同设备记录。保留在计分分母中，无依据补轨不启用。严格导出再读回，按参考时刻插值，缺失点计零。

| 回放口径 | V0.8.1 | V1.0.0 |
|---|---:|---:|
| 原设备九个计划时段，三任务按分项汇总 | 19.0321 / 20 | 19.0321 / 20 |
| 原设备计划时段轨迹 | 4.2569 | 4.2569 |
| 原设备额外时段轨迹 | 4.04875 | 4.04875 |
| 另六台设备计划时段轨迹 | 3.96175 | 4.06325 |
| 另六台设备额外时段轨迹 | 4.519 | 4.519 |
| 日期和设备同时变化的轨迹子集 | 4.50385 | 4.50385 |
| 3,000 条新种子模拟轨迹 | 2.49962 | 2.64300 |

另六台设备计划时段改善来自一条回到驻留点的轨迹。超过 300 米的已匹配点从 1,213 减到 992，另有 402 个缺失点。对实测回放，树模型未单独提高轨迹折算分。模拟测试有 208 条改善、20 条下降，往返和短暂停留再出发两类均分略降。134 条非拟合轨迹的七种条件包括原始、提前起报、随机缺失 30%、末端中断 60 秒、10 米噪声、随机跳点和每十条抽一条。各条件均分持平或提高，各次试验共用原数据，不能合并当成独立样本。

## 端到端演练与验收边界

从八个输入齐备的计划时段按历史可见性排序，各取五条连续接收电平序列模拟网格，经过正式入口打包并重新读取 ZIP 评分。这里只验证代理值和格式，五条序列不对应官方五个物理网格。与九时段报告的参考集合不同。

| 输入 | 分项汇总 | 逐场平均 | 逐场 P10 | 最低 |
|---|---:|---:|---:|---:|
| 三份历史 JSON，十分钟占用度汇总 | 18.2566 | 18.1795 | 16.9679 | 16.2709 |
| 增加分钟占用度 | 19.1697 | 19.1378 | 17.7384 | 17.2834 |

两版在这八场的折算分相同。标准输入尚未达到规划的 18.70 平均目标与 17.50 的 P10 目标。分钟输入提高了信息量。第三题默认算法无法补足未知历史和真实标定。桌面样例仅有 120 秒轨迹参考，两版本地折算都为 19.1562。Windows 本机演示输入连续 20 次独立进程运行，平均 0.393 秒、P95 0.414 秒，三个预测 JSON 哈希一致。计时包含启动、写文件和打包，未包含比赛平台上传。

## 复测与训练

使用 Python 3.12，独立训练环境安装 `requirements-training.txt`。以下命令在 GPU22 的 Linux 项目根目录运行。先按 `docs/16_selector_training.md` 从原始目录生成四组数据并完成 round1，作为输入清单与校验依据。选择新的 D 目录。复现实验时保留初始数据的文件字节与分组记录。旧神经网络测试另需 PyTorch。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts
export DATA=/data/Disks/ElementsSE/随州电磁态势实验数据
D=outputs/retrain
python scripts/train_v1.py --data "$D/data" --run "$D/round1" --out "$D/v1"
python scripts/radio_windows.py --root "$DATA" --output "$D/radio/windows.csv"
python scripts/train_radio.py --source "$D/radio/windows.csv" --out "$D/radio_fit"
python scripts/fit_summary.py --data "$D/data" --radio "$D/radio/windows.csv" --out "$D/snapshot.json"
python scripts/assemble_v1.py --run "$D/v1" --radio "$D/radio_fit" --out "$D/profiles"
python scripts/validate_selectors.py --data "$D/data" --run "$D/profiles/release" --out "$D/eval"
python scripts/verify_v1.py --config-path "$D/profiles/release/experimental.json" --data "$D/data" --root "$DATA" --radio "$D/radio/windows.csv" --output "$D/verification.json"
python scripts/stress_v1.py --data "$D/data" --output "$D/stress.json"
python scripts/rehearse_v1.py --data "$D/data" --output "$D/rehearsal"
```

最后两项使用仓库内正式配置。新权重位于 profiles/v1_selectors.json，需与对应配置中的校验值一同更新。正式发布前仍需新采集批次、官方逐源真值和网格标定验证。
