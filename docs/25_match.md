# V1.0.1 第三题比赛版

**建议优先保留真实的逐源分钟明细。** 随州八场演练，附分钟信息时均分 19.1394 / 20，只有十分钟汇总值时为 18.1811。各窗口均分相对 V1.0.0 的提升约 0.0016。输入完备程度对这批数据的影响远大于版本差异。

## 现场使用

完整解压 Windows x64 包，先双击 `01_赛前自检.cmd`，再把本轮目录拖到 `02_比赛预测.cmd`。检查屏幕上给出的本轮路径、版本、起报时刻、源数和轨迹数。第三题的三个文件在 `official` 内，同级 `task3.zip` 只打包这三个文件。平台要求提交七份文件时，另核验上游内容后才用 `combined.zip`。不自动上传。详细步骤见[现场操作](windows_match.txt)。

现场入口默认采用 `match`，即 V1.0.1。上游需要交付本轮的 `field.json`、`occupancy.json`、`track.json`。可选的 `occupancy_minutes.json` 和 `channel_samples.csv` 只能提供一种。只有原始 IQ、视频、扫频或定位文件时，须先由上游完成网格场强、逐源占用度和轨迹重建。

原联调入口 `run_task3.cmd` 和 `official_pipeline.json` 仍按 V1.0.0 运行。用源码启动现场流程的命令如下。

```powershell
python -X utf8 engine/matchday.py --self-test
python -X utf8 engine/matchday.py .\input
python -X utf8 engine/matchday.py .\input --profile default
python -X utf8 engine/matchday.py .\input --profile robust --basic
```

- 每轮仅复制本轮指定输入，忽略已有的预测文件。拒绝重复 JSON 键、错误百分数、重复编号、混合时间轴、历史超时和明确声明为非 dBV/m 的电平输入。未写明单位时按原尺度预测，运行摘要提示上游核对标定。
- 0 到 600 的相对秒输入默认起报为 600 秒。ISO 时间会保留时区和小数秒，历史不足时仍应核对起报边界。显式 `--origin` 必须与本轮历史相符。程序无法凭无时间戳的网格和汇总百分数判断这些文件是否为同一场次。
- 先在同一磁盘的临时目录中预测，再复查压缩包 CRC、文件名、文件内容、源编号和 61 个轨迹点的起止时刻与间隔。输入变化或检查失败时不发布本轮目录。程序以本次打印的路径为准，不会覆盖旧轮次。
- 完整权重不可用时，自动尝试 V1.0.0，再尝试无学习权重的稳健版。回退须检查运行摘要。若辅助文件异常，可用 `03_稳健备用.cmd` 仅凭三个主文件运行。主文件无效时需要修复上游输入，不会拿假数据补足。

## 算法选择

使用已复训的 [RC3.4 权重](24_rc34.md)，这次重新组合预测策略，未引入新标签。训练窗口、增强试验及局限见该报告。

1. 五网格沿用 V1.0 的趋势和周期保护。只有前七分钟和前八分钟两个截点外推到已知尾段时都降低平均绝对误差，各自的 3 dB、6 dB 阈值命中数均不下降，且两次误差改善之和至少 0.5 dB，才允许树模型改动完整历史的电平预测。两次检验的尾段有重叠。同步网格的共同变化仍受原有验证约束。
2. 仅有单值时沿用 V1.0 的跨源估计。提供真实分钟信息时启用训练后的缺测预测与异常保护。随附案例直接启用完整 RC3.4 时，场强代理分 9.0、占用度 3.5。比赛版分别保住 V1.0 的 9.8、4.5。案例用于开发选择，轨迹参考仅覆盖 120 秒。
3. 轨迹采用验证过的变速、周期漂移、断测恢复和冲突定位处理。通过各阶段检查后才切换路径。配置加载省去对当前调用独占的已解析模型树的重复复制，外部传入的配置仍隔离。

## 现场可执行程序测试

使用解压后的 Windows x64 程序，每条记录均从新进程启动计时，含读取、预测、导出和压缩包检查。测试机上共 40 次，分别核对各组三个预测文件的 SHA-256，组内完全一致。三个启动脚本、缺主文件、损坏增强权重和损坏基础权重均已测试。计时不含上游重建和网络提交。

| 输入 | 次数 | 平均耗时 | P95 | 最大耗时 |
|---|---:|---:|---:|---:|
| 随附案例，5 个网格、12 个源、4 条轨迹 | 20 | 0.853 秒 | 0.883 秒 | 0.909 秒 |
| 模拟 10 条 1 Hz 轨迹、12 个源、5 个网格 | 20 | 0.994 秒 | 1.174 秒 | 1.511 秒 |

## 成绩及局限

以 V1.0.0 为基准。取 8 月 29 日八个互不重叠的起始时间，真实电平与占用度窗口共 10,448 个，均要求未来完整。通道、频带和电平有共用的原始观测，不能当成 10,448 次独立实验。29 日已用于开发回测，未参与树模型拟合。

| 分组 | 窗口 | V1.0.0 | V1.0.1 |
|---|---:|---:|---:|
| 接收电平 / 10，完整历史 | 2,104 | 9.7129 | 9.7182 |
| 接收电平，缺测历史 | 965 | 9.4394 | 9.4788 |
| 通道占用度 / 5，完整历史 | 2,104 | 4.1264 | 4.1597 |
| 通道占用度，缺测历史 | 957 | 3.7388 | 3.8077 |
| 频带占用度 / 5，完整历史 | 3,265 | 4.0374 | 4.0806 |
| 频带占用度，缺测历史 | 1,053 | 3.7303 | 3.7464 |

电平代表接收机读数变化，缺少真实网格绝对标定。完整历史的电平改进小于 RC3.4，保留更多 V1.0 预测以降低跨场景风险。频带聚合无法替代实际逐源发射记录。仅 1–3 分钟的 86 个频带窗口从 3.0581 降至 3.0233，80 个未见中心频率的完整频带窗口从 4.9250 降至 4.9000。缺测窗口用于检验预测引擎，正式网格文件仍需十个历史值。

- 63,000 条新种子模拟轨迹的加权均分从 1.67260 提至 2.45777 / 5。37 类均分在这批种子下均提高，逐条有 3,989 条退步。模拟运动规律与实际会有差异。
- 134 条未参与拟合的实测 RTK 轨迹由 4.35403 提至 4.35903，仅两条提高，其余持平。五个起报截点、四种断流时长和八个扰动组均分均提高，部分单条轨迹下降。
- 八场正式结构演练各运行两种输入，共 16 次。现场入口导出的三个预测文件逐字节等于配对评分回放的文件。八场仅代理五个已观测通道，未验证真正的空间场强。每场等权汇总如下。

| 占用度输入 | 基准均分 | 本版均分 | 本版 P10 | 本版最低 |
|---|---:|---:|---:|---:|
| 十分钟汇总 | 18.1795 | 18.1811 | 16.9717 | 16.2834 |
| 附分钟记录 | 19.1378 | 19.1394 | 17.7384 | 17.2834 |

内部均分 18.70、P10 为 17.50 的目标仅在有分钟记录的演练中达到。八场合并轨迹分 4.3889，100 米内命中率 79.88%，仍低于 4.40 与 85% 的目标。真实赛事场强、物理源标签以及平台验收结果均未知。

## 复核

[完整分组与校验记录](v101_metrics.json) 中 `simulation` 和 `receiver` 各列依次为 V1.0.0、RC3.3、比赛版。三列报告的 `wins_v1` 和 `losses_v1` 对应比赛版与 V1.0.0，`wins` 和 `losses` 对应比赛版与 RC3.3。模拟轨迹按数量加权。不同模型请在相同数据和种子下比较。

使用 Python 3.12、项目训练环境和 [RC3.4 数据准备](24_rc34.md)。下列命令需将 `NATURAL` 和 `REPLAY` 指向相应的分钟缓存及计划回放目录。

```bash
set -e
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1
D=outputs/verify101
C=configs/competition_v101.json
mkdir -p "$D/final"
python scripts/verify_periodic.py --candidate "$C" --stream 1 --out "$D/final/motion.json"
python scripts/verify_utility.py --cache "$NATURAL" --candidate "$C" --out "$D/final/receiver.json"
for suite in replay rehearsal rolling outages stress; do
    python scripts/verify_v11.py --reference configs/official_pipeline.json --candidate "$C" \
        --suite "$suite" --data "$REPLAY" --output "$D/$suite"
done
python scripts/verify_match_rounds.py --root "$D/rehearsal" --out "$D/roundcheck.json"
python scripts/report_match.py --root "$D" --out "$D/report.json"
```

Windows x64 离线程序在独立环境中使用 Python 3.12、NumPy 2.2.6、tzdata 与 PyInstaller 6.22.3 构建。构建时需有 `data/demo_input` 四个示例文件。测量或复查正式格式案例时，在项目环境中另用 `scripts/measure_match.py` 与 `scripts/check_match_archive.py`，将生成的 `timings.json` 和 `archive_checks.json` 放到汇总目录再运行报告脚本。

```powershell
python -m venv .venv-build
.\.venv-build\Scripts\python.exe -m pip install numpy==2.2.6 tzdata pyinstaller==6.22.3
.\.venv-build\Scripts\python.exe -I -X utf8 scripts/windows_match.py --out outputs/windows101
```
