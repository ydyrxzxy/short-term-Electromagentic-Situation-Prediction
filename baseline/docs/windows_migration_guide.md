# 短时电磁态势预测 · Windows 迁移指南

适用交接版本为 2026 年 12 月 3 日。先在项目的可写副本上复测随包权重，再决定是否重新训练。迁移不需要转换 `.pt` 或 `.npz` 的文件格式，也不需要复制 Mac 的 Anaconda 环境。以下 PowerShell 命令从项目根目录执行，示例盘符请换成本机实际位置。

**验证范围**　已在 macOS 的 `/opt/anaconda3/envs/pytorch_fixed/bin/python` 核对依赖，运行 `verify_whitepaper.py` 的 18 项检查，并用随包广播频段示例复核五格输出。留出轮次的指标取自随包实测报告。本文未在 Windows 实机运行，实机回归步骤见下文。

## 一、解包与安装

建议解包到较短的本地可写路径，如 `D:\EMContest`。保留 `weights`、`数据审计`、`测试热力图`、三个 `data_*.npz`、JSON 示例和根目录的历史结果 TXT。Mac 原始数据根目录为 `/Volumes/T7 Shield/随州电磁态势实验数据`。在 Windows 上定位到**直接包含 `数据源1` 至 `数据源4` 的文件夹**，例如 `E:\随州电磁态势实验数据`。单有项目压缩包时，仍可验证五格接口、回放接收电平及接收端占用度。

安装 Windows x64 的 Python 3.10 后，按以下命令建立独立 CPU 环境。Mac 核对版本为 Python 3.10.20、PyTorch 2.8.0、NumPy 1.26.4、SciPy 1.15.2 和 Matplotlib 3.10.8。项目主程序没有使用 `torchvision` 或 `torchaudio`。[PyTorch 2.8.0 官方安装说明](https://pytorch.org/get-started/previous-versions/#v280)

```powershell
Set-Location -LiteralPath 'D:\EMContest'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
py -3.10 -m venv .venv
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install numpy==1.26.4 scipy==1.15.2 matplotlib==3.10.8
& $py -m pip check
& $py -c "import sys,torch,numpy,scipy,matplotlib; print(sys.version,torch.__version__,numpy.__version__,scipy.__version__,matplotlib.__version__)"
```

`runtime.device_for('auto')` 会选择可用的 CUDA，否则使用 CPU。首次复测请显式选择 CPU。历史审计用的 `数据审计/场强核查/video_scan.py` 另依赖 OpenCV，仅在重做视频审计时安装。

## 二、用随包权重复测

下面四步可在没有 T7 的机器上执行。使用项目副本，因为 `test.py` 会在根目录创建或更新运行 TXT，场强分支也会写入 `测试热力图`。每条 Python 命令完成后查看退出状态和输出中的评估状态。

```powershell
$field = '.\weights\field_20261119_100909_458043_receiver_delta.pt'
$occ = '.\weights\occupancy_20261203_113536_806008_receiver_occupy.pt'
$daily = (Resolve-Path '.\数据审计\源4').Path
Get-ChildItem -LiteralPath $daily -Recurse -Filter 'data_*.zip' | Select-Object FullName

# 1. 单位、缺测、阈值边界和报告写入等回归检查
& $py .\verify_whitepaper.py

# 2. 使用合成示例检查五格接口，结果与热力图保存在单独的验证目录
New-Item -ItemType Directory -Force '.\win-check' | Out-Null
& $py .\predict.py --checkpoint $field --input '.\五格输入示例_仅接口.json' --output '.\win-check\field.json' --heatmap '.\win-check\field.png'
& $py -c "import json; x=json.load(open(r'win-check/field.json',encoding='utf-8')); assert x['minutes']==[1,2,3,4,5] and len(x['prediction'])==5 and all(len(row)==5 for row in x['prediction']); print(x['unit'],x['prediction'][0])"

# 3. 实测接收电平变化量回放，--data 为 NPZ 文件
& $py .\test.py --checkpoint $field --data '.\data_field_delta.npz' --split test --device cpu

# 4. 接收端占用度回放，同一参数 --data 此处为三个日期包所在的父目录
& $py .\test.py --checkpoint $occ --data $daily --split test --device cpu
```

| 检查项 | 同一组权重、缓存和划分在 Mac 上的参照结果 |
|---|---|
| 接口与规则 | 18 项通过。合成示例返回 `dBV/m`，5 行 × 5 列，第一个格子第 1 分钟约为 −81.6321。该示例只验接口。 |
| 接收电平变化量 | `G18_35`、`G78_75` 两格共有 2,144 个可起报窗口。五个分钟时距的 MAE 等权平均为 0.8414 dB，维持最后读数为 0.9691 dB。指定五格的绝对场强误差仍需独立场强真值。 |
| 接收端占用度 | 全频汇总候选、预测、可比均为 18 窗，后段平均覆盖率 91.44%，MAE 0.8925 个百分点。广播同频同带宽候选 828 窗、预测 455 窗、可比 350 窗，MAE 2.1536 个百分点。逐物理源的完整 300 秒基准仍缺。 |

窗口数、网格号、有效秒数和缺测标记应一致。显示位数内核对 CPU 浮点结果。逐项对照 `训练测试结果_20261119_100858_937121.txt` 的场强段和 `训练测试结果_20261203_113530_073772.txt` 的接收端占用度段，新报告应在终端打印并写入程序提示的 TXT。排查拷贝损坏时可运行 `Get-FileHash -Algorithm SHA256 -LiteralPath '.\data_field_delta.npz'`，随包原件为 `9ac6eef7312a38f2bc0b06df7b915c446309cbf74e9f0d708477c48a7c9b2cbd`。

## 三、需要接手者在 Windows 副本上适配的代码

| 位置 | 需要处理的差异及验收方法 |
|---|---|
| `dataset.py`、`prepare.py`、`train.py`、`test.py` | `ROOT` 已按脚本位置解析。将 `DEFAULT_DATA` 及 `test.py` 原始 RTK 评测中独立写死的 `/Volumes/...` 统一纳入原始数据根目录解析。建议支持命令行路径优先、环境变量其次。当前 `test.py` **没有** `--data-root`，需新增并传至原始时刻评测；现有 `--data` 在轨迹分支只覆盖 NPZ。先在拔盘情况下验证缓存诊断、原始时刻评测状态各自正确，再接盘验证原始 CSV 的读入。 |
| `test.py`、`runtime.py`、`receiver_experiment.py` | Mac 权重中的 `config.data`、`config.data_root`、`run_report`，以及历史 TXT 结构化记录中的 `checkpoint` 可能是 Mac 绝对路径。上节显式参数可做单权重复测。需批量复测和沿用同一运行报告时，为旧路径添加跨平台解析，将已识别的旧项目前缀映射到当前项目目录，将权重、缓存和报告分别定位。加载时验证权重身份与缓存摘要。新报告宜存项目相对路径。历史报告保留原件，操作副本；`--checkpoint` 和 `--run-report` 在当前 CLI 中互斥。 |
| `receiver_data.nested_archives`、`audit_occupancy.ancillary_files` | 外层 ZIP 用 Python `zipfile`，外层 RAR 的两个调用点都写死 `bsdtar`。在有 T7 的 Windows 机器上先用 `Get-Command bsdtar.exe,tar.exe -ErrorAction SilentlyContinue` 查找，再用 `--version` 识别实现并用真实 RAR 试读。若使用 `tar.exe`，确认它实际支持该 RAR 的 `-tf`、`-xOf`，包括中文成员名。改为共享的可配置程序路径；参数用列表传递，提取内容以二进制流写入。若改用 7-Zip，分别适配其列表及二进制提取接口。用三天内包的摘要与 CRC 作最终核对。 |
| `audit_field_data.py`、`数据审计/场强核查/`、`audit_occupancy.py` | 若要重做历史审计，替换脚本中的 `/Volumes/...`，并映射旧审计 JSON 保存的绝对路径。无 `encoding` 的 JSON/TXT 输出显式写 UTF-8。`wav_coverage` 当前对无时区的文件名时间直接调用 `.timestamp()`；应与 `dataset.TZ` 统一为 UTC+8 后再换算。用同一文件确认切换主机时区不会改变时间或分窗。 |
| `field_heatmap.py`、`runtime.py` | 热力图已使用 `Agg` 离屏渲染。可在字体候选中加入 Windows 常见的 `Microsoft YaHei`，缺中文字体时程序已有英文回退。结果 TXT 先写临时文件并关闭，再 `os.replace`，Windows 上应保证目标目录可写且文件未被其他程序独占。 |
| `dataset.save_sequences` | 正常保存已在关闭临时文件后替换目标。异常分支仍在文件打开时调用 `unlink`，Windows 上可能掩盖原始写入错误。将清理移至文件关闭后的异常处理，并验证保存失败时旧缓存仍可读。 |

迁移后从项目根目录和另一个工作目录各做一次单权重复测，检查数据读取、中文路径、报告归属和热力图的实际保存位置。`test.py` 无参数只选择最近一次含已完成任务的运行，12 月 3 日随包报告只包含接收端占用度；`--data` 是单个覆盖值，多任务使用不同数据时应逐权重测试，或让适配后的批处理按各自配置取数。

## 四、重训与完整原始数据

已有 Windows 工作副本可用以下两个入口复现广播接收电平及接收端占用模型的训练。每次训练创建自己的 `训练测试结果_*.txt`，训练内的留出测试归入同次 TXT。保留训练日志中给出的新权重路径，再用该权重做独立复测。

```powershell
& $py .\train.py --task field --architecture receiver_delta --data '.\data_field_delta.npz' --device cpu
& $py .\train.py --task occupancy --data-root $daily --device cpu
```

`$daily` 供接收端占用分支读取 `data_20260827.zip`、`data_20260828.zip`、`data_20260829.zip`，每个文件恰好一份。保留 `数据审计/source4_audit.json`，程序会核对历史帧数、行数及直方图。12 月 3 日的权重还核对各日期包 SHA-256。11 月的旧接收端权重记录外层档案摘要，复测它们需要原外层档案。占用度重训入口的 `--data-root` 必须传数据目录；给 `train.py --task occupancy` 传 `--data data_spectra.npz` 会进入另一条训练分支。

只有需要从原始数据重建缓存或复核原始记录时才挂接完整 T7。以下示例在原始根目录、RAR 读取已适配后执行，并为新缓存使用不同文件名。原权重回放仍应使用随包原始缓存，避免与重新生成文件的字节摘要混淆。

```powershell
$raw = 'E:\随州电磁态势实验数据'
Get-ChildItem -LiteralPath $raw -Directory
& $py .\prepare.py --data-root $raw --mode field_delta --step 5 --output 'win-check\data_field_delta_rebuilt.npz'
```

最终在 Windows 运行记录里注明解释器及依赖版本、数据来自随包副本或完整 T7、使用的权重和新 TXT 文件名。确认终端和 TXT 使用相同的观测分母、同一留出轮次和相同单位；缺未来观测的窗口应保留空值。上述验收可证明移植后的离线结果可复现。赛事平台导入、指定网格实测基准及逐源评测仍需各自的独立验证。
