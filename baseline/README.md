# 第三题基线包（legacy baseline，冻结版）

> 本目录是 2026-12-08 交付的“电磁态势融合重建与智能处理系统”中与第三题相关的代码、权重、数据缓存、日志、运行结果和原始材料，已于 2026-12-20 在本仓库冻结。
>
> **定位：legacy baseline。用于跑通接口、保底、对照和复现已有结论；不是最终竞赛方案。** 它没有达到白皮书第三题的完整验收口径，详见下方“已知边界”。

## 1. 目录结构

```text
baseline/
├─ README.md                         # 本文件
├─ requirements.txt                  # 基线运行依赖
├─ checksums.sha256                  # 冻结包校验和
├─ *.py                              # 第三题基线源码（29 个）
├─ weights/                          # 26 个检查点；最终使用的 3 个见下表
├─ data_field_delta.npz              # 场强接收电平变化量缓存
├─ data_spectra.npz                  # 通用频谱缓存
├─ data_trajectory.npz               # 轨迹缓存
├─ 训练测试结果_*.txt                 # 10 份训练/测试日志（含大文件）
├─ 占用度窗口核查_*.txt               # 2 份占用度窗口审计日志
├─ results/                          # 2026-12-20 本机复现结果
├─ 测试热力图/                        # 原交付热力图输出目录
├─ 数据审计/                          # 原始数据审计、场强核查与 HAROGIC 资料
├─ docs/                             # 原 README、交接总览、算法设计、迁移指南
├─ reference/
│  ├─ competition_rule_screenshots/  # 14 张规则截图
│  └─ original_materials/            # 原始 PDF 白皮书与技术方案.docx
└─ artifacts/
   └─ five_grid_field_bundle.zip     # 原五格场强代码/权重/热力图交付包
```

## 2. 最终使用的三份权重

| 任务 | 权重文件 | 架构 | 关键配置 |
|---|---|---|---|
| 场强（相对变化） | `weights/field_20261119_100909_458043_receiver_delta.pt` | `receiver_delta` | 60 s 历史、5 个时距、T7 87.5–108 MHz、2 个网格 |
| 占用度（接收记录） | `weights/occupancy_20261203_113536_806008_receiver_occupy.pt` | `receiver_occupy` | 300 s 历史、6 种统计口径、240 参数 |
| 轨迹（二维） | `weights/trajectory_20261119_100859_465397_v2.pt` | `v2` | 60 s 历史、5 个时距、2D、846,156 参数 |

`weights/` 中其余 23 个检查点是历史实验版本，保留用于追溯，不必作为最终结果使用。

## 3. 快速运行

在 `baseline/` 目录执行。Windows 下建议先设置 UTF-8，避免中文报告读取被 GBK 解码。

```powershell
cd E:\短时电磁预测\baseline
$env:PYTHONUTF8 = "1"
C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe verify_whitepaper.py
```

### 3.1 场强基线复现

```powershell
C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe test.py `
  --checkpoint weights\field_20261119_100909_458043_receiver_delta.pt `
  --data data_field_delta.npz `
  --device cpu
```

复现结果：2,144 个测试窗口；2/5 网格；五个时距等权变化量 MAE **0.8414 dB**；“维持最后读数”基线 MAE **0.9691 dB**；相对降低约 **13.2%**。需指定网格的绝对电场强度，因此不能直接换成白皮书得分。

### 3.2 轨迹基线复现

```powershell
C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe test.py `
  --checkpoint weights\trajectory_20261119_100859_465397_v2.pt `
  --data data_trajectory.npz `
  --device cpu
```

复现结果：418 个测试窗口；平均位置误差 ADE **256.9506 m**；终点误差 FDE **331.4835 m**；MAE **158.6317**；有效覆盖率 1.0。原始 RTK 文件未随包提供，因此无法做原始时间戳逐点评分；当前只复现离线缓存口径。

### 3.3 占用度基线

最终权重是 `receiver_occupy`，严格依赖原始 `数据源4` 检测行和 `数据源1` 覆盖审计；本包没有 202 GB 原始 T7 数据，**不能复现原精度指标**。只能做接口冒烟：

```powershell
# 合成输入冒烟，输出 prediction_percent=50.628940909058095
# 只证明权重可加载、请求校验通过、接口能返回，不代表比赛精度
```

原报告中的全频 MAE 0.8925、1–3 GHz MAE 1.2804 等数字仅作为来源记录保留，本包无法复验。

### 3.4 契约测试

```powershell
C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe verify_whitepaper.py
```

在已安装 SciPy、设置 `PYTHONUTF8=1` 的本机环境下：18 项全部通过。该测试检查接口/口径边界，不产生比赛精度结论。

## 4. 本轮复现结果（2026-12-20）

- 场强、轨迹两个离线指标已复现；
- 占用度只完成接口冒烟，未复现精度；
- 三套模型均未达到白皮书完整验收标准。

详见：

- [基线运行报告（仓库级）](../docs/08_baseline_run_report.md)
- [场强测试结果](results/field_test_20261220.txt)
- [轨迹测试结果](results/trajectory_test_20261220.txt)
- [场强热力图](results/field_heatmap_20261220.png)

## 5. 已知边界（必须说明）

1. **场强**：输出的是接收电平相对历史锚点的变化量（dB），不是指定 5 个 `10 m × 10 m` 网格的绝对电场强度（dBV/m 或 V/m）；当前只覆盖 T7 87.5–108 MHz 的 2 个网格。
2. **占用度**：模型按“接收机有效检测行”做统计，不是白皮书要求的“逐个未知辐射源、限定未来 5 分钟”的占用度；缺原始 T7 数据，无法复现原指标。
3. **轨迹**：二维坐标，不含高度；ADE 约 257 m，距离 `≤100 m` 满分线差距明显；原始 RTK 未连接。
4. **原始数据**：约 202 GB，不在 Git 中；本包只有三个小型 `.npz` 缓存。
5. **原始交付文档**：部分文档来自 macOS 环境，可能含 `/Volumes/...`、`/Users/...` 或旧路径；这些是历史来源记录，不保证当前可直接运行。
6. **代码来源**：原始目录为 `C:\Users\张兴愿\Desktop\电磁态势数据智能处理竞赛\` 下的交付目录；其中文目录在 Windows 上曾显示为乱码。复制时仅规范了文件名/顶层目录名，未修改业务代码。

## 6. 原始材料与审计

- `docs/original_README.md`：交付包原始 README（可能含旧运行说明）
- `docs/handover_overview.md`：项目交接总览
- `docs/algorithm_design.md`：算法设计说明
- `docs/offline_delivery_notes.txt`、`docs/competition_delivery_notes.txt`：交付边界
- `数据审计/`：IQ、场强核查、原始数据审计、HAROGIC 资料
- `reference/competition_rule_screenshots/`：规则截图
- `reference/original_materials/`：原始白皮书 PDF 与技术方案 DOCX
- `artifacts/five_grid_field_bundle.zip`：原五格场强交付包

## 7. 许可证与合规

- 本包是队伍内部交付材料，仓库为私有仓库；第三方依赖按各自许可证使用。
- 白皮书禁止把开源成品完整赛事解决方案或第三方封装成品系统当作比赛答案。本包只作为自研主方案的保底与对照，不应原样冒充最终提交。
- 原始材料中的数据和文档仅用于本赛题研究与开发，不改变其原始授权边界。
