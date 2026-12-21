# 数据与开发环境

## 1. 本机环境

| 项目 | 当前状态 |
|---|---|
| 系统 | Windows |
| 工作目录 | `E:\短时电磁预测` |
| Python | `C:\Users\ss\.dsh\dsh-runtimes\dsh-plugin-desktop-primary-runtime\dependencies\python\python.exe`，Python 3.12.14 |
| PyTorch | 仓库 `.deps/` 已安装 CPU 版 `2.6.0+cpu`；运行时需把 `.deps` 加入 `PYTHONPATH` |
| CUDA | 当前不可用（使用 CPU PyTorch） |
| GPU | NVIDIA GeForce RTX 5060，8 GB 显存 |
| 已安装核心包 | `.deps/` 中 numpy 2.5.5、scipy 1.18.1、torch 2.6.0+cpu；基础环境 pandas 3.0.1；matplotlib、scikit-learn、lightgbm 尚未安装 |
| 磁盘剩余 | E 盘约 370 GB |
| Git | 仓库 `origin` 指向目标 GitHub 仓库；本机尚未配置 `user.name` / `user.email` |

## 2. 已有资料与数据

### 2.1 前期分析资料

本地前期分析目录（不进入本仓库）：

`D:\git工作文档\电磁态势_第三题_分析`

其中包含第三题现状分析、方案与实施清单。当前状态已变化：

- `E:\竞赛软件` 已接入第三题的 `t3.predict` 和 `t3.predict_official`，通过 `engine/launch.py` 调用本仓库 `ctp3` 服务；
- `data/t3.json` 仍是静态离线结论展示，但界面运行调度已改为调用真实第三题服务；
- 离线归档和样例 `pred_*` 仍不能直接作为官方得分，真实成绩需要隐藏真值和平台反馈。

### 2.2 已有归档数据

`jingsai-main` 仓库中可用的归档数据：

| 文件 | 内容 | 可用范围 |
|---|---|---|
| `data/t1_field.json` | 11 个真实场强快照，10:18–10:27，每个 10,000 格，单位 dBm | 真实场景展示、空间先验、接口 smoke test |
| `data/field_sources.npz` | 各快照逐源功率贡献和总场强数组 | 分析“源贡献→总场强”、构建空间场强原型 |
| `data/t1_occ.json` | 601 帧扫描、10 路信号、20 信道 | 占用度时序模型原型 |
| `data/t1_traj.json` | 5 轮、13,759 个轨迹点 | 轨迹拟合、运动基元验证 |

限制：

- 场强只有一条约 9 分 10 秒的序列，缺少未来 5 分钟真值；
- 场强归档单位是 dBm，不是官方场强提交单位 dBV/m；
- 占用度、轨迹不是第三题独立测试集的未来标签；
- 这些数据只能验证链路和做原型，不能替代官方训练集和测试集。

### 2.2.1 随州真实实验数据（已接入）

原始数据位于 `F:\随州电磁态势实验数据`，约 188 GiB（源 1 的 SHR/IQ/WAV/XML、源 2 的大体积 IQ/WAV、源 3 的 RTK CSV/MP4、源 4 的 MySQL/SQL/StationInfo/LocDetailData/TrackData/DP 压缩包）。当前已通过 `scripts/build_real_history.py` 转换到 `data/history_real`：

| 任务 | 当前真实数据 |
|---|---|
| 场强 | 83,006 行，只有 `G78_75` 与 `G18_35` 两个接收器网格，单位 `dBμV`（未校准） |
| 占用度 | 1,485 行，4 个设备/scope 源，340 个设备级信道（设备 1：1 个 scope0 + 203 个广播信道；设备 2：1 个 scope0 + 135 个广播信道） |
| 轨迹 | 8,953 行，39 条 RTK 轨迹（5 个设备、多个时段） |

官方 7-JSON 案例位于 `review_inputs/案例_zip/案例`（已从提交格式文档和样例 ZIP 提取），包含 5 个网格、12 个 source、20 个 band 点、4 条轨迹和 `signals.json`；样例 `pred_*` 不是隐藏真值。官方格式说明见 `review_inputs/提交格式.txt`，本地整理要点见 `review_inputs/白皮书_要点.md`。

### 2.3 当前缺失

- 比赛平台隐藏真值、官方评分反馈和平台格式验签；
- 真实随州数据的 5 个官方目标网格映射；
- 场强绝对标定参数（`dBμV`/`dBm` → `dBV/m`）和 dBV/m 换算依据；
- 逐源（而非接收机信道代理）的未来占用度标签；
- 未知辐射源数量 `S`、提交轨迹数量 `L_pred`、样例轨迹 2 分钟与白皮书 5 分钟的确切关系；
- 官方 `occupancy.json` 中 band 预测是否在第三题评分范围内。

## 3. 数据放置约定

- 原始数据、官方测试集、模型权重、运行输出不提交 Git；
- 原始数据已位于 `F:\随州电磁态势实验数据`，通过 `scripts/build_real_history.py` 转换为仓库内忽略的 `data/history_real`；
- 当前 E 盘剩余约 370 GB，可容纳 `.deps`、缓存和输出，但不要把 `.deps` 或 188 GiB 原始数据纳入 Git；
- `data/` 仅保留说明文件；如需小样本，应单独建立 `data/sample/` 并确认其可提交性。

## 4. 环境准备工作（开发开始时执行）

1. 当前使用 Python 3.12.14；`torch==2.6.0+cpu`、`scipy==1.18.1`、`numpy==2.5.5` 已安装在仓库 `.deps/`，通过 `PYTHONPATH` 使用；
2. PyTorch 2.16.0 的 DLL 被 Windows Smart App Control 拦截，2.6.0+cpu 可正常导入；不要覆盖升级 `.deps` 中的 torch；
3. 已用 CPU PyTorch 跑通真实数据与官方案例；如需 GPU 加速，再单独确认 CUDA 版 PyTorch 与 RTX 5060 兼容性，当前不依赖 GPU；
4. 本机 Python 3.12 在沙箱内创建 `0o700` 临时目录会 ACL 拒绝；测试时用忽略 `os.mkdir` mode 参数的同进程包装，本机 41/41 通过；这是环境兼容处理，不影响业务代码；
5. 真实数据盘路径为 `F:\随州电磁态势实验数据`，已确认可读写；`data/history_real` 为可重建缓存，不进入 Git；
6. 用官方案例与真实小样本验证读取、张量构造、官方 JSON 导出和 `score-official`。

## 5. 版本管理约定

- 代码、配置、文档和测试进入 Git；
- 数据、权重、日志、临时输出不进入 Git；
- 重要实验结果单独记录实验配置、数据版本、随机种子和指标；
- 提交前检查大文件、绝对路径、密钥和个人信息。
