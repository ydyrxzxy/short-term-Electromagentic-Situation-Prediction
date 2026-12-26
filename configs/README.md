# 配置说明

V1.0 使用 `official_pipeline.json`。将权重文件 `v1_selectors.json` 与配置放在同一个目录。校验失败时系统自动切换到稳健算法，并在运行清单中记录原因。`robust_v1.json` 用于无学习模型的回放，`baseline_081.json` 保留旧版预测，`performance_v1.json` 额外开启实验场强模型。`experimental_motion.json` 属于早期训练对照。详见 [V1.0 说明](../docs/17_v1_release.md)。

## 旧版训练配置

- `synthetic_models.json` 是合成数据 smoke 的配置样例，模型路径指向 `models/synthetic_*.pt`；
- `models/` 与 `data/` 被 `.gitignore` 忽略，权重和合成数据不会进入 Git；
- 官方数据接入后，请在配置中填写：
  - 三个任务的 `model_path`（或留空以使用回退引擎）；
  - `service.target_cells` 的 5 个正式网格坐标；
  - `grid` 的坐标系、原点和步长；
  - 如场强以 dBm 输入，需提供 `field.calibration_path`，否则不能生成“已校准”的 dBV/m 官方输出。
