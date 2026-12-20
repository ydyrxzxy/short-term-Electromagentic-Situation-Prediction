## 五个指定网格的场强接口

固定测点分支支持 `train.py --task field --train-grid-count N --seed 42`。只在训练轮次有合格窗口的网格中不放回抽样。N超过可用格数时用全部，省略N也是全部。验证和测试仍按留出轮次执行，训练抽格名单及窗口数写入当次TXT。

赛时输入使用各格自己的历史场强、同一频率和报告带宽、共同的桶末时间、网格ID和相对场地西南角的零基格号 [x,y]（各0–99）。若提供经纬度，应按照赛场给定的水平原点、方向和投影先换算格号。本地T7原点只用于本地试验。当前权重适用87.5–108 MHz；带外未验证。末60秒需要12个5秒桶末读数，至少6个有效且最后一桶有效，较长的等间隔历史自动取末60秒。各格历史与目标在频率、带宽、测量定义上须一致。缺测用null或布尔mask。没有历史的格子无法用这个时间模型起报。

`predict.py`的`grids`输入接受1至5格，正式五格提交应提供5个不同编号和位置。量值可为V/m、dBV/m或dBμV/m。逐格输出未来1–5分钟的变化量`change_db`，以及回加该格最近场强后的`prediction`（dBV/m）和`prediction_v_m`（V/m）。数组的行对应`grid_ids`，列对应`minutes`。假设测量链路在前后时段不变，各格的固定偏移可不同。若输入仅为接收电平dBμV，输出仍标为接收电平。无需未来真值即可预测；五格五时刻的独立真值用于事后计算误差。

在解压目录运行以下命令。示例JSON中的五个格子和数值仅演示接口，不能作比赛实测或精度依据。

```sh
python predict.py --checkpoint weights/field_20261118_153037_209117_receiver_delta.pt --input 五格输入示例_仅接口.json --output 预测.json --heatmap 预测热力图.png
```

测试热力图由程序自动保存到测试热力图目录。选图时只看历史，选择同频同带宽、同一起报时刻历史可用网格最多的窗口，再用固定随机种子打破并列。测试从有合格历史窗口的实测格中不放回抽取最多五格。本次训练上限也设为五格，T7实际只有两格。灰色网格没有可展示的数据。T7热力图展示接收电平，赛时输入历史场强后可生成带场强单位的预测图。

软件集成可加载一次 `Predictor(权重路径)`，将五格历史字典传给 `predict_request`。命令行和软件使用同一入口。

若已有五格标定场强历史，可在预测命令上增加 `--submission 提交.json --evaluation-id "该轮次和起报时刻" --history-calibration-reference "历史场强的标定记录编号"`。收到独立实测后执行 `python score.py --prediction 提交.json --reference 实测.json --run-report 本次训练汇总.txt`，25个逐点误差写入指定TXT。实测文件使用顶层键 `field`，其中 `evaluation_id`、`label_kind`、`quantity`、`grid_size_m`、`unit`、`grid_ids` 和 `minutes` 与提交文件一致。`truth` 按相同网格和分钟顺序给出5行5列实测值，`calibration_reference` 和 `designated_grids_reference` 记录实测标定和指定网格的来源。若实测文件还给出位置、频率、带宽和绝对时间，两份文件的对应字段必须一致。

`verify_field_grids.py --run-report 汇总.txt`可复算接口一致性和两格交叉验证。每一折使用一格的训练、验证轮次，另一格的留出测试轮次；临时权重不覆盖交付权重。

# 固定接收测点变化量版本（2026-11-18）

`train.py --task field` 默认训练接收电平变化量并自动测试，结果写入同一TXT。复现实验用 `--architecture receiver_delta --hidden 64 --batch-size 128`。显式传入已有测点缓存时也须指定 `--architecture receiver_delta`。下文早期版本对SHR代理缓存、场强训练被拦截和空间模型的说明适用于历史版本。

本次使用T7源4的广播频段（87.5–108 MHz），按接收机、测点、精确报告频率和报告带宽分别建序列。输出为同一序列未来第1至5分钟相对起报电平的变化量，单位dB。当地10米网格仅用于实测测点分组；两个固定测点各在一格。本次训练和测试覆盖相同测点的不同轮次，未测试新地点泛化。提交包含代码、派生缓存、权重、运行说明和一份结果TXT。

# 短时电磁态势预测：运行与评估说明

环境：`/opt/anaconda3/envs/pytorch_fixed/bin/python`。权重仍保存在同级 `weights/`。

**当前工程尚未通过白皮书完整验收。** 此次核验已修正擅定的评分定义、补充目标检查和逐项报告，未把现有代理标签改名成正式标签。完整逐文件检查及剩余差距见 [白皮书符合性检查.md](白皮书符合性检查.md)。现有权重的真实训练目标为：

|任务名|现有权重实际预测内容|与白皮书的差距|
|---|---|---|
|field|固定测点接收电平变化量|T7实测仅覆盖两个网格，指定网格绝对场强仍需标定历史和独立真值|
|occupancy|接收机未来5分钟有效 `occupy` 记录均值|逐源5分钟占用的实际基准尚未核实|
|trajectory|RTK二维5秒桶中位数|可在本地窗口对齐原始RTK时间戳评测，正式指定区间和维度待确认|

## 运行行为

无参数 `train.py` 使用各任务默认分支。占用度默认读取 T7 原始包，核查逐源基准，并单独训练接收端均值模型。显式传入缓存时仍核验该缓存的标签。

单独运行 `train.py --task occupancy` 可重做占用度训练和留出测试。每轮从起点切不重叠的10分钟窗口，轮末不足10分钟舍弃。用前300秒的历史预测后300秒内有效检测行的均值。前5个轮次训练，随后2个选择岭回归惩罚强度，最后3个独立测试。每台接收机保留全频汇总和87.5–108 MHz内同频同带宽的通道。新权重另外分别拟合低于300 MHz、300 MHz至不足1 GHz、1 GHz至不足3 GHz、3 GHz及以上四个宽频段，按实际报告频率归组。设备标注信道的有效行进入所在宽频段。

同一次训练和复测使用同一份TXT，并在终端打印汇总和逐窗口明细。覆盖率是有有效读数的不同秒数除以300。无未来读数时保留预测，观测均值和误差留空；无历史时预测留空。每条真实0%读数均计入均值。在 `test.py --checkpoint 权重路径` 下能追加复测。默认T7未挂载时使用 `数据审计/源4` 下的三个原始日期包副本，与既有逐日审计核对帧数、记录数、越界数及占用读数直方图；新权重按日期包SHA-256复核，旧权重复测仍需其原有外层档案。

软件可用 `Predictor.predict_request` 调用接收端权重。提供 `receiver_id`、整秒起报时间 `cutoff_unix_s`、从旧到新排列的300个逐秒百分数之和 `occupy_sum_percent_by_second` 与300个逐秒有效记录数 `valid_rows_by_second`。无记录的秒两数组均填0，实测0%的秒取实际记录数。全频使用 `scope=receiver_all_records`；广播通道使用 `scope=fm_channel` 并给出 `frequency_hz`、`bandwidth_hz`。输出 `prediction_percent` 的单位是百分数，时间范围为从起报时刻开始的300秒。

宽频段使用 `scope=receiver_band`，`band_id` 依次为 `below_300mhz`、`300mhz_to_1ghz`、`1ghz_to_3ghz`、`3ghz_and_above`。每秒对相应频段的全部有效检测行统计读数之和与条数。数值表示接收机有效报告的均值。

```bash
/opt/anaconda3/envs/pytorch_fixed/bin/python /Users/shireen/Desktop/电磁态势数据智能处理竞赛/train.py
```

旧实验复现入口为 `train.py --experimental`，仅用于接收电平、频格比例、二维桶轨迹实验，不作为解决白皮书任务的默认方案。保留此入口是为复现既有结果，不代表建议继续训练替代目标。

无参数 `test.py` 选择最近一次有成功权重的训练记录，对旧权重做诊断，并逐项列出白皮书要求、对应结果或具体未评估原因。失败的目标核验记录不会挡住历史权重测试。

```bash
/opt/anaconda3/envs/pytorch_fixed/bin/python /Users/shireen/Desktop/电磁态势数据智能处理竞赛/test.py
```

每次训练对应一份同级“训练测试结果_时间戳.txt”；其后测试写回该文件。正文仅显示每个任务最新一次测试；完整JSON保留每轮训练、全部历史测试、配置、错误、基线。`--run-report`指定历史汇总，`--checkpoint`测试指定权重。独立外部权重无对应汇总时，才新建一份独立测试TXT。

60秒历史、300秒未来、5秒时间桶、30秒滑窗是旧实验配置，不能称作白皮书统一规定。第2页写明提供同一时段10分钟监测数据，但并未规定神经网络必须取多少历史步。场强明确第1至5分钟，逐源占用为未来5分钟；轨迹时长由指定预测区间确定。不能缩短这些目标来凑训练窗口。

## 唯一的白皮书计算入口

`whitepaper.py`负责对象、单位、时间与来源检查，调用`metrics.py`进行数值计算。`test.py`和`score.py`共用此入口，不再各自维护评分规则。

|内容|采用的原文口径|没有自行补齐的内容|
|---|---|---|
|场强|指定5网格×第1至5分钟，逐点绝对电场强度误差dB，≤3、≤6两档|原文同时写5次和10分钟、总10分；不乘2，不擅增时刻，不宣布满分或整体达标|
|占用度|每个辐射源完整未来5分钟，与实际基准占用度比较，严格<3%、<5%、<10%|本地默认按用户指定的绝对百分点差，原文未明确公式，正式解释待确认|
|轨迹|规定未来区间内按身份/平均距离一对一匹配；插值至真值时间戳；每点距离米；≤100米1分、100—300米线性、>300米/缺失0；每轨迹归一化后保留2位再×0.5，总分上限5|不把历史重建的200米阈值套给未来预测；不默认二维或300秒就是裁判口径|

场强逐点报告预测、实测、绝对误差，以及超过3dB、6dB阈值多少。占用逐源报告预测、实测、误差；没有定义依据时不判断三个百分比阈值。轨迹报告每个真值时间戳的距离，缺失点保留在分母内。MAE、ADE、FDE和覆盖率属于附加诊断，不替代上述指标。

## 外部预测与真值的评估协议

可使用 `test.py --whitepaper-input 文件.json` 附加评估外部提交，或 `score.py --input 文件.json --run-report 原训练汇总.txt`。没有`--run-report`时，`score.py`为本次外部评估新建一份TXT。

**外部JSON中的预测没有被核实由当前权重生成，所以独立标为外部提交评估，不并入该权重的测试成绩。** 所有来源字段是本工程用于防止对象偷换的校验信息，不是宣称组委会规定了这种JSON格式，也不是官方认证。来源文件的真实性仍需核对；字符串非空不能证明真实。

顶层可含`field`、`occupancy`、`trajectory`。各项共需`prediction`、`truth`、`truth_reference`（实测来源）、`prediction_reference`（提交来源）。

场强额外字段：

- `quantity: "electric_field_strength"`、`label_kind: "calibrated_field"`。
- `unit: "dBV/m"`或`"V/m"`；V/m须为正值，按20log10转换后比较。接收功率dBm、接收电压dBμV不能仅改单位后使用。
- `grid_size_m: [10,10]`，`grid_ids`五个唯一ID，`minutes: [1,2,3,4,5]`。
- `prediction`、`truth`均为5×5，按上述网格与分钟排序；缺失预测用null，实测真值不可缺失。
- `calibration_reference`、`designated_grids_reference`记录标定和指定网格依据。

占用额外字段：

- `label_kind: "source_occupancy"`，`source_ids`唯一。每份文件中的数值按该文件的编号排列，取值为0至1。分开提供预测和基准时，`score.py`按编号配对，未提交的源保留缺失。
- `prediction_interval: [起点,终点]`的跨度为300秒，`window_seconds: 300`。自行计算的基准比例需给出各源的`valid_duration_seconds`。主办方直接提供整窗逐源占用率时，可在独立基准文件内给出`truth`和`reference_kind: "organizer_full_window_fraction"`，并记录真实文件来源。该标记不适用于原始检出行。
- 若独立基准是已经标好身份和开关状态的区间，用`observed_intervals`代替`truth`和`valid_duration_seconds`。每个源一组区间，每个区间写成`[起始秒,终止秒,true/false/null]`，按时间递增且不能重叠。漏掉的时间及`null`均为未知。完整覆盖的源按开启秒数除以300求实测比例，报告保留其他源的覆盖秒数，只有具备完整基准的行能计算误差。
- `source_identity_reference`、`occupancy_definition_reference`说明源对应关系和基准占用标签的定义来源。
- 本地缺省为绝对百分点差，报告保存该选择的来源。显式传入 `error_definition: null` 可只展示两种差异；采用相对误差须提供定义来源，真值为零时该值未定义。

在工程目录用 `python audit_occupancy.py` 可复查 T7 原件，并在同一份核查 TXT 查看民用广播频段整体占用的预测。此项仅汇总87.5–108 MHz全带。实际采用的检测门限、历史时长、未来有效秒数及各窗口结果都写在该文件中。这个输出与逐源评测使用不同的分母。

逐源评测的调用方式为 `python score.py --prediction 逐源提交.json --reference 独立基准.json --run-report 本次训练汇总.txt`。两份文件均将任务放在顶层键`occupancy`下，使用相同`evaluation_id`、`label_kind`、`prediction_interval`及`window_seconds`。例如一条覆盖0至300秒的基准，前30秒开启、后270秒关闭，在该源的区间列表中写作`[[0,30,true],[30,300,false]]`，实测占用度为10%。如果后270秒没有监测记录，保留空档，该源的整窗实测值显示缺失。

轨迹额外字段：

- `prediction_interval`和`prediction_interval_reference`指定本次未来区间。输入须裁至该区间，历史点不得参与匹配与评分。
- `unit: "m"`、`coordinate_reference`记录统一米制坐标及采用该维度的依据；不能直接用经纬度差充当米。
- `truth_sampling: "original_timestamps"`；真值不是5秒桶中位数。
- 预测与真值分别为轨迹列表，每条含`id`、严格递增的`times`、对应的`positions`；匿名预测用`id: null`；位置统一二维或三维，不能混用。
- 当前采用线性插值、匿名轨迹全局最小平均距离的一对一匹配，区间外不外推。插值细节、半舍入规则及不完全重叠匹配的裁判实现如另有规范，以该规范为准；这里不宣称获官方确认。

## 分开发放预测和评测基准时的离线对照

在工程目录运行 `/opt/anaconda3/envs/pytorch_fixed/bin/python score.py --prediction 预测.json --reference 实测.json --run-report 已有训练汇总.txt`。省略最后一个参数会单独生成一份评估TXT。合并文件的 `--input` 入口继续可用。

两份JSON的顶层任务名相同。预测侧保存 `prediction`，实测侧保存 `truth` 及上述实测依据。两侧写入相同的 `evaluation_id` 标识同一轮次和起报时刻，并提供一致的对齐字段。场强包括量名、标签、单位、格长、网格编号和分钟顺序；占用度包括标签、源编号、时间区间和窗口秒数；轨迹包括米制单位、坐标依据和时间区间。共享字段冲突会写入报告。本协议是内部复核格式。成绩只能在拿到相应实测值后生成。

## 数据与模型的边界

当前`prepare.py`仍仅生成RTK与SHR实验缓存，并非完整赛事预处理。RTK按实验轮次划分；SHR每秒抽样、1MHz实验频格、帧内20%分位数噪声估计及36个候选频率附近筛选，均为旧实验方法，不是白皮书定义。IQ、SQL、DP、TrackData等未全部接入；不能从这些缓存推断整个T7数据集没有所需信息。

`compliance.py`核验训练目标。标准序列基本字段为task、session、split、entity、times、values、mask、unit、label_kind、frequency_hz；正式目标还需源/网格/坐标/标定来源。只修改label_kind无效，必须有真实目标和可追溯转换。当前轨迹网络固定二维，三维输入会显式拒绝，不能偷偷删掉高度。逐源占用训练要求未来300秒每一桶都有标签。

`model1.py`的时序网络、`model2.py`的状态转移网络、`model3.py`的候选轨迹网络及`model.py`总体调用可运行。场强空间头在旧权重中未完成训练；源传播接口缺真实关联及标定参数。运行成功不等于解决了全域空间场强问题。详细设计中“已实现”和“待实现”必须分开看。

`predict.Predictor`输出实际标签类型、目标说明和时间语义。旧权重时间戳是桶起点，返回对应桶区间与输入可用时间，不能将桶均值/中位数解释为瞬时场强或位置。本地JSON接口不是组委会最终提交模板。

## 检查命令

在本目录下执行：

```bash
/opt/anaconda3/envs/pytorch_fixed/bin/python verify_whitepaper.py
/opt/anaconda3/envs/pytorch_fixed/bin/python verify.py
/opt/anaconda3/envs/pytorch_fixed/bin/python verify_v2.py
```

这些检查验证代码行为、边界和兼容性，合成样例的结果不作为比赛精度结论。
