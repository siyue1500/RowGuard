# 番茄自动统计使用手册

[项目首页](../README.md) · [算法原理](technical.zh-CN.md) · [数据格式](format.md) · [拼接流程](scanline.md) · [标定模板](../tomato_calibration.example.json)

**目标**是在相机沿温室行间横移时，统计前排可见番茄的数量和颜色，保留每颗果实在原帧中的证据。有标定数据时，再估算单果体积与可测部分的重量。程序在本机运行，默认采用 OpenCV，不下载模型。

| 我手上的数据 | 能做什么 | 从哪里开始 |
| --- | --- | --- |
| 只有刚克隆的仓库 | 用五帧合成数据跑一遍，查看离线报告 | 第 1、2 节 |
| 已有分组的 `registered/input.json` 和原帧 | 按组检测、去重、判色和生成报告 | 第 3 节 |
| 只有已对齐的 RGB-D 序列和水平位移 | 先生成配准清单和长图，再做统计 | 第 4 节 |
| 只有一张拼接长图 | 可以浏览轮廓，无法追溯多个视角或按此流程量果径 | 先找回原帧、深度和位移 |
| 另有相机内参及称重样本 | 在同一次统计中估算体积和可见果重 | 第 5 节 |

## 1. 安装环境

在仓库根目录执行命令，当前目录应能看到 `pyproject.toml` 和 `count_tomatoes.py`。使用 **Python 3.10 或更高版本**。Windows PowerShell 可用以下命令创建独立环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[count,scanline]"
.\.venv\Scripts\python.exe -m rowguard count --help
```

下文的 `python` 指安装依赖的同一解释器。未激活虚拟环境时，Windows 可直接替换为 `.\.venv\Scripts\python.exe`。已有独立环境时，按任务选择其中一条安装命令即可。

| 任务 | 命令 | 所需包 |
| --- | --- | --- |
| 基础拼接和轮廓审查 | `python -m pip install .` | `numpy>=1.24,<3`、`opencv-python-headless>=4.10,<5` |
| 已有清单，只运行计数 | `python -m pip install ".[count]"` | 基础包及 `scipy>=1.10`，用于跨帧匹配 |
| 完整拼接和计数 | `python -m pip install ".[count,scanline]"` | 上述包及 `numba>=0.59`，用于拼接中的加速计算 |

安装配置见 [pyproject.toml](../pyproject.toml)。默认模式和 OpenCV DNN 推理均可用 CPU，无需 PyTorch、CUDA 或额外的 ONNX 推理框架。采集序列和相机标定值需要自备。可另行[下载 YOLOv8n 检测权重](finetune.zh-CN.md)。

## 2. 用合成数据检查安装

以下命令只读写仓库内的 `outputs` 目录。它生成一组带已知位置的合成圆形目标，便于验证最小安装、计数和文件输出。

```bash
python -c "from rowguard.demo import fixture; fixture('outputs/demo-source/left/registered')"
python count_tomatoes.py outputs/demo-source --groups left --out outputs/demo-count
```

打开 `outputs/demo-count/report.html`。这组合成输入有五帧、四个目标，预期组内计入 4 颗。没有提供真实的焦距和密度，体积与重量应为空。这一步只验证程序能否正常运行。

## 3. 用已有数据自动统计

Windows 用户可双击 [CountTomatoes.cmd](../CountTomatoes.cmd)。它优先使用仓库下的 `.venv`，否则从系统路径查找 `python`。跨平台入口为 `python count_tomatoes.py`。不传参数时，程序先找仓库内的 `outputs/rowguard_joint`，找不到该目录时再按下方布局查找仓库旁的数据。

```text
项目父目录/
├── RowGuard/
│   ├── count_tomatoes.py
│   ├── CountTomatoes.cmd
│   └── tomato_calibration.json          可选
└── outputs/
    ├── rowguard_joint/
    │   ├── left/registered/input.json
    │   ├── right/registered/input.json
    │   └── left_4k/registered/input.json
    └── rowguard_audit/                  可选的显示底图
        └── <组名>/final/preview.png
```

**三组独立统计。** `left` 为左侧普通视角，`right` 为右侧普通视角，`left_4k` 为左侧 4K 局部。每组独立生成编号和红、橙、黄、青四类数量。局部与普通视角可能拍到同一串番茄，报告不生成跨组总数。

默认输出到输入根目录的同级目录 `counts_日期_时间_微秒`。运行结束时控制台会打印 `report.html` 的完整路径。指定 `--out` 时须使用新目录或空目录，避免覆盖旧报告。

数据放在其他位置时，可直接指定输入根目录，或只选其中一组。下列命令分别演示三组运行和只分析左侧 0.5 至 1.2 米的前景。

```bash
python count_tomatoes.py data/registered-rows --out outputs/inventory
python -m rowguard count data/registered-rows --groups left --near-mm 500 --far-mm 1200 --out outputs/left-500-1200
```

| 参数 | 默认设置及用途 |
| --- | --- |
| `--groups` | 默认三组全选。可按空格列出已有组名，各组只写一次 |
| `--near-mm`、`--far-mm` | 默认为 0 和 1200 毫米，包含有效的两端值，深度 0 始终无效。按前后排间距和采集位置调整 |
| `--reference-mm` | 已有配准清单时，显式参数优先。否则读各组的 `reference_mm`，缺失时为 800 毫米。须与 `origin` 标定一致 |
| `--from-strips` | 输入改为各组的 `strip.json`。按组完成拼接与统计，参考距离由各组清单提供，不与 `--preview-root`、`--reference-mm` 混用 |
| `--tomato-acl` | 首次自动下载校验过的 [YOLO11n 番茄检测器](detectors.md)，可用 `--threshold` 指定模型分数阈值。与 `--onnx` 互斥 |
| `--preview-root` | 指向包含 `<组名>/final/preview.png` 的目录。底图需与长图坐标一致，仅用于标注 |
| `--calibration` | 指向按组填写的标定 JSON。自定义输入路径或使用 `rowguard count` 时请显式传入 |

默认脚本会在所选组的审查底图都存在时优先使用它们。否则依次查找配准目录旁的 `final/preview.png` 和清单中的 `panorama.rgb`。两者都没有时，仍可输出统计表和原帧缩略图。

## 4. 从原始序列生成统计输入

### 已有 CSV 或相机帧

先按[数据格式说明](format.md)准备每组一份 `frames.csv`。下方第一条命令生成可运行的五帧合成示例，替换为自己的数据时省去它。

```bash
python -m rowguard.scanline_demo --out outputs/source
python -m rowguard.prepare outputs/source/frames.csv --out outputs/strips/left --scale 1 --reference-mm 800
python -m rowguard count outputs/strips --groups left --from-strips --near-mm 500 --far-mm 1200 --out outputs/full
```

拼接结果位于 `outputs/full/rows/left/final/`，统计报告位于 `outputs/full/counts/report.html`。三组独立准备时分别输出到 `left`、`right`、`left_4k`。三组齐全后省略 `--groups` 即可一次处理。已完成拼接后比较检测器，可直接将 `outputs/full/rows` 作为输入，去掉 `--from-strips` 并指定新的输出目录。

### 已有配准结果

每组至少要有 `<组名>/registered/input.json`，也支持 `<组名>/input.json`。清单里的路径相对清单所在目录。可先打开第 2 节生成的 `input.json`，对照[完整字段说明](format.md)检查以下项目。

- `frames` 按横移顺序列出各帧。`rgb` 是 8 位三通道图像，`depth` 是逐像素对齐的单通道 16 位毫米深度，`origin` 是该帧左边界在长图中的整数像素位置。方向、尺寸和单位要一致。
- `source` 是同尺寸的单通道 8 位深度来源图。1 表示相机实测，2 表示时序投影，3 及以上表示其他估算。计数时省略它会按未知来源处理，无法用于量尺。请保留原始来源，避免把补齐的深度当成实测。
- `scale` 是检测窗口相对参考图的整数倍率，默认为 1。同视野分辨率提高到三倍时可填 3。`tracks` 可选，提供已有拼接轨迹作候选。仅运行统计时 `panorama` 也可省略。
- 重叠帧应来自不同的相机位置。单张照片、在原地反复拍摄或严重遮挡，都会使部分候选无法通过多视角确认。

下面用内置的另一组合成场景，演示从带水平位移的五帧序列到编号长图和统计表。需要安装 `scanline` 依赖。

```bash
python -m rowguard.scanline_demo --out outputs/example-frames
python -m rowguard scanline outputs/example-frames/strip.json --out outputs/example-rows/left --far-mm 1200
python -m rowguard count outputs/example-rows --groups left --far-mm 1200 --out outputs/example-report
```

换成自己的数据时，用对应的 `strip.json` 替换演示清单，每个视角各运行一次 `scanline`，输出分别放在 `left`、`right`、`left_4k`。三组齐全后可省略 `--groups`。拼接对相机运动、输入尺寸和来源图有更严格的[要求](scanline.md)。若调整前景距离，建议同步修改拼接和计数的参数。

## 5. 启用体积与可见果重估算

复制 [tomato_calibration.example.json](../tomato_calibration.example.json) 为仓库根目录的 `tomato_calibration.json`，按实际相机分别填写。模板中的 `null` 表示该项目缺少依据。无需估算重量时保留空值即可。

| 字段 | 单位和要求 |
| --- | --- |
| `width`、`height` | 送入程序的单帧图像宽、高，单位为像素。模板尺寸须按实际输入核对 |
| `fx`、`fy` | 同一坐标系下的横纵焦距，单位为像素。图像经过旋转、缩放时须同步换算。不能填镜头焦距毫米值或长图宽度 |
| `density_g_cm3` | 同品种、相似成熟度的实测密度，单位为克每立方厘米 |
| `samples` | 可替代密度。至少三个样本，每个对象含 `volume_cm3` 与 `weight_g` 两个正数，使用重量与体积之比的中位数。与非空的 `density_g_cm3` 二选一 |

```bash
python count_tomatoes.py data/registered-rows --calibration tomato_calibration.json --out outputs/inventory-calibrated
```

程序只从原帧的可靠实测深度量取尺寸，按旋转椭球近似体积。同一颗果实的多个有效观测取中位数。触边、轮廓不完整、实测点过少或各视角严重分歧时，程序记录原因并留空。详细假设和计算示例见[技术说明](technical.zh-CN.md)。

**解读产量时先看覆盖数。** `total` 是计入颗数，`measured` 是有体积的颗数，`weighed` 是有估重的颗数。`weight_g` 只累加可估重部分。漏检、完全遮挡和无法测量的果实均未外推。需要估计整排产量时，应另用独立采收称重数据验证覆盖率与误差。

## 6. 更换检测器和理解颜色

默认模式在原始视角中寻找果心，再提取轮廓。若要使用已训练好的番茄检测器，运行下列命令。首次调用下载并校验 10.8 MB 的 ONNX 模型，之后使用本机缓存。

```bash
python count_tomatoes.py data/registered-rows --tomato-acl --out outputs/with-detector
```

详见[检测方法与实际效果图](detectors.md)。若已有自己的番茄专用 YOLOv8 或 YOLO11 检测模型，可用 OpenCV DNN 替换候选框生成步骤。

```bash
python count_tomatoes.py data/registered-rows --groups left --onnx models/tomato.onnx --classes 1 --input-size 640 --threshold 0.25 --out outputs/left-onnx
```

模型需接受方形 RGB 输入，按 255 归一化。输出应为单一张量 `[1, 4+C, N]`，前四项为输入像素坐标下的中心和宽高，其余为 C 个类别分数。`--classes` 与模型类别数一致，所有类别都必须属于番茄果实。程序统一执行非极大值抑制。`.pt`、内置 NMS、额外目标置信度通道、分割头和通用多物体模型均不能直接接入此入口。这里的 `--threshold` 控制检测分数，与拼接中的形变阈值用途不同。

两种模式均基于原帧果面重新判色，降低边缘权重，略过低饱和反光和暗区。OpenCV 的 H 通道范围为 0–179，默认红为 0–8 或 170–179，橙为 9–20，黄为 21–31，青为 32–84。颜色表示拍摄条件下的外观。灯光、白平衡、叶片遮挡都会影响分类，`confidence` 表示胜出颜色的票数占比。

## 7. 查看结果与排查问题

首选打开 `report.html`，切换组别，点击颜色或筛选状态，按编号查原帧缩略图及编号长图。离线移动报告时请连同三个组的目录一起复制。报告包含原帧局部和标定信息，共享前请检查内容。

| 输出文件 | 主要用途 |
| --- | --- |
| `summary.csv` | 每组一行。四色之和等于该组 `total`，另列待核、剔除和估算覆盖数 |
| `<组名>/summary.json` | 各颜色体积与估重、深度范围、输入尺寸、检测模式和标定配置 |
| `<组名>/fruits.csv` | 每条轨迹一行，包含本次编号、状态、原因、长图坐标、代表帧、颜色、尺寸和估重依据 |
| `<组名>/observations.csv` | 每次观测一行，含零起始帧号、原帧果心与框、四色投票、深度及来源标记 |
| `<组名>/thumbs/`、`<组名>/annotated.jpg` | 代表帧局部和已计入目标的编号图。缺少对应底图或计入果心超出底图时跳过编号图。坐标越界时在报告和 `annotation_warning` 提示 |

`counted` 计入四色小计。`review` 保留单视角、疑似断轨、重复或证据冲突的候选。`excluded` 表示果心实测均在前景区间外。仅在同一次运行的组内按编号关联文件。修改参数后编号可能变化。

- **提示缺少清单**时，输入路径应指向包含各组的父目录。只有一组时加上 `--groups left` 等对应组名。
- **很多目标进入待核**时，先查看 `fruits.csv` 的 `reason`，再检查 `origin` 方向、重叠量、深度单位和 `source`。
- **计数正常但体积为空**时，查看 `size_code`、`size_reason`。有体积而无重量时检查 `weight_reason`、密度或称重样本。
- **怀疑重复或漏计**时，沿同一编号查看各帧的观测记录，并检查未检出的原帧区域。建议在独立样本上分别评估分色、漏计、重复和重量误差。

开发者可运行 `python -m unittest discover -s tests -v`。完整功能回归需要安装 `count,scanline`。可选的 `onnx` 包用于生成测试模型，Node.js 用于报告交互测试。缺少可选工具时相应测试会跳过。合成回归用于验证代码行为，实拍准确率需要另行测量。
