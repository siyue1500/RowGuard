# RowGuard · 番茄检测、长图拼接与去重计数

**RowGuard 用微调的 YOLOv8n 检测温室番茄，结合深度和跨帧轨迹去重，再分别统计红、橙、黄、青果。** 同一排植株的 RGB-D 照片会拼成前景长图，方便在离线网页中对照原帧，检查漏计和重复计数。

[微调教程与训练参数](docs/finetune.zh-CN.md) · [检测效果](docs/consensus.jpg) · [五帧拼接](docs/row-showcase.png) · [三组实拍结果](docs/consensus.zh-CN.md#实拍记录与限制) · [下载 v0.4.0](https://github.com/siyue1500/RowGuard/releases/tag/v0.4.0) · [English](docs/english.md)

**实测效果**　9 张实拍图中，微调 YOLOv8n 从单模型改为双模型复核后，额外预测框从 45 个降到 29 个，精确率从 87.57% 提升到 91.62%，召回率保持 98.45%。这些是单帧检测指标，整排计数仍需逐果核对。

## 首次运行自动计数

三组共 428 帧的实拍结果使用两份微调的单类番茄权重。主模型对原图和镜像各检测一次，辅助模型复核弱框。OpenCV 参与配准和图像处理。下面的命令缺少权重会报错，不会切换到颜色规则检测。

1. 使用 Python 3.10+，按设备安装 PyTorch 和 torchvision。下方脚本会从 v0.4.0 下载并校验[主模型 main.pt](https://github.com/siyue1500/RowGuard/releases/download/v0.4.0/main.pt) 和[辅助模型 prior.pt](https://github.com/siyue1500/RowGuard/releases/download/v0.4.0/prior.pt)，共约 12.36 MB。无需自行训练。
2. 按[输入格式](docs/format.md)准备 `captures/left/strip.json`。实拍序列需单向横移、有重叠，提供对齐的彩色图、毫米深度图、深度来源及水平位移。
3. 在项目根目录运行以下命令。500–1200 毫米是本次温室的前景范围，可以调整。

```bash
python -m pip install ".[scanline,yolo]"
python download_models.py
python -m rowguard.sweep captures --groups left --yolo models/main.pt --consensus-weights models/prior.pt --near-mm 500 --far-mm 1200 --out results/left
```

[当前 main 分支源码](https://github.com/siyue1500/RowGuard/archive/refs/heads/main.zip)包含下载脚本和训练配置。旧版 v0.4.0 标签源码可手动把两份权重放进 `models/`，跳过下载命令。温室原始数据与标注未公开。[只有单张照片时如何检测](docs/finetune.zh-CN.md#1-下载并验证模型)

打开 `results/left/index.html` 查看逐帧轨迹与长图检测。去掉 `--groups left` 可分别处理左侧、右侧和左侧 4K 三组。只有一份权重时，去掉 `--consensus-weights models/prior.pt` 即可运行单模型。

[连续帧处理](docs/sweep.zh-CN.md) · [双模型原理与评估](docs/consensus.zh-CN.md) · [已配准数据的 YOLO 用法](docs/yolo.zh-CN.md) · [版本记录](CHANGELOG.md)

## 微调 YOLO 检测效果

下图从左到右依次为原图局部、单模型和双模型结果。青框已计入，橙框待核。三行分别展示遮挡下的重复计数、顶部青果漏计和茎秆误检。

![微调 YOLOv8n 单模型和双模型检测对照](docs/consensus.jpg)

短序列两端的果实可能只出现一次。用左侧第 149–153 帧单独运行时，逐帧确认 63 颗，长图检出 99 颗。长图独有的 37 个位置中，36 个附近存在未计入的轨迹。两路差值不能直接当成漏计数。

## 项目目标与当前功能

| 目标 | 已实现的方法和输出 | 适用条件与局限 |
| --- | --- | --- |
| 保留前排果实轮廓 | 可调毫米范围、多视角深度复核、颜色引导补洞，分别保存严格掩码、预览和深度来源 | 1.2 米是示例上限。补全值有单独标记，不能等同于实测 |
| 减少拼接断裂、重影和果实变形 | [双向光流、虚拟扫描线、全局轨迹和接缝重选](docs/scanline.md)，在原生像素尺度检查邻果和局部形变 | 需要已对齐的 RGB-D 序列与水平位移。遮挡和视差仍可造成漏检或重复 |
| 便于存储和复核 | PNG 保存分析结果，JPEG 4:4:4 用于较小的浏览副本，保留逐轨迹决策记录 | JPEG 有损，压缩率随内容变化 |
| 自动统计红、橙、黄、青果 | [逐帧检测、组内关联、投票判色](rowguard/fruit_count.py)，输出离线报告、编号长图及 CSV | 左侧、右侧、左侧 4K 局部各自统计。实拍使用微调 YOLOv8n。颜色证据不足时记为待判色 |
| 估算单果体积和可见果重 | [原帧实测深度、内参和椭球近似](rowguard/fruit_size.py)，分别报告可测和可估重的颗数 | 体积需要相机内参，估重还需要密度或称重样本。缺少依据时留空 |

**验证边界**　已用三组实拍做局部果心抽查，仍缺少整排逐果真值、卡尺与采收称重验证。计入数量可能包含误报和重复，也可能漏掉遮挡果。报告中的可见果重不能直接当作采收产量。详见[验证记录与局限](docs/validation.md)。

## 已配准数据的单模型复核

已有单类别番茄检测权重时，按[本地 YOLO 使用说明](docs/yolo.zh-CN.md)运行。默认仅标记疑似嵌套框，下例启用抑制。测距范围请根据现场设置。输出保留每一帧的原始框，可用 `--replay` 复算去重对轨迹计数的影响。

```bash
python -m pip install ".[yolo]"
python -m rowguard count captures --yolo models/main.pt --near-mm 500 --far-mm 1200 --suppress-nested --frame-review --out outputs/filtered
```

打开 `outputs/filtered/report.html`，选组后点“逐帧检测与去重”。从果实缩略图可定位到对应帧，查看同一轨迹的不同视角。

## 连续五帧 · 原图和完整拼接结果

上排是第 129 至 125 帧的完整视野。下方保留拼接图全部 1132 × 1280 像素。每移动一次增加 103 列，重叠区域只占一份宽度。

![五张未裁切的相机视图与全高拼接图](docs/row-showcase.png)

[原尺寸预览](docs/row-five.png) · [1.2 米严格前景](docs/row-strict.png) · [基础版与旧整排对比](docs/row-comparison.png) · [算法与实拍复核](docs/scanline.md)

### 靠近斜茎的黄果为什么会变窄

![第 128 帧、原拼接与联合保形的同倍率局部对比](docs/row-pair.png)

原来只识别到右边的橙果，单独校正它会进一步挤窄左边的黄果。现在增加了黄果检测，并用多个视角核对同一对果实的间距。第 128 帧里两颗果心的横向间距为 47 像素，旧图为 34 像素，联合校正后为 46 像素。这个数字只描述图中这对果实。

`scanline` 包含光流配准、全局轨迹、接缝重选、深度复核与局部保形。处理只使用照片、深度和相机位移，不需要神经网络或模型权重。预览包含深度冲突区域，做定量分析请使用严格掩码及来源图。

在仓库根目录用合成数据走通这条流程。实拍图用于展示，仓库不含原始数据集。

```bash
python -m pip install ".[scanline]"
python -m rowguard.scanline_demo --out example-frames
python -m rowguard scanline example-frames/strip.json --out example-run --far-mm 1200
```

[查看合成深度缺口的回归测试](docs/learning.zh-CN.md) · [查看四处实拍边缘细节](docs/row-edges.png)

## 其他检测方法与合成示例

<details>
<summary>展开 OpenCV 基线、公开预训练检测器与合成测试</summary>

以下命令用于对照实验。单独运行 `count_tomatoes.py` 或 `CountTomatoes.cmd` 时，未指定检测器就会启用 OpenCV 规则检测。要运行上面的双模型流程，请使用 `rowguard.sweep`。

### 五帧合成示例

解压源码，用 Python 3.10+ 在项目根目录运行以下命令。此示例使用 OpenCV，普通 CPU 就能跑五帧合成示例，无需 GPU、拍摄数据或模型权重。

```bash
python -m pip install ".[count]"
python -c "from rowguard.demo import fixture; fixture('outputs/demo-source/left/registered')"
python count_tomatoes.py outputs/demo-source --groups left --out outputs/demo-count
```

打开 `outputs/demo-count/report.html`，可看到 5 帧中的 16 次观测归为 4 颗合成果实（红 2、橙 1、青 1）。要试跑从拼接到计数的完整流程，请看[合成序列示例](#从序列到统计报告)。

### 逐帧计数与长图检测

下图对比[两种 OpenCV 计数方式](docs/comparison.zh-CN.md)。青圈是逐帧轨迹的位置，橙框是长图检测结果，粉叉对应抽查时未匹配的果心。

![三组实拍局部，逐帧计数与长图直接检测的差异](docs/compare-opencv.jpg)

[查看重复计数与相邻帧证据](docs/compare-duplicates.jpg) · [版本记录](CHANGELOG.md)

**[OpenCV 计数原理](docs/opencv.zh-CN.md)** · **[果实检测方法与实测图](docs/detectors.md)** · **[技术原理与计算示例](docs/technical.zh-CN.md)** · [中文代码课](docs/learning.zh-CN.md)

### 颜色与形状检测

对照方法用 **OpenCV 颜色与形状规则**寻找果心，再从原图分离相邻果实、用深度排除后排，最后跨帧关联和判色。运行[五帧合成示例](#五帧合成示例)后，可使用同一份输入做对照。

```bash
python -m rowguard.compare outputs/demo-source --groups left --out outputs/demo-compare
```

打开 `outputs/demo-compare/left/index.html`，用进度条移动，滚轮同步缩放，选择“仅未配对”检查差异。`compare` 在独立目录写出两种方法的报告。

<details>
<summary>可选实验 · 使用训练好的 YOLO11n 番茄检测器</summary>

在计数命令后加 `--tomato-acl`，启用 [YOLO11n 番茄检测器](docs/detectors.md)。首次使用会按固定版本下载并校验约 10.8 MB 的权重。可在报告中查看实际使用的检测器。

```bash
python -m rowguard.detector_demo --out outputs/detector-demo
```

这条命令另下载一张公开 RGB 照片，用真实模型画框。查看[实际检测结果](docs/detector-example.jpg)与[照片出处及验证边界](docs/detectors.md)。检测框用来定位果实，是否计入前排还要核对深度和轨迹。

</details>

### 从序列到统计报告

以下命令可在干净的仓库中运行。已有相机数据时，把合成 CSV 换成自己的[对齐 RGB-D 帧、水平位移和深度来源](docs/format.md)。相机位移须事先获得。

```bash
python -m pip install ".[count,scanline]"
python -m rowguard.scanline_demo --out outputs/camera
python -m rowguard.prepare outputs/camera/frames.csv --out outputs/strips/left
python -m rowguard count outputs/strips --groups left --from-strips --near-mm 500 --far-mm 1200 --out outputs/complete
```

查看 `outputs/complete/rows/left/final/strict.png` 和 `outputs/complete/counts/report.html`。本组合成序列预设 6 串、每串 3 颗，用于检查OpenCV 检测器与拼接的衔接。若要用训练权重复现单张照片检测，请使用上方专门的公开实拍演示。

</details>

## 基础拼接和深度修复练习

建议在新的 Python 3.10+ 虚拟环境中执行。安装命令在仓库根目录运行。

```bash
python -m pip install .
python -m rowguard demo --out demo-run
python -m unittest discover -s tests -v
```

先打开 `demo-run/repaired/strict.png`，再看 `events.png` 和 `audit.csv`。示例包含五个横向视图、一个 7 × 7 的错误深度区和一份标定映射。测试要求修复全部 49 个像素，整张结果与合成真值逐像素一致。`demo-run/stitched` 还会演示从已知位移生成基础长图。两条演示路径使用相同的输入帧，各自独立运行。

## 使用自己的数据

要使用实拍演示对应的算法，请先看 [scanline 输入要求和示例](docs/scanline.md)。下面保留两个独立的基础入口。

### 已有水平位移的 RGB-D 序列

准备 [序列清单](docs/format.md)，也可以直接查看 `demo-run/fixture/strip.json`。输入照片需完成 RGB 与深度对齐、方向校正，且相机沿一排植株单向横移。每帧提供左边界的水平像素坐标 `origin`。

```bash
python -m rowguard stitch strip.json --out outputs/base --far-mm 1200
python -m rowguard run outputs/base/input.json --out outputs/review --near-mm 0 --far-mm 1200
```

`stitch` 在相邻光心之间用动态规划寻找接缝，惩罚切穿近处的鲜艳区域。它输出原尺寸长图、前景预览和候选轨迹。输入位移必须事先获得。旋转、明显俯仰和强烈纵向抖动需要上游配准。此基础入口不含相机标定、轨迹位移估算或稠密光流生成。

### 已有全景图、相机帧和候选轨迹

```bash
python -m rowguard run input.json --out outputs/repaired --near-mm 500 --far-mm 1200 --threshold 1.12 --detect
```

- `--near-mm` 与 `--far-mm` 指闭区间，单位毫米。0 深度始终无效。1.2 米是本项目示例值，换场景时应根据相机和前后排距离调整。已有掩码切掉的信息无法仅靠扩大阈值找回。
- `--threshold` 是局部方向缩放比的触发值，无单位。需要上游提供相机坐标映射。没有映射时仍能检测跨缝风险、局部模板匹配和多帧深度支持。
- `--detect` 额外查找两帧一致的候选。仅供复核，避免凭两个视角更改未知果实。
- CLI 要求使用空输出目录。保留输入与输出，可用事件图复核修正范围。

## 自动决策

1. 在轨迹锚点附近比较多帧图像块，检查最佳匹配、远处次峰和支持视角数量。
2. 有映射时，利用局部雅可比矩阵的奇异值比检测方向变形，迭代反求相机坐标。接缝穿过相邻亮果时检查深度连通性与多个内部峰值。
3. 对疑似缺口，至少要求另外两个视角支持相近颜色与深度。优先投影实测值，估算仅允许出现在可靠投影附近。保留深度来源标记。
4. 检查中心覆盖、邻果匹配及多个视角的外观变化。候选之间有冲突时优先保留已有修正。每条候选记录一个决策原因。

## 结果应该怎么看

| 文件 | 用途 |
| --- | --- |
| `strict.png`、`strict.jpg` | 有效深度范围内的前景，包含可信投影和估算值。测量与逐像素分析请用 PNG |
| `preview.png`、`preview.jpg` | 可显示上游保留的冲突边缘，适合快速人工复核 |
| `depth.png`、`source.png`、`donor.png` | 毫米深度、来源类别、本次采用的深度来源帧 |
| `events.png`、`mask.png`、`conflict.png` | 本次处理范围、严格前景、仅供预览的冲突区 |
| `audit.csv`、`summary.json` | 单条轨迹的决定、原因和全景汇总 |

原始样本来自温室侧视场景，颜色和高光规则与灯光条件有关。相似度改善并不能证明果实计数正确。用于计数或表型测量前，建议人工标注一段独立样本并报告漏检、重复与遮挡情况。

## 开发与发布

```bash
python -m pip install -e ".[scanline,yolo]"
python -m docs.render_example
python -m unittest discover -s tests -v
```

[运行代码课](learn.py)可逐步查看一颗果实的处理过程。使用合成回归测试提交改动。请勿将采集图像、深度文件、私有模型和现场路径提交到仓库。此仓库尚未附带开源许可证。
