# RowGuard 怎样识别一颗番茄

[返回首页](../README.md) · [安装与统计](count.zh-CN.md) · [拼接与量尺原理](technical.zh-CN.md)

## 实际用了哪一种检测器

默认执行 `python count_tomatoes.py` 时，程序通过 OpenCV 的颜色、距离变换和形状规则找出果实。它不加载神经网络，也不联网。指定 `--tomato-acl` 后，程序使用训练好的 YOLO11n 番茄检测器来提出候选框。已有自己的番茄检测模型时可选 `--onnx`。三种入口互斥，每次运行只使用一种候选生成方式。

| 步骤 | 默认 OpenCV | 选用预训练模型 |
| --- | --- | --- |
| 定位果心 | HSV 色域、距离峰值、已有轨迹位置 | ONNX 推理、置信度筛选、非极大值抑制 |
| 提取果面 | 区分粗细、轮廓、粘连和反光 | 在模型框内找与果心相连的果面。检测框本身不提供轮廓 |
| 判色 | 对原帧果面加权投票 | 使用同一套红、橙、黄、青规则，另以检测分数加权 |
| 决定是否计数 | 组内关联、穿线或端点、有效距离和视角检查 | 相同。模型没有测量深度或跟踪身份的能力 |

## 默认算法怎样找果实

1. [提取候选](../rowguard/fruit_vision.py)时，将暖色和绿色区域分开。在候选区域内，每个像素都能算出它距最近背景有多远。球状果实通常在中心达到局部最大值，粘连的两颗番茄往往有两个峰值。
2. 沿 32 个方向检查厚度。如果顺着某一方向走出一个果实半径后仍近似等粗，可能是斜茎中轴。程序在切分粘连区之前剔除这类假果心。
3. 回到原生分辨率，依据果心、连通区域和同色邻果分离轮廓。检查宽高、圆度、填充率和反光，降低细枝、支架和叶片的误报。已有拼接轨迹仅提供补充候选。
4. 在[跨帧关联](../rowguard/fruit_association.py)中，按水平位移、深度、大小和颜色代价做一对一匹配。原地停顿只保留代表视角投票。距离不足以确认、颜色分歧、断轨和疑似重复目标进入待核。
5. 每组独立编号。`observations.csv` 记录逐帧检测，`fruits.csv` 按轨迹记录，`summary.csv` 只统计 `counted`。同一粒番茄被看见五次，理想结果是五条观测、一条轨迹和一次计数。

`scanline` 也会寻找果实，以便选择接缝、保护轮廓。`run --detect` 是修复阶段的补充检查。二者都不等同于 `count` 的四色统计，`--tomato-acl` 只替换计数阶段的候选生成。

## 实际运行训练好的模型

安装 `python -m pip install ".[count]"` 后，可直接运行下面的单帧演示，无需自己的采集数据。

```bash
python -m rowguard.detector_demo --out outputs/detector-demo
```

![公开图上的四个模型候选框，文字是检测分数](detector-example.jpg)

照片来自 Braggimedia 的 [Grape tomatoes on the vine](https://commons.wikimedia.org/wiki/File:Grape_tomatoes_on_the_vine.JPG)（CC0）。框和分数由本仓库的演示程序生成。打开 `detections.json` 可核对模型信息、框坐标和检测分数。示例只有 RGB，没有相机深度，不能说明四颗果实都在 1.2 米内。

已有三组配准数据，可从仓库根目录运行下列任一命令，输出使用不同的目录。

```bash
python count_tomatoes.py data/registered-rows --out outputs/classical
python count_tomatoes.py data/registered-rows --tomato-acl --out outputs/yolo
```

也可使用本机默认的目录布局，执行 `python count_tomatoes.py --tomato-acl`。若只提供一组，在命令末尾加 `--groups left` 等对应组名。

### 模型、下载与复现

- 选用 [AitorConS/tomatoACLv1](https://huggingface.co/AitorConS/tomatoACLv1) 的 [固定版本 ONNX](https://huggingface.co/AitorConS/tomatoACLv1/tree/a228d44bdf24306cedec6d433da093242c4fb05d)，由作者训练用于番茄检测。使用前请查看模型页的说明和适用条件。
- 只在首次选择此模型时下载 10,814,128 字节，缓存到用户主目录的 `.cache/rowguard/`。模型的 SHA-256 为 `993908fcb60285115a53a9f5e4a47d0bbe6e1ca312c17ca6e5a493ca3a7514bd`。每次使用前校验。仓库不重新分发权重，校验失败会报错，程序不会偷偷改用其他检测器。
- 检测在本机由 OpenCV DNN 执行。程序按比例补边到 960 × 960，RGB 值除以 255。实测输出为 `[1, 5, 18900]`，包括框的四个参数和一个番茄分数。默认检测阈值为 0.25，非极大值抑制的 IoU 阈值为 0.45。
- `--tomato-acl` 只需下载模型。`detector_demo` 还会下载公开样例照片。两个入口都不会将本地照片上传到服务器。离线时可直接传入已经保存的模型文件。

```bash
python count_tomatoes.py data/registered-rows --onnx models/tomatoACLv1.onnx --classes 1 --input-size 960 --threshold 0.25 --out outputs/offline
```

### 结果中的三个不同分数

| 字段 | 具体含义 |
| --- | --- |
| `detector_score` | ONNX 对该框的分数，默认 OpenCV 路径留空。逐果表取代表帧 |
| `quality` | 轮廓形状与画边截断影响的质量值，逐果表取独立视角的中位数 |
| `confidence` | 轨迹中获胜颜色的加权票数占比，与模型检测分数分开记录 |

`report.html` 显示当前组的检测方式。`summary.json` 的 `detector` 和 `detector_config` 可核对模型、文件摘要、类别数、输入尺寸及阈值。比较两个方法时应按原帧位置对应同一果实，不同运行的编号可能不同。

## 检查到了什么程度

- 在上述公开照片上使用 OpenCV 4.10 和默认阈值，模型输出 4 个框，4 个通过果面提取。单帧样例没有独立标注，不能据此计算准确率。
- 在同一照片上取 5 个重叠窗口，赋予模拟深度并明确标记为估算值。一次运行得到 23 次观测、7 条轨迹，其中 1 条计入、6 条待核，体积和重量为空。这是接口联通性检查，平移裁窗不具有真实相机的多视角几何。
- 两种检测器在夜间高光、密集青果、遮挡和远处小目标上都可能失败。确认哪一种更适合自己的相机，需要另选实拍区段，按物理果实编号分别核对漏计、重复、误报与颜色分类。
