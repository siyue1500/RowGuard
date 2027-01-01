# 用自己的番茄照片微调 YOLOv8n

[返回首页](../README.md) · [两个公开模型](https://github.com/siyue1500/RowGuard/releases/tag/v0.4.0) · [推理与评估](consensus.zh-CN.md) · [训练配置](../training)

**先用公开模型跑自己的照片。** 如果经常漏掉顶部青果、把果萼识别成果实，或相邻两颗只出一个框，再针对这些情况补标。两份权重都只检测一个类别 `tomato`。红、橙、黄、青由后续程序判定，单张照片的框数也不能直接累加作为整排果数。

## 1. 下载并验证模型

在当前 main 分支的项目根目录运行。本次实验环境为 Windows、Python 3.11.7、PyTorch 2.5.1+cu121、Ultralytics 8.3.40。建议在独立环境中先按设备安装 PyTorch 和 torchvision，再安装项目依赖。

```bash
python -m pip install ".[scanline,yolo]" "ultralytics==8.3.40"
python download_models.py
yolo detect predict model=models/main.pt source=sample.jpg imgsz=1920 conf=0.25 iou=0.50 max_det=200 project=results name=photo
```

将 `sample.jpg` 换成自己的彩色照片。在 `results/photo` 查看画框图。这里是单模型试跑，只要 RGB。前排筛选、跨帧去重和长图需要[准备 RGB-D 序列](format.md)。只下载了 v0.4.0 标签源码时，请手动将下表两个附件放入 `models/`。下载脚本和本教程随 main 分支提供。只加载可信来源的 PyTorch 权重。

| 文件 | 用途 | 发布文件 SHA-256 |
| --- | --- | --- |
| [main.pt](https://github.com/siyue1500/RowGuard/releases/download/v0.4.0/main.pt) | 整图微调第 12 轮，原图和镜像检测 | `d0d3aba3e52f25b3afdb6d6567816788d840a957b1d91ef93b77926448d3409b` |
| [prior.pt](https://github.com/siyue1500/RowGuard/releases/download/v0.4.0/prior.pt) | 难例补训的最佳轮，复核低分框 | `3d343cfff50f426cd506aec23b990cf85a51bf759a8fa5696c8909c671553279` |

公开文件保留模型结构、权重、类别和必要元信息，删除了本地路径、训练记录及优化器状态。每份均与原件逐项比对了 355 项模型状态。重新打包会改变文件校验值。可以从这些权重发起新一轮微调，不能用它们恢复旧优化器进度。模型沿用检查点中的 [Ultralytics AGPL-3.0 许可信息](https://ultralytics.com/license)。

## 2. 先分组，再画框

原始实验使用模型辅助预标和逐图复核，包含弱标注及助手复核的框，未经独立专家逐果验收。以下是新数据的建议做法。

1. **先拆分场景。** 尽量将不同植株行、日期或不重叠的连续区段分给训练、验证、最终测试。相邻帧可能拍到同一颗果，同一帧的裁块、镜像和原图留在同一个集合。最终测试图不用于选轮次、调阈值或挖难例。
2. **用旧模型预标，再逐张校对。** 重点看图像顶部、叶片遮挡、绿色小果、红果反光和密集果串。按可见轮廓画紧框。能确认同一颗被茎遮成两块时合成一个框，两颗贴在一起且能区分时分别画框。查看相邻帧帮助判别，不推测不可见的整颗轮廓。
3. **加入反例。** 可用只有叶子、切口、绑带和高光的裁块，每张配一个空标签文件。含果裁块要标完里面能确认的目标。难以判断的区域应复核或避开，避免把漏标果实当背景训练。
4. **保留两种尺度。** 难例集用局部图训练，混入常规样本。整图集保留原始视野，覆盖相机两侧、不同距离和分辨率。新数据较少时可直接从公开的 `prior.pt` 做第 4 节的整图训练。

YOLO 每张图配同名 `.txt` 文件，每行一颗果，格式为 `0 cx cy w h`。例如一张 720 × 1280 图上，框左上角 (324, 576)，右下角 (396, 704)，中心和宽高分别除以图宽、图高后，标签文件中写入以下一行。

```text
0 0.500000 0.500000 0.100000 0.100000
```

4K 图按自己的像素宽高归一化。裁剪、缩放和补边后要同步更新标签。在训练前把标签画回图像复查。

## 3. 准备自己的目录

```text
data/
  patches.yaml
  full.yaml
  patches/
    images/train/    images/val/
    labels/train/    labels/val/
  full/
    images/train/    images/val/
    labels/train/    labels/val/
```

在 `data/patches.yaml` 中填写如下内容。将第一行替换为本机绝对路径，Windows 可用正斜杠。复制为 `data/full.yaml`，把第一行目录改为整图集 `full`。这两个文件描述照片和标注的位置。仓库的 `training/*.yaml` 只描述训练参数。

```yaml
path: /absolute/path/to/data/patches
train: images/train
val: images/val
names:
  0: tomato
```

## 4. 用自己的样本继续微调

下面从公开权重起步，使用项目最后两轮的参数。使用 NVIDIA 第 0 张显卡时指定 `device=0`，CPU 可改为 `device=cpu`。显存不足先减小 batch，内存不足可加 `cache=False`。每次使用新的实验名，并按实际生成的输出目录衔接下一步。

**第一步，难例补训。** 从公开辅助模型继续学习自己拍摄的难例。输入 384，batch 8，14 轮，冻结前 4 层，AdamW 初始学习率 0.00015。使用弱旋转、缩放、水平翻转和少量 Mosaic，最后 4 轮关闭 Mosaic。

```bash
yolo detect train cfg=training/row.yaml model=models/prior.pt data=data/patches.yaml project=results name=row device=0
```

取 `results/row/weights/best.pt` 作为新辅助模型。保留旧文件，便于在相同照片上比较。

**第二步，整图微调。** 接着加载第一步的最佳权重。输入 1280，batch 2，12 轮，冻结前 8 层，AdamW 初始学习率 0.000085，关闭 Mosaic。只训练这一阶段时，将命令里的 `model` 换成 `models/prior.pt`。

```bash
yolo detect train cfg=training/full.yaml model=results/row/weights/best.pt data=data/full.yaml project=results name=full device=0
```

本项目事先选定末轮 `results/full/weights/last.pt` 作为主模型。评估新场景时也可以先在验证集比较 `best.pt` 和 `last.pt`，选定后再跑独立测试。训练输入 1280 与推理输入 1920 是两个不同的设置。

## 5. 对照检查后再换模型

先用相同的图像和参数比较微调前后。下面两条命令分别评估公开主模型与新主模型。

```bash
yolo detect val model=models/main.pt data=data/full.yaml split=val imgsz=1920 batch=1 device=0 project=results name=before
yolo detect val model=results/full/weights/last.pt data=data/full.yaml split=val imgsz=1920 batch=1 device=0 project=results name=after
```

查看每次训练的 `results.csv` 和验证图，逐项复查漏检、重复框、果萼误检与粘连果。Ultralytics 的验证统计和本项目固定阈值的单帧评估口径不同。双模型还要在相同的 RGB-D 序列上复跑，检查逐帧轨迹与长图是否对应。

```bash
python -m rowguard.sweep captures --groups left --yolo results/full/weights/last.pt --consensus-weights results/row/weights/best.pt --near-mm 500 --far-mm 1200 --out results/review
```

跳过难例补训时，辅助模型填 `models/prior.pt`。打开 `results/review/index.html` 查看未配对果实。使用[独立标注评估流程](consensus.zh-CN.md)统计明确目标的匹配、遗漏与额外框。跨帧去重还需要整排唯一果实 ID。

## 6. 公开模型的实际训练记录

原始实验从通用 `yolov8n.pt` 起步，按下表顺序训练。每阶段都加载上一阶段的 `best.pt` 重新启动训练。最后发布第六阶段的 `best.pt` 和第七阶段的 `last.pt`。训练样本数包含裁块及多次增广，同一颗果可能多次出现。

| 配置 | 样本准备 | 训练图 / 框 | 输入 | 轮次 | 初始学习率 |
| --- | --- | ---: | ---: | ---: | ---: |
| [plain](../training/plain.yaml) | 用 OpenCV 轨迹和深度筛弱标注，保留原始高光 | 243 / 3787 | 448 | 15 | 0.0012 |
| [correction](../training/correction.yaml) | 校对局部框，补充漏果 | 255 / 3901 | 448 | 10 | 0.00025 |
| [native](../training/native.yaml) | 增加接近原图尺度的裁块 | 297 / 4180 | 448 | 10 | 0.00022 |
| [fullfix](../training/fullfix.yaml) | 校对 6 张整图的 338 个框，结合裁块训练 | 406 / 5965 | 512 | 16 | 0.00016 |
| [hardfix](../training/hardfix.yaml) | 提高遮挡、边界和青果难例的采样频率 | 408 / 4714 | 384 | 18 | 0.00027 |
| [row](../training/row.yaml) | 加入三组难例和无果负样本 | 594 / 5992 | 384 | 14 | 0.00015 |
| [full](../training/full.yaml) | 用完整原图适配整帧检测 | 16 / 901 | 1280 | 12 | 0.000085 |

- **难例集**　从漏检、误检和断轨处筛出 56 个区域。35 个用于训练，其中 12 个无果，18 个留作检查，3 个模糊区域舍弃。含果区域做 6 种缩放与位置变化，无果区域做 4 种，得到 186 个新样本。前六阶段沿用 34 张弱标注验证切片选权重。
- **整图集**　旧模型预标后对照原图、局部和相邻帧校正。训练集删除 21 框、增加 2 框、调整 4 框，最终 16 张共 901 框。另有 4 张检查图共 181 框。
- **最终评估**　另留 9 张图，322 个明确框，62 个不确定区域。双模型匹配 317 个明确框，额外预测 29 个。相邻帧可能仍有同一植株，不能据此推断新温室的整排计数误差。

公开内容包括两份模型、各阶段的训练参数和方法。原始照片、深度图、逐图标签、早期中间模型均未公开。上面的继续微调示例使用你自己的样本，无法逐位重建原始训练。
