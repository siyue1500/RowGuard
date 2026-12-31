# 从五张照片到一份番茄清单

一颗番茄在五张相邻照片中出现，程序会先得到多次观测，再尝试把它们串成一条轨迹。清单只给通过检查的轨迹计一次。长图用于定位和复核。拍摄时被叶片完全遮住的果实无法从照片里可靠计量。

## 先选入口

| 手里的数据 | 从哪里开始 | 先看哪个结果 |
|---|---|---|
| 没有相机数据 | 下方五帧示例 | 每个编号对应的原帧局部 |
| 对齐的颜色、深度和已知横移位置 | `prepare` → `count --from-strips` | `rows/left/final/strict.png` |
| 已有 `left/registered/input.json` 等配准清单 | `count` | `report.html` |
| 想核查逐帧计数和长图计数为什么不同 | [compare](comparison.zh-CN.md) | `left/index.html`，选“仅未配对” |
| 只有一张普通彩照 | [果心检测函数](../rowguard/fruit_vision.py)可给出候选 | 没有深度与运动信息时无法确认前排或跨帧身份 |

### 第一次运行

在仓库根目录使用 Python 3.10 或更高版本。默认检测使用 NumPy、OpenCV 和 SciPy，不下载权重。下面创建五张合成图，给每个阶段指定独立输出目录。再次执行时请换一个空目录。

```bash
python -m pip install ".[count]"
python -c "from rowguard.demo import fixture; fixture('outputs/example/left/registered')"
python -m rowguard count outputs/example --groups left --near-mm 500 --far-mm 1200 --out outputs/inventory
python -m rowguard.compare outputs/example --groups left --near-mm 500 --far-mm 1200 --out outputs/comparison
```

1. 打开 `outputs/inventory/report.html`，可看到 4 个计入编号。按编号到 `left/observations.csv` 找到同一轨迹的多行记录。帧从 0 开始，坐标从图像左上角算起。
2. 打开 `outputs/comparison/left/index.html`。本版本合成例中，逐帧法计入 4 个，长图法计入 3 个。切换“仅未配对”，观察同一位置两边的差异。
3. 到 `outputs/comparison/left/matching.csv` 查缺少配对的一行。表中空白只表示在匹配距离内没有分配到另一侧中心。要判定漏计，应再看原帧。

### 用自己的序列

安装 `python -m pip install ".[count,scanline]"`，额外依赖 Numba。当前完整扫描线流程针对单向横移相机。普通输入宽 720 像素、4K 示例宽 2160 像素，尺度分别为 1 和 3。方向、重叠范围和高度限制见 [scanline](scanline.md)。相机位移须事先获得。

每组准备一个 UTF-8 CSV。示意中的图像文件需自行提供，`origin` 是该帧左边界在长图上的横向像素坐标。它不是帧号或实际移动的毫米数。

```csv
rgb,depth,origin,source
rgb/000.png,depth/000.png,0,source/000.png
rgb/001.png,depth/001.png,103,source/001.png
```

各帧的 RGB、深度和来源图须同尺寸且逐像素对齐。颜色图是 8 位三通道，深度图是 16 位单通道毫米值，0 表示无数据。来源图是 8 位单通道，1 为传感器实测，2 为时序投影，其他补全值保留各自来源。只有在每个非零值均为原始实测时才可省略 source 列并加 `--sensor-depth`。

```bash
python -m rowguard.prepare data/left/frames.csv --out outputs/strips/left --scale 1 --reference-mm 800
python -m rowguard count outputs/strips --groups left --from-strips --near-mm 500 --far-mm 1200 --out outputs/full
python -m rowguard.compare outputs/full/rows --groups left --near-mm 500 --far-mm 1200 --out outputs/audit
```

- `--near-mm` 和 `--far-mm` 控制闭区间。`count` 默认 0–1200，`compare` 默认 500–1200。做对比时两边显式传相同数值。更换棚架或相机位置后应按实际前后排距离调整。扩大范围不会恢复已被上游掩码删掉的信息。
- `--reference-mm` 是横移换算涉及的参考深度，和前景上限用途不同。4K 示例用 `--scale 3`。
- 分别处理 `left`、`right`、`left_4k`。只有一个组时显式传 `--groups left`。三组都齐全才可省略该选项。4K 可能只覆盖同一排的一段，不能把三组数量相加当作总产量。

## 顺着代码看一个果实

| 步骤 | 程序做什么 | 看哪里 |
|---|---|---|
| 1. 配准与拼接 | 利用已有水平位移和局部光流找对应位置。接缝尽量绕开高代价区域，按轨迹安排归属并检查局部形变。 | [scanline.py](../rowguard/scanline.py)、[原理与示意](technical.zh-CN.md) |
| 2. 前景与深度 | 利用邻帧和局部颜色、深度证据处理孔洞，区分可见轮廓和符合深度条件的像素。证据不足时保留缺失。 | [pipeline.py](../rowguard/pipeline.py)、[深度复核](../rowguard/depth_refine.py) |
| 3. 逐帧检测 | 将图像转换为 HSV，分别寻找青色与暖色区域。距离变换的局部峰值给出可能的果心。结合已有果心提示，检查高光、圆度、细长茎秆和相邻果面，再抑制重叠掩码。 | [fruit_vision.py](../rowguard/fruit_vision.py) 中的 `_peaks`、`_refine`、`detect_frame` |
| 4. 判定前排 | 在果实中心区优先提取可靠实测深度。没有实测时，尝试用多个位置的视差估计并与已有深度交叉核对。 | [fruit_association.py](../rowguard/fruit_association.py) 中的 `core_depth`、`disparity` |
| 5. 关联去重 | 用位移、纵向偏差、尺度、深度及颜色构造候选连接。全局求解后，接近同一相机位置的连拍只保留较好的观测。 | [轨迹求解](../rowguard/tracks.py)、`associate`、`poses` |
| 6. 定位与判色 | 对穿过图像中心线的轨迹插值定位，端部轨迹另行处理。按观测质量汇总四种颜色的票数；检查断轨与疑似重复。 | `locate`、`decide`、`guard_fragments` |
| 7. 报告 | 每组分别写出轨迹、观测、判定理由与图像。 | [fruit_count.py](../rowguard/fruit_count.py)、[fruit_report.py](../rowguard/fruit_report.py) |

**虚拟扫描线示例。** 图宽 720，中心线在 x=360。两帧横向起点分别为 1000 和 900，同一果心在帧内从 320 移到 420。它在两帧之间走了 40% 时过线，插值得到长图位置 360 + 1000 − 0.4 × 100 = 1320 像素。算法还会检查轨迹提示与定位是否一致。只在中途短暂露面、没有过线证据的轨迹可能进入待复核区。

## 输出怎样读

`count --from-strips` 在输出目录中生成 `rows/<组>/final/` 和 `counts/`。直接从配准清单运行 `count` 时，统计结果就在指定输出目录下。

| 文件 | 用途 |
|---|---|
| `preview.png` / `strict.png` | 前者保留供观察的边缘，后者只保留严格掩码内的颜色。看起来完整的轮廓不保证每个像素都具有实测深度。 |
| `mask.png` / `depth.png` / `source.png` | 按掩码选择深度，并结合来源区分测量与补全。定量分析使用 PNG。 |
| `preview.jpg` / `strict.jpg` | 便于浏览的有损压缩副本，压缩效果随画面内容变化。 |
| `summary.csv` / `report.html` | 每组汇总、离线查看、跳转到逐果明细。 |
| `fruits.csv` / `observations.csv` | 前者每条轨迹一行，后者每次观测一行。按组和编号关联。`counted` 进入统计，`review` 待核，`excluded` 排除。 |
| `annotated.jpg` / `thumbs/` | 长图编号与代表帧局部。缺少合适的长图时仍可保留统计表。 |

### 体积和重量需要什么

[尺寸模块](../rowguard/fruit_size.py)使用原帧果实掩码、实测深度和相机内参估计横径与纵径。近似旋转椭球的体积为 π × 横径² × 纵径 / 6，毫米尺寸换算到立方厘米还需除以 1000。多视角取中位数，离散过大时不输出。估重还需提供密度或配对的体积、重量样本。复制[标定模板](../tomato_calibration.example.json)，按[计量说明](count.zh-CN.md)传入 `--calibration`。空白表示证据不足，不能按零克处理。

### 常见问题

- **红果被算两次**。先查同一帧是否就有两个局部框，再查轨迹有没有断开后重新编号。看[重复计数实例](compare-duplicates.jpg)。
- **青果数量异常高**。检查叶片、花萼、支架和茎秆是否被识别为果实。它们与果实可能处在同一深度。
- **漏计很多**。先在原始帧看有没有检测到，再查 `fruits.csv` 的 `reason`。多果合框、单视角、未过中心线和测距冲突的处理方式不同。
- **程序如何使用原图**。默认在本地读写。离线报告会包含实拍局部或图块，分享前应像对待原图一样审查。仓库只提供代码、合成示例和选定的对照图。
