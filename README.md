# RowGuard RGB-D

**面向温室行扫描的番茄长图拼接、果实轮廓修复与逐轨迹审查**

[中文代码课 · 从一颗果实读懂拼接与修复](docs/learning.zh-CN.md) · [运行练习](learn.py)

[English guide](docs/english.md) · [输入与输出格式](docs/format.md) · [验证记录与局限](docs/validation.md)

RowGuard 在重叠的 RGB-D 视图中追踪果实，检查接缝、局部拉伸和深度空洞。可靠时从同一张照片取回果实区域，或从其他视角投影边缘深度。无法消除歧义时保留原图，在 CSV 中给出原因。基础入口使用 NumPy 和 OpenCV，扫描线流程另需 SciPy 和 Numba。两者都能在 CPU 上运行，无需训练、网络服务或模型权重。

## 实拍演示 · 连续五帧拼接

![上方为五个实拍视图，下方为扫描线拼接预览的上部](docs/row-showcase.png)

[完整预览](docs/row-five.png) · [1.2 米严格前景](docs/row-strict.png) · [与基础版及旧版整排对比](docs/row-comparison.png) · [五帧流程逐步说明](docs/scanline.md)

v0.2.0 的 `scanline` 使用光流配准、全局轨迹、接缝重选与局部保形。下图由左至右为配准彩色图、改动前的五帧预览和新预览。冲突像素只进入预览。定量分析请结合严格掩码与深度来源。

![黄果、青果和低垂果串的边缘对比](docs/row-edges.png)

在仓库根目录用合成数据走通这条流程。实拍图用于展示，仓库不含原始数据集。

```bash
python -m pip install ".[scanline]"
python -m rowguard.scanline_demo --out example-frames
python -m rowguard scanline example-frames/strip.json --out example-run --far-mm 1200
```

## 基础版合成测试

![合成回归测试。左图为错误深度导致的黑色缺口，中间标出投影的 49 个像素，右图为修复结果](docs/synthetic.png)

上图来自随包生成的合成测试。每一块颜色都能回溯到输入像素。真实果实受反光、遮挡和视差影响，具体效果需逐场景验证。

## 快速运行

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
python -m pip install -e ".[scanline]"
python -m docs.render_example
python -m unittest discover -s tests -v
```

使用合成回归测试提交改动。请勿将采集图像、深度文件、私有模型和现场路径提交到仓库。此仓库尚未附带开源许可证。
