# 本地 YOLO 检测、去重和轨迹复核

先看 [RGB-D 输入约定](format.md) 和 [计数手册](count.zh-CN.md)。本流程处理已配准序列。单张彩色照片可以做目标检测，但缺少前排深度和多视角轨迹依据。未指定模型时仍走原有 OpenCV 流程。

已有横移清单、需要重新拼接和独立检测长图时，见[可调帧数的两路统计](sweep.zh-CN.md)。下方单独计数入口可选 `--recover-tracks`，输出补计记录与组内验证结果。

## 跑一次完整计数

在仓库根目录安装可选依赖。准备可信的单类别番茄检测权重 `models/main.pt`。在 main 分支根目录运行 `python download_models.py` 获取[公开权重](finetune.zh-CN.md)。实拍序列和训练标签不公开。不要加载来源不明的 PyTorch 检查点。

```bash
python -m pip install ".[yolo]"
python -m rowguard count captures --yolo models/main.pt --near-mm 500 --far-mm 1200 --suppress-nested --frame-review --out outputs/filtered
```

输入示例为 `captures/left/registered/input.json`。右侧和左侧 4K 使用 `right` 与 `left_4k`。只跑左侧可加 `--groups left`。每组独立建立轨迹，左侧 4K 可能与左侧重叠，不能直接相加。已有输出请另选空目录。运行结束打开 `outputs/filtered/report.html`。

- 在组内选“逐帧检测与去重”，左右查看原始框和筛选后的框。拖动进度条或播放，滚轮放大，拖动画面平移。橙色小框是嵌套候选。左右框数相同通常表示该帧没有抑制。
- 点击框可看状态和轨迹编号。选择同一轨迹的帧号可在不同视角间跳转。框号仅在当前帧有效，轨迹编号仅在本次运行的当前组有效。
- 在主报告选择待核或已计入，点击缩略图后选择“定位到该轨迹的原帧”。右侧下拉列表可以只显示进入轨迹或已计入轨迹的框。每帧的框数不能累加为果实总数。
- `--frame-review` 写出整帧 JPEG 彩色预览，保留背景，供本地复核。预览不用作分析。分享前检查隐私，不要提交输出目录。

## 一次推理，复算不同规则

```bash
python -m rowguard count captures --replay outputs/filtered --near-mm 500 --far-mm 1200 --out outputs/unfiltered
```

回放仅需要 `.[count]`。读取每组保存的全部原始预测，即使首次运行已抑制小框也能恢复。逐帧核对相机组、帧数、顺序、分辨率与 BGR 像素摘要。重新读取当前深度、来源图和位移，重新计算轮廓、轨迹及判色。缓存不校验深度与位移版本，单独比较开关时请保持这些输入不变。要修改推理参数需要重新运行模型。

| 选项 | 行为 |
| --- | --- |
| `--yolo` | 仅接受本地单类 detect 模型。与回放、ONNX 和 tomatoACL 互斥 |
| `--device` | 如 `0` 或 `cpu`，默认由模型库选择 |
| `--input-size`、`--threshold`、`--nms-iou`、`--max-det` | 本地 YOLO 默认长边 1920、分数 0.25、NMS 0.50、每帧上限 200。密集场景需检查是否触顶 |
| `--near-mm`、`--far-mm` | 示例取 500 和 1200，默认 0 和 1200，深度 0 始终无效。按相机和行距设置 |
| `--suppress-nested` | 默认只标记。开启后在轮廓提取前抑制疑似重复小框 |
| `--nested-rule` | 读取 JSON，可只写需要改变的阈值。搭配抑制开关才会改变计数输入 |

## 代码怎么读

1. [fruit_yolo.py](../rowguard/fruit_yolo.py) 在原始图像上运行模型。保存标准 NMS 后的 `[x1, y1, x2, y2, score]`，坐标映射回原图。模型只负责找到番茄，后续用果面颜色区分红、橙、黄、青。
2. [fruit_boxes.py](../rowguard/fruit_boxes.py) 在同一帧内计算小框覆盖率，分母为小框面积。若小框面积是大框的一半且完全位于大框内，IoU 只有 0.5，覆盖率则达到 1。重复框规则同时要求高覆盖、明显的面积差和置信度差。多个大框符合时取分数最高者。仅此判断沿用旧复核页的两位小数，轮廓与关联使用原始精度。
3. [fruit_vision.py](../rowguard/fruit_vision.py) 在框内恢复果面并检查重叠。无可用轮廓、掩码重叠被淘汰或超出有效高度的框可能没有观测。
4. [fruit_association.py](../rowguard/fruit_association.py) 比较相机位移、深度、外观和半径，建立跨帧一对一关联。每条轨迹只投一次最终颜色票。未过中心线的中间残段、单视角、深度证据不足、判色冲突或疑似重复的轨迹留待复核。
5. [fruit_count.py](../rowguard/fruit_count.py) 独立汇总各组。[fruit_viewer.html](../rowguard/fruit_viewer.html) 用原始框号连接预测和轨迹。开关可能改变轨迹连接或判色，少一个候选框并不一定少计一颗果实。

默认规则可另存为 JSON。小框分数严格小于 small_max，大框分数至少为 large_min。小框分数至多为大框的 score_ratio 倍，面积严格小于大框的 area_ratio 倍，被覆盖比例至少为 coverage。

```json
{"coverage":0.86,"area_ratio":0.68,"small_max":0.50,"large_min":0.65,"score_ratio":0.60}
```

## 核对结果

| 组内文件 | 用途 |
| --- | --- |
| detections.json | 所有帧的原始框、图像摘要、模型摘要、运行配置和疑似嵌套关系。空帧也保留 |
| boxes.csv | 每个原始框一行。按 frame 和 box_index 定位，owner 是同帧大框号，coverage 是覆盖率，track 对应轨迹编号 |
| observations.csv、fruits.csv | 逐帧轮廓与测深、整条轨迹的判色、状态和理由 |
| summary.json | 分列原始框、疑似嵌套、实际抑制、保留框、观测和正式计数 |
| frames.html、frames/ | 可选逐帧页面及其图像。移动时保留组内目录结构 |

`suppressed` 表示小框被主动抑制，`no_observation` 表示没有进入轨迹。其余状态对应轨迹的 `counted`、`review`、`excluded`。仅 counted 进入四色合计。深度来自传感器或视差，缺少可靠依据时不强行计入。没有有效标定和称重依据时，体积和重量留空。

独立测试可运行 `python -m unittest discover -s tests -p test_yolo_boxes.py -v`，使用合成数据与模拟模型，不需要下载权重。
