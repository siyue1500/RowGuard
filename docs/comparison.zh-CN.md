# 两条检测路径如何对照

[返回主页](../README.md) · [本地微调 YOLO 的逐框复核](yolo.zh-CN.md)

默认比较逐帧 OpenCV 轨迹和长图直接检测。前者保留多视角，后者容易受拼接接缝、形变和遮挡影响。两路输出按组分别检查，另一种算法的结果不能代替人工标注。

## 运行

先安装 `python -m pip install ".[count]"`。将 `captures` 换成配准数据根目录。可以加 `--groups left` 仅运行左侧。

```bash
python -m rowguard.compare captures --near-mm 500 --far-mm 1200 --out outputs/compare-pano
python -m rowguard.compare captures --tomato-acl --near-mm 500 --far-mm 1200 --out outputs/compare-acl
```

第一条从每组 final 目录读取 preview、depth、source 和 mask 四张 PNG，或使用清单定义的 panorama。第二条使用预训练 tomatoACL 模型，首次运行需要下载并校验权重。两次比较的 A 均为 OpenCV 逐帧观测加轨迹。B 分别为长图直接检测和预训练 YOLO 加轨迹。自有单类 PyTorch 权重使用 [count 的 --yolo 选项](yolo.zh-CN.md)。

打开每组的 index.html，先看未配对的位置，再看附近轨迹。matching.csv 按长图坐标一对一配对，neighbors.csv 给出同一方法内距离较近的候选。只在一侧出现不一定是漏检，可能是另一侧误检，或者果心偏移超出半径。两颗相邻果实也可能触发重复提示。

## 参考点

可传入 `--points labels`。每组选用同名 CSV，例如 left.csv。坐标按原生像素记录。长图比较需要 x、y 两列，逐帧比较另需从 0 开始的 frame 列。可选 certainty 列只保留 clear。references.csv 分别列出可见点和传感器支持子集。普通图汇总半径为 12 像素，其他分辨率按清单 scale 成比例放大。不要把已用于调参的局部参考点命中率当作独立测试集精度。

![逐帧与长图检测差异](compare-opencv.jpg)

![邻近位置复核](compare-duplicates.jpg)

![预训练检测器与逐帧 OpenCV 对照](compare-yolo.jpg)
