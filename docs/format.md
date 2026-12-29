# 文件格式与坐标约定

所有输入路径相对清单文件所在目录。坐标以左上角为原点，向右、向下为正，采用零起始整数像素。请使用可信本地清单。禁止将包含本机路径、真实照片或深度数据的清单提交至公开仓库。

## 从 CSV 生成清单

每个相机组使用单独的 UTF-8 CSV。路径相对 CSV 文件，遇到逗号时用双引号包围。已经有深度来源图时，使用四列。

```csv
rgb,depth,origin,source
rgb/a.png,depth/a.png,160,source/a.png
rgb/b.png,depth/b.png,80,source/b.png
rgb/c.png,depth/c.png,0,source/c.png
```

```bash
python -m rowguard.prepare data/frames.csv --out outputs/strips/left --scale 1 --reference-mm 800
```

只有在深度图完全来自传感器时，才可删去 `source` 整列并显式添加 `--sensor-depth`。这样会把非零值标为实测 1，零值标为未知 0。已经插值或补齐的深度需要原始来源图。两种输入不能混用。

命令按帧检查类型、尺寸与横移顺序，产生 `strip.json`，保留对原 RGB-D 文件的引用。请保持原始文件可访问。它不替代相机标定、RGB 与深度配准或位移测量。标准拼接要求有重叠、单向横移，输入宽度为 720 或 2160 像素，详见[采集要求](scanline.md)。计数与拼接都读取 `reference_mm`，默认 800 毫米。该参数定义 `origin` 位移对应的物理平面，和筛选前景距离的 `--far-mm` 分开。

## 横移序列

```json
{
  "scale": 1,
  "frames": [
    {"rgb": "rgb/a.png", "depth": "depth/a.png", "source": "source/a.png", "origin": 96},
    {"rgb": "rgb/b.png", "depth": "depth/b.png", "source": "source/b.png", "origin": 48},
    {"rgb": "rgb/c.png", "depth": "depth/c.png", "source": "source/c.png", "origin": 0}
  ]
}
```

- `rgb` 是 8 位三通道图像，`depth` 是与 RGB 对齐的单通道 16 位毫米 PNG，0 表示无效。所有帧等大，坐标系一致。`source` 是同尺寸的单通道 8 位来源图。值 1 表示传感器有效读数，2 表示时序投影，其他估算方式使用 3 及以上。缺省视为未知来源 0，不能作为直接测量的投影依据。
- `origin` 是这张照片在全景坐标中的左边界。相邻帧需有重叠，位置严格递增或严格递减。先去除重复位置的停顿帧。程序会将最小左边界平移到零。建议使用三帧以上连续观察。
- `scale` 是检测窗口相对参考采样密度的整数倍率。示例中果实半径约 5–20 像素，选择 1。若同一视野的半径约为 15–60 像素，可选择 3。全景输出始终使用输入像素尺寸。
- `stitch` 使用有界的横向重叠区和逐行最小代价路径。输入任一帧宽高必须小于 32767，最终宽度不超过 65500。过长序列请分段运行。检测、时间关联和修复都使用启发式阈值。

## 已有全景

运行 `demo` 查看完整的 `fixture/input.json` 以及 `stitched/input.json`。基础结构如下。示例中的坐标描述同一颗果实在三帧中的移动。

```json
{
  "version": 1,
  "scale": 1,
  "sharpen": false,
  "panorama": {"rgb": "panorama.png", "depth": "mm.png", "source": "type.png"},
  "frames": [
    {"rgb": "a.png", "depth": "za.png", "source": "sa.png", "origin": 96},
    {"rgb": "b.png", "depth": "zb.png", "source": "sb.png", "origin": 48},
    {"rgb": "c.png", "depth": "zc.png", "source": "sc.png", "origin": 0}
  ],
  "tracks": [
    {
      "id": "example-a", "state": "split", "stable": true, "x": 320, "y": 174,
      "obs": [
        {"i": 0, "x": 224, "y": 174, "r": 14, "z": 720, "q": 0.75},
        {"i": 1, "x": 272, "y": 174, "r": 14, "z": 724, "q": 0.87},
        {"i": 2, "x": 320, "y": 174, "r": 15, "z": 719, "q": 0.68}
      ]
    }
  ]
}
```

`panorama` 可另含 `mask` 和 `visual`，分别为严格前景与预览掩码，单通道非零为保留。后者必须包含前者。若不提供掩码，则由深度区间决定。`sharpen` 控制对新取样像素的局部清晰度补偿，默认开启，已知上游没有锐化时建议关闭。

轨迹的 `x,y` 使用长图坐标。观测 `obs` 的 `x,y,r` 使用对应照片的中心和半径。`i` 是 `frames` 中的零起始索引，`z` 是毫米深度，`q` 是 0–1 视角质量分数。`id` 必须唯一，仅用于追踪结果。`stable` 表示上游关联是否可信。每条轨迹最多选择五个视角检查。`state` 支持下列值。

| 状态 | 含义 |
| --- | --- |
| whole | 来自单侧的候选，可附上游映射 |
| split | 可能跨越接缝，触发单帧重取样检查 |
| unresolved | 来源未确认，需要更强的多视角一致性 |
| end | 端部照片原生区域 |
| additional | 补充检测，记录但不自动改图 |

## 可选标定映射

轨迹可包含 `owner`、`map` 和 `ratio`。`owner` 必须对应真实观测。`map` 为禁用 pickle 加载的 NumPy NPZ，内含以下数组。

| 键 | 类型与形状 | 含义 |
| --- | --- | --- |
| cam | float32，H × W × 2 | 局部拼接网格到来源照片的绝对 x、y |
| base | float32，H × W × 2 | 当前全景局部位置反查到拼接网格的局部 x、y |
| confidence | 布尔，H × W | 单帧来源验证通过的像素 |
| center | 两个整数 | 局部窗口内的轨迹中心 x、y |

`ratio` 表示上游核心区域的方向缩放比。缺省时从有效映射估计。仅凭模板匹配无法得到可靠的原始几何变形量。核心区采用半径的 65%。原帧直接取样时局部坐标的比例接近 1，这是采样方式的属性，不能证明完整轮廓或果实数量。

## 复核输出

`events.png` 的 0 表示本次未处理，1 表示局部重采样或过渡区，2 表示另一帧实测深度的投影，3 表示有邻近实测支持的多视角估算，4 表示移除暗色边缘。`source.png` 中新投影为 2，新估算为 7。`donor.png` 是 16 位深度来源索引加一，0 表示无单独来源记录。保留原始数据以便追溯。

`audit.csv` 中 `state` 是输入判定，`method` 是最终操作，`decision` 是决定原因。`matched` 为锚点附近支持视角数。`similarity` 和 `alternate` 是局部匹配分数及远处次峰，-1 表示没有次峰搜索位置。`coverage` 是干预前核心掩码占比。`ratio_in/out` 为空表示没有相应映射信息。`patch_before/after` 是选定参考区域的匹配分数，不具备独立验证意义。`changed` 统计处理支持区域，实际数值完全不变的像素也可能落在该区域。

优先复核 `competing_core`、`overlap_review`、`limited_views`、`weak_match`、`uncertain_origin` 和 `competing_match`。`accepted` 仅表示通过局部约束。`no_defect` 和 `no_supported_change` 表示没有触发可执行的修正。
