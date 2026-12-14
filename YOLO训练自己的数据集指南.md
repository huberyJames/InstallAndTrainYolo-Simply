YOLO 训练自己的数据集指南（Windows 10 / 11 通用，以 hat_yibiao 数据集为例）

适用系统：Windows 10 / Windows 11（64 位）
前提：已按《YOLO 本地部署指南》完成 Python 3.11、PyTorch 和 Ultralytics 的安装，且虚拟环境已激活（提示符前有 `(venv)` 字样）

国内镜像说明：本指南中涉及 pip 安装时，均可加清华镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple` 加速（GPU 版 torch 除外）。

一、数据集目录结构

YOLO 格式的数据集按下面的结构组织，以 `D:\YLN\hat_yibiao` 为例：

```text
D:\YLN\hat_yibiao
├── data.yaml         # 数据集配置文件
├── images/
│   ├── train/        # 训练集图片（本例 2932 张）
│   └── val/          # 验证集图片（本例 407 张）
└── labels/
    ├── train/        # 训练集标注（.txt）
    └── val/          # 验证集标注（.txt）
```

规则：

1. 每张图片对应一个同名的 `.txt` 标注文件，如 `images/train/00014_jpg.rf.xxx.jpg` 对应 `labels/train/00014_jpg.rf.xxx.txt`
2. 图片支持 `.jpg` / `.jpeg` / `.png` / `.bmp`，标注和图片文件名必须完全一致（不含扩展名）
3. 没有目标的图片可以没有标注文件（或给空文件），训练时会当作背景图
4. 检测（detect）和分割（segment）任务的目录结构完全相同，只是 `.txt` 里的标注格式不同（见第二、三节）

二、检测框（detect）标注格式

每个 `.txt` 标注文件每行一个目标，共 5 个数字，用空格分隔：

```text
类别编号 x中心 y中心 宽 高
```

说明：

- 类别编号从 0 开始，顺序要和后面 `data.yaml` 里 `names` 的顺序对应
- 后四个值都是 0~1 的归一化坐标（相对于图片宽高），不是像素值
- `x中心 y中心` 是目标框中心点的坐标，`宽 高` 是目标框的宽高

示例（两个目标）：

```text
7 0.512 0.346 0.208 0.155
8 0.187 0.663 0.094 0.082
```

三、实例分割（seg）标注格式

`hat_yibiao` 数据集使用的就是分割格式。分割任务标注的是目标的轮廓多边形，每行一个目标：

```text
类别编号 x1 y1 x2 y2 x3 y3 ...
```

说明：

- 类别编号之后是多边形各顶点的坐标，成对出现（x, y），同样是 0~1 归一化值
- 顶点数量至少 3 个（即至少 3 对坐标），顶点越多轮廓越精细，无上限
- 一行内坐标个数必须是偶数（成对的 x, y）
- 封闭轮廓不需要重复首尾顶点

格式示例（类别 7 对应本文 `data.yaml` 中的 `helmet`）：

```text
7 0.46876 0.28748 0.48281 0.2797 0.49842 0.2406 0.51408 0.22971 0.57189 0.22344 0.59844 0.26249 0.6125 0.23438 0.5875 0.15624 0.57812 0.13907 0.55624 0.12186 0.52813 0.11875 0.50314 0.13124 0.47498 0.18439 0.45937 0.24221 0.45937 0.2656 0.46876 0.28748
```

注意：同一个数据集里检测框格式和分割格式不能混用。训练分割模型（如 `yolo11s-seg.pt`）时，所有标注必须是多边形格式；训练检测模型（如 `yolo11s.pt`）时，所有标注必须是 5 列的检测框格式。本例 `hat_yibiao` 全部是分割格式，因此训练时要用 `-seg.pt` 模型。

四、标注工具与 Segment 标注流程（可选）

手工写 `.txt` 不现实，一般用可视化标注工具（`hat_yibiao` 就是用 Roboflow 导出的）：

| 工具 | 适用任务 | 说明 |
|---|---|---|
| LabelImg | 仅检测框 | 本地小工具，直接保存 YOLO 格式 `.txt`，不能标分割多边形 |
| LabelMe | 检测框、分割 | 本地工具，支持多边形标注；默认保存 JSON，分割标注需转换为 YOLO Segment `.txt` |
| Label Studio | 检测框、分割等 | 可自托管的标注平台，支持多边形与团队协作；通常导出 Label Studio JSON，也可export中选择YOLO with images导出txt文件 |
| X-AnyLabeling | 检测框、分割等 | 本地工具，功能较多；导出时确认选择的是 YOLO 分割格式 |
| CVAT / Roboflow | 检测框、分割 | 网页端标注，支持团队协作；导出时选择「YOLO Segmentation」格式 |

### 4.1 使用 LabelImg 标检测框

在已激活的虚拟环境中安装并启动：

```powershell
pip install labelimg -i https://pypi.tuna.tsinghua.edu.cn/simple
labelImg
```

保存格式选 `YOLO`，才会生成检测用 `.txt`。如果移动鼠标时闪退，并提示 `drawLine ... unexpected type 'float'`，按《YOLO 本地部署指南》第九节修改虚拟环境中的 `libs\canvas.py`。

### 4.2 使用 LabelMe 标分割多边形

安装并启动：

```powershell
python -m pip install labelme -i https://pypi.tuna.tsinghua.edu.cn/simple
labelme
```

操作步骤：

1. 选择 **Open Dir** 打开图片目录。
2. 选择 **Create Polygons**，沿目标边缘逐点单击，最后回到起点闭合轮廓。
3. 填写与 `data.yaml` 完全一致的类别名；同一张图中的多个目标要分别创建多边形。
4. 保存标注。LabelMe 默认生成与图片同名的 `.json`，本节的转换脚本要求 JSON 与图片放在同一目录。
5. 标注完成后检查漏标、错标、类别拼写和轮廓是否贴合，再转换为 YOLO Segment 格式。

注意：实例分割应沿目标实际轮廓标注，不要只画矩形。被遮挡的部分不要凭想象补全；只标可见部分，并确保每个多边形至少有 3 个顶点。

### 4.3 将 LabelMe JSON 批量转换为 YOLO Segment

在数据集根目录新建 `labelme_to_yolo_seg.py`，粘贴以下代码。脚本会扫描 `images/train` 和 `images/val` 中的 JSON，并分别写入 `labels/train` 和 `labels/val`：

```python
from pathlib import Path
import json

# 修改为你的数据集根目录
ROOT = Path(r"D:\YLN\hat_yibiao")

# 顺序就是类别编号，必须与 data.yaml 的 names 完全一致
CLASS_NAMES = [
    "Temp", "MPa", "△P", "flowmeter", "transmitter",
    "pointer", "tick_main", "helmet", "person",
]

for split in ("train", "val"):
    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split
    label_dir.mkdir(parents=True, exist_ok=True)

    for json_path in sorted(image_dir.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        width = data["imageWidth"]
        height = data["imageHeight"]
        lines = []

        for shape in data.get("shapes", []):
            if shape.get("shape_type") != "polygon":
                print(f"跳过非多边形标注：{json_path.name} / {shape.get('label')}")
                continue

            label = shape["label"]
            if label not in CLASS_NAMES:
                raise ValueError(f"未知类别 {label!r}：{json_path}")

            points = shape.get("points", [])
            if len(points) < 3:
                raise ValueError(f"多边形少于 3 个顶点：{json_path} / {label}")

            coordinates = []
            for x, y in points:
                # 归一化，并将边界上的轻微越界限制到 0~1
                x_normalized = min(max(float(x) / width, 0.0), 1.0)
                y_normalized = min(max(float(y) / height, 0.0), 1.0)
                coordinates.extend((x_normalized, y_normalized))

            class_id = CLASS_NAMES.index(label)
            coordinates_text = " ".join(f"{value:.6f}" for value in coordinates)
            lines.append(f"{class_id} {coordinates_text}")

        output_path = label_dir / f"{json_path.stem}.txt"
        output_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        print(f"已写入：{output_path}")
```

运行：

```powershell
python D:\YLN\hat_yibiao\labelme_to_yolo_seg.py
```

**重要：转换会覆盖 `labels` 中同名的 `.txt`。如果目录里已有 Roboflow 等平台导出的标注，请先备份，或把新标注和转换结果放到独立的数据集目录。** 转换后抽查若干 `.txt`，确认类别编号正确、每行至少包含 3 对坐标，并使用 Ultralytics 的训练或可视化功能检查轮廓是否与原图对齐。

五、编写 data.yaml

`D:\YLN\hat_yibiao\data.yaml` 的内容如下：

```yaml
path: D:/YLN/hat_yibiao
train: images/train
val: images/val

nc: 9
names:
  0: "Temp"
  1: "MPa"
  2: "△P"
  3: "flowmeter"
  4: "transmitter"
  5: "pointer"
  6: "tick_main"
  7: "helmet"
  8: "person"
```

要点：

- `path` 是数据集根目录，`train` / `val` 相对于 `path`
- 路径建议用正斜杠 `/`，避免反斜杠转义问题
- `names` 的编号必须从 0 连续开始，和标注文件里的类别编号一一对应。本文配置共 9 个类别，编号为 0～8：温度、压力、压差、流量计、变送器、指针、主刻度、安全帽、人员

六、划分训练集 / 验证集

常规做法：全部数据约 8:2 或 9:1 随机分到 train 和 val，图片和标注必须成对移动，不能错位。本例 2932 : 407 ≈ 88 : 12，接近 9:1，无需再调整。

数据量小（< 100 张）时建议先用全部数据训练跑通流程，再补数据。

七、开始训练

在虚拟环境中执行（任意目录下均可，`data.yaml` 用相对或绝对路径）。

本例是分割数据集，训练命令为：

```powershell
yolo train model=yolo11s-seg.pt data=D:/YLN/hat_yibiao/data.yaml epochs=100 imgsz=1280
```

如果是检测格式（5 列）的数据集，则用检测模型：

```powershell
yolo train model=yolo11s.pt data=D:/YLN/hat_yibiao/data.yaml epochs=100 imgsz=1280
```

常用参数（两个任务通用）：

| 参数 | 含义 | 备注 |
|---|---|---|
| `model` | 初始权重 | 检测用 `yolo11n/s/m/l/x.pt`，分割用对应的 `-seg.pt`（如 `yolo11n-seg.pt`），从 n 或 s 开始 |
| `data` | 数据集配置文件 | 指向你的 `data.yaml` |
| `epochs` | 训练轮数 | 小数据集 100 足够，大数据集可适当增加 |
| `imgsz` | 输入图像尺寸 | 1280 精度高但耗显存，显存不够可降到 640 |
| `batch` | 批大小 | 默认自动；显存不足报错时手动设小，如 `batch=8` |
| `device` | 训练设备 | 默认自动选 GPU；`device=cpu` 强制用 CPU（很慢） |
| `name` | 实验名 | 不加时自动编号 |

首次训练会自动下载所选模型的预训练权重。

注意：分割模型只能用分割格式（多边形）标注训练，用 5 列检测框标注会报错；反过来检测模型也不能用多边形标注。

八、查看训练结果

检测训练产物在 `runs\detect\train\`，分割训练产物在 `runs\segment\train\`（多次训练为 `train2`、`train3`……），结构相同。本例训练后查看：

```text
runs/segment/train/
├── weights/
│   ├── best.pt       # 验证集上表现最好的权重（用这个）
│   └── last.pt       # 最后一轮的权重
├── results.png       # 损失、精度曲线图
├── confusion_matrix.png  # 混淆矩阵
└── *.jpg             # 验证集预测效果图
```

关键指标：

- `mAP50-95`：综合精度，越高越好；分割任务会分别给出 box（框）和 mask（掩码）两组 mAP
- `mAP50`：IoU=0.5 时的精度，常用参考
- 损失曲线持续下降且 `mAP` 不再上升时，可考虑提前结束或调参

九、验证与预测

用训练好的权重在验证集上评估（检测和分割命令相同）：

```powershell
yolo val model=runs/segment/train/weights/best.pt data=D:/YLN/hat_yibiao/data.yaml
```

用本例自带的测试图片做预测：

分割：

```powershell
yolo segment predict model=runs/segment/train/weights/best.pt source=D:/YLN/hat_yibiao/hat_test2.jpg
```

检测（如果训练的是检测模型）：

```powershell
yolo predict model=runs/detect/train/weights/best.pt source=D:/YLN/hat_yibiao/hat_test2.jpg
```

检测结果保存在 `runs\detect\predict\`，分割结果保存在 `runs\segment\predict\`。

十、断点续训（可选）

训练中断后，从 `last.pt` 继续（检测、分割通用）：

```powershell
yolo train resume model=runs/segment/train/weights/last.pt
```

十一、常见问题

| 问题 | 解决办法 |
|---|---|
| CUDA out of memory | 减小 `batch`（如 `batch=8`），或降低 `imgsz`（如 `imgsz=640`） |
| 找不到 data.yaml | 用绝对路径，路径含中文或空格时确认无误 |
| 类别编号越界报错 | 检查标注 `.txt` 里的编号是否超出 `data.yaml` 中 `names` 的范围（本文配置为 0～8） |
| LabelImg 报 `drawLine ... unexpected type 'float'` 并闪退 | 按《YOLO 本地部署指南》第九节修改 `libs\canvas.py`；分割标注请改用 LabelMe 等多边形工具 |
| seg 训练报标注格式错 | 检查 `.txt` 是否混用了 5 列检测框格式；分割标注每行坐标个数必须为偶数且 ≥ 3 对 |
| 精度很低 | 增加数据量、检查标注质量、换更大模型（s→m→l）、增加 epochs |
| 训练速度慢 | 确认装的是 GPU 版 PyTorch（`python -c "import torch; print(torch.cuda.is_available())"` 应输出 True），换小模型或降低 imgsz |
| 找不到图片/标注 | 确认 `images` 与 `labels` 目录结构正确、文件名一一对应 |
| Roboflow 等平台导出的数据集训练报路径错误 | 修改 `data.yaml` 里的 `path` 为本地实际路径（如 `D:/YLN/hat_yibiao`） |

模型训练使用的参数代码如下
```powershell
yolo segment train model=models/yolo11s-seg.pt data=D:/YLN/hat_yibiao/data.yaml imgsz=1280 batch=4 workers=4 device=0 epochs=150 patience=50 optimizer=AdamW lr0=0.001 lrf=0.01 momentum=0.9 weight_decay=0.0005 box=10.0 cls=0.5 dfl=2.5 rect=True cos_lr=True close_mosaic=10 overlap_mask=True mask_ratio=4 hsv_h=0.015 hsv_s=0.7 hsv_v=0.4 degrees=3.0 translate=0.05 scale=0.2 fliplr=0.5 mosaic=0.0 mixup=0.0 cutmix=0.0 copy_paste=0.0 save_period=20 seed=0 deterministic=True amp=True val=True
```