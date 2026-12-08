# YOLO 本地部署与训练（Windows 10 / 11）

适用于短期使用，后续长期使用建议改为使用 Anaconda 环境。

本项目整理了在 Windows 上本地部署 YOLO（Ultralytics）并训练自定义数据集的完整流程，包含环境搭建、数据标注格式、训练与预测，无需安装 Conda。

## 环境要求

- **系统**：Windows 10 / 11（64 位）
- **Python**：3.10 或 3.11（推荐 3.11）
- **环境管理**：Pycharm 使用 Python 创建环境会自带 venv，无需安装 Conda
- **GPU（可选）**：NVIDIA 显卡 + CUDA 13.x 驱动，训练速度比 CPU 快几十倍

## 快速开始

```powershell
# 1. 创建并激活虚拟环境
python -m venv venv
venv\Scripts\Activate.ps1        # PowerShell
# venv\Scripts\activate.bat      # CMD

# 2. 安装 PyTorch
#    有 NVIDIA 显卡（CUDA 13.x）——官方源：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
#    有 NVIDIA 显卡——国内加速（阿里云 GPU wheel 镜像）：
pip install torch torchvision -f https://mirrors.aliyun.com/pytorch-wheels/cu130
#    无显卡（CPU 版，可走清华/阿里云 PyPI 镜像）：
pip install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 安装 Ultralytics
pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 验证安装
yolo checks

# 5. 跑一次检测测试
yolo predict model=yolo11n.pt source="https://ultralytics.com/images/bus.jpg"
```

> **注意**：GPU 版 torch **不能用清华 PyPI 镜像**（镜像上的 Windows 包是 CPU 版），国内加速要用阿里云专门的 GPU wheel 镜像 `https://mirrors.aliyun.com/pytorch-wheels/cu130`，装完确认版本号带 `+cu130` 后缀。

## 训练自己的数据集

### 1. 按 YOLO 格式组织数据集

```
mydata/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

### 2. 标注格式

每张图片对应同名 `.txt` 文件：

- **检测（detect）**：`类别 x中心 y中心 宽 高`（0~1 归一化，每行 5 个数）
- **分割（segment）**：`类别 x1 y1 x2 y2 x3 y3 ...`（多边形顶点，每行坐标为偶数个）

### 3. 编写 `data.yaml`

```yaml
path: D:/mydata
train: images/train
val: images/val
names:
  0: 类别一
  1: 类别二
```

### 4. 训练

```powershell
# 分割任务
yolo train model=yolo11s-seg.pt data=data.yaml epochs=100 imgsz=1280

# 检测任务
yolo train model=yolo11s.pt data=data.yaml epochs=100 imgsz=1280
```

最佳权重在 `runs\detect\train\weights\best.pt`（分割为 `runs\segment\train\`）。

### 5. 预测

**单张图片检测**
```powershell
yolo predict model=runs/detect/train/weights/best.pt source=你的图片.jpg
yolo predict model=yolo11n.pt source=bus.jpg
yolo segment predict model=yolo11s-seg.pt source=bus.jpg
```

**文件夹检测**
```powershell
yolo predict model=yolo11n.pt source=./images
yolo segment predict model=yolo11s-seg.pt source=./images
```

## 文档索引

| 文档 | 内容 |
|---|---|
| [YOLO 本地部署指南（Win10/Win11 通用）](YOLO本地部署指南_Win10_Win11通用.md) | Python、venv、PyTorch（GPU/CPU）、Ultralytics 安装，检测测试，常见问题 |
| [YOLO 训练自己的数据集指南](YOLO训练自己的数据集指南.md) | 数据集目录结构、检测/分割标注格式、标注工具、data.yaml、训练参数、断点续训 |

## 常见问题速查

| 问题 | 解决办法 |
|---|---|
| pip 下载慢 | CPU 版 torch 和其他包加清华镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple`；GPU 版 torch 用阿里云 wheel 镜像 `-f https://mirrors.aliyun.com/pytorch-wheels/cu130`，不能用清华镜像 |
| PowerShell 禁止运行脚本 | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| CUDA out of memory | 减小 `batch`（如 `batch=8`）或降低 `imgsz` |
| 检测/训练很慢 | 确认装的是 GPU 版 PyTorch：`python -c "import torch; print(torch.cuda.is_available())"` 应为 True |
| seg 训练报标注格式错 | 分割标注必须是多边形格式，不能混用 5 列检测框格式 |
| 模型选型 | `yolov8n/yolo11n` 最快，`s → m → l → x` 逐步更准，建议从 n 或 s 开始 |
