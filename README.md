# YOLO 本地部署与训练

一个整理了在 Windows 上本地部署 YOLO（Ultralytics）并训练自定义数据集的完整流程项目。

## 项目简介

本项目提供了在 Windows 10/11 系统上部署 YOLO 目标检测/分割模型的完整解决方案，包括环境搭建、数据标注、模型训练和预测推理。项目使用 Python venv 进行环境管理，无需安装 Conda。

## 项目结构

```
├── detect_only.py              # 目标检测脚本
├── yibao_helmet_predict.py     # 安全帽检测与仪表读数识别
├── data.yaml                   # 数据集配置文件
├── best.pt                     # 训练好的模型权重
├── yolo11n.pt                  # YOLO nano 模型
├── yolo11s-seg.pt              # YOLO small 分割模型
├── yibiao_hat_testimg/         # 测试图片目录
│   ├── hat.jpg                 # 安全帽测试图
│   ├── yibiao1.jpg             # 仪表测试图
│   └── result/                 # 预测结果
└── runs/                       # 训练与预测输出
```

## 功能特性

- **目标检测**：支持 YOLO 格式的目标检测训练与推理
- **实例分割**：支持多边形标注的分割任务训练
- **仪表读数识别**：提供仪表刻度识别和指针读数提取功能
- **安全帽检测**：预训练的安全帽检测模型示例
- **多种标注工具支持**：LabelImg、LabelMe、Label Studio 等

## 环境要求

| 配置 | 要求 |
|------|------|
| 操作系统 | Windows 10/11（64位） |
| Python | 3.10 或 3.11（推荐 3.11） |
| GPU（可选） | NVIDIA 显卡 + CUDA 13.x |

## 快速开始

### 1. 创建虚拟环境
pycharm创建项目时会创建环境，这一步可以跳过,直接进行下一步安装

```powershell
python -m venv venv
venv\Scripts\Activate.ps1        # PowerShell
# venv\Scripts\activate.bat      # CMD
```

### 2. 安装依赖

**有 NVIDIA 显卡：**
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
# 或使用阿里云镜像加速
pip install torch torchvision -f https://mirrors.aliyun.com/pytorch-wheels/cu130
```

**无显卡（CPU 版）：**
```powershell
pip install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**安装 Ultralytics：**
```powershell
pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 验证安装

```powershell
yolo checks
```

### 4. 运行检测测试

```powershell
yolo predict model=yolov8n.pt source="https://ultralytics.com/images/bus.jpg"
```

## 训练自己的数据集

### 数据集目录结构

```text
mydata/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

### data.yaml 配置示例

```yaml
path: D:/YLN/mydata
train: images/train
val: images/val

nc: 2
names:
  0: 类别一
  1: 类别二
```

### 标注格式

**检测框格式**（每行 5 个数）：
```
类别 x中心 y中心 宽 高
```

**分割格式**（多边形顶点，至少 3 对坐标）：
```
类别 x1 y1 x2 y2 x3 y3 ...
```

### 开始训练

```powershell
# 目标检测训练
yolo detect train model=yolo11s.pt data=data.yaml epochs=100 imgsz=1280

# 实例分割训练
yolo segment train model=yolo11s-seg.pt data=data.yaml epochs=100 imgsz=1280
```

训练完成后，最佳权重保存在 `runs/detect/train/weights/best.pt`。

### 使用训练好的模型预测

```powershell
yolo predict model=runs/detect/train/weights/best.pt source=你的图片.jpg
```

## 预测脚本使用

### 安全帽检测

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict(source="yibiao_hat_testimg/hat.jpg", save=True)
```

### 仪表读数识别

```python
python yibao_helmet_predict.py --model yolo11s-seg.pt --source yibiao_hat_testimg/
```

## 标注工具推荐

| 工具 | 适用场景 | 特点 |
|------|----------|------|
| LabelImg | 仅检测框 | 轻量级本地工具 |
| LabelMe | 检测框 + 分割 | 支持多边形标注 |
| Label Studio | 团队协作 | 可自托管 |
| X-AnyLabeling | 检测框 + 分割 | 本地工具 |
| CVAT | 团队协作 | 网页端 |

## 常见问题

| 问题 | 解决方案 |
|------|----------|
| pip 下载慢 | 使用清华镜像：`pip install xxx -i https://pypi.tuna.tsinghua.edu.cn/simple` |
| GPU 版 torch 安装失败 | 使用阿里云 GPU 镜像 |
| CUDA out of memory | 减小 batch 或降低 imgsz |
| LabelImg 闪退 | 修改 canvas.py 中 drawLine 参数为 int 类型 |

## 相关文档

- [YOLO 本地部署指南（Win10/Win11 通用）](YOLO本地部署指南_Win10_Win11通用.md)
- [YOLO 训练自己的数据集指南](YOLO训练自己的数据集指南.md)

## 模型选择参考

| 模型 | 速度 | 精度 | 适用场景 |
|------|------|------|----------|
| yolo11n | 最快 | 基础 | 快速测试 |
| yolo11s | 较快 | 中等 | 常规训练 |
| yolo11m | 中等 | 较高 | 生产环境 |
| yolo11l | 较慢 | 高 | 精度优先 |
| yolo11x | 最慢 | 最高 | 极限精度 |
