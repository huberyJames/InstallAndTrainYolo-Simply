YOLO 本地部署指南（Windows 10 / 11 通用，无需 Conda）

适用系统：Windows 10 / Windows 11（64 位）
Python 版本：3.10 或 3.11（推荐 3.11）
环境管理：使用 Python 自带 venv，无需安装 Conda


国内镜像说明：文中清华镜像 `https://pypi.tuna.tsinghua.edu.cn/simple` 均可替换为阿里云镜像 `https://mirrors.aliyun.com/pypi/simple/`，两者任选其一，哪个快用哪个。

一、安装 Python 3.11

1. 打开官网下载页：https://www.python.org/downloads/release/python-3119/
2. 下载 Windows installer (64-bit)
3. 运行安装包，务必勾选 `Add python.exe to PATH`，然后点击 Install Now
4. 验证安装（打开新的 CMD 或 PowerShell 窗口）：

```powershell
python --version
```

应显示 `Python 3.11.x`或`Python 3.10.x`。

若机器上装有多个 Python 版本，可用 `py -3.11 --version` 确认，后续命令中用 `py -3.11` 代替 `python`。

---

二、创建项目目录与虚拟环境（pycharm创建项目时会创建环境，这一步可以跳过）

以 `E:\Yolo\install-yolo` 为例（可换成任意目录）：

```powershell
mkdir E:\Yolo\install-yolo
cd E:\Yolo\install-yolo
python -m venv venv
```

激活虚拟环境（每次新开终端都要激活）

PowerShell（Win11 默认终端）

```powershell
venv\Scripts\Activate.ps1
```

CMD

```cmd
venv\Scripts\activate.bat
```

注意：不要在 PowerShell 里运行 `activate.bat` 或裸敲 `activate`——.bat 在 PowerShell 中只作用于一个临时子进程，当前窗口不会真正激活。

若 PowerShell 提示"禁止运行脚本"，先执行一次：

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

激活成功后，命令行提示符前会出现 `(venv)` 字样。


三、安装 PyTorch

方案 A：有 NVIDIA 显卡（推荐，训练快几十倍）

先确认显卡驱动正常：

```powershell
nvidia-smi
```

能显示显卡信息，则安装 CUDA 13.0 版 PyTorch（适用于 CUDA 13.x 驱动；2026 年新版驱动的推荐选择）：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

国内加速（阿里云 GPU wheel 镜像）：

```powershell
pip install torch torchvision -f https://mirrors.aliyun.com/pytorch-wheels/cu130
```

注意：这是阿里云专门的 PyTorch wheel 镜像，和 PyPI 镜像不是一回事。PyPI 镜像（清华）上的 Windows 版 torch 是 CPU 版，不能用来装 GPU 版。
用阿里云 wheel 镜像装完后务必验证版本号带 `+cu130` 后缀：
```powershell
python -c "import torch, torchvision; print(torch.__version__); print(torchvision.__version__); print(torch.cuda.is_available())"
```

若装成了 CPU 版（`-f` 方式下 pip 仍会参考 PyPI，PyPI 有更新的 CPU 版时可能被优先选中），先用精确版本号强制指定（版本号以镜像里实际存在的为准）：

```powershell
 pip uninstall torch torchvision -y

 pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 -f https://mirrors.aliyun.com/pytorch-wheels/cu130
```

仍不行则卸载后改用官方源重装：

```powershell
pip uninstall torch torchvision -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

若 `nvidia-smi` 显示的 CUDA 版本低于 13.0（如 12.x），改装 CUDA 12.6 版：
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

说明：`nvidia-smi` 显示的是驱动支持的最高 CUDA 版本，PyTorch 选不高于它的版本即可；PyTorch 的 GPU 版 wheel 自带 CUDA 运行时，无需单独安装 CUDA Toolkit。

方案 B：无 NVIDIA 显卡（CPU 版）

官方源：

```powershell
pip install torch torchvision
```

国内镜像（推荐，速度快很多）：

```powershell
pip install torch torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
```


四、安装 YOLO（Ultralytics）

官方源：

```powershell
pip install ultralytics
```

国内镜像（推荐，速度快很多）：

```powershell
pip install ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
```

镜像使用说明：`ultralytics` 和 CPU 版 torch 可以放心走清华/阿里云 PyPI 镜像；但 GPU 版 torch 不能用 PyPI 镜像（镜像上的 Windows 包是 CPU 版），需用第三步中的官方 index-url 或阿里云 wheel 镜像 `https://mirrors.aliyun.com/pytorch-wheels/cu130`。

验证安装：

```powershell
yolo checks
```

五、运行检测测试

命令行方式（首次运行自动下载 yolov8n.pt 权重和测试图片）：

```powershell
yolo predict model=yolov8n.pt source="https://ultralytics.com/images/bus.jpg"
```

已经准备好pt文件和图片并放在同目录下

```powershell
yolo predict model=yolo11n.pt source=bus.jpg
```
结果保存在 `runs\detect\predict\` 目录。

```powershell
yolo segment predict model=yolo11s-seg.pt source=bus.jpg
```
结果保存在 `runs\segment\predict\` 目录。

或使用 Python 脚本，新建 `detect.py`：

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")        # 加载预训练模型
results = model("你的图片.jpg")    # 检测
results[0].show()                 # 弹窗显示结果
results[0].save("result.jpg")     # 保存结果图
```

运行：

```powershell
python detect.py
```


六、训练自己的数据集（可选）

1. 按 YOLO 格式准备图片和同名 `.txt` 标注文件，坐标均为 0~1 归一化值：
   - 检测（detect）：每行格式为 `类别编号 x中心 y中心 宽 高`，共 5 个数值。
   - 实例分割（segment）：每行格式为 `类别编号 x1 y1 x2 y2 x3 y3 ...`，类别编号后至少包含 3 对多边形顶点坐标。

2. 编写 `data.yaml`：

```yaml
path: D:/yolo-project/mydata
train: images/train
val: images/val
names:
  0: 类别一
  1: 类别二
```

3. 训练检测模型：

```powershell
yolo detect train model=yolo11s.pt data=data.yaml epochs=100 imgsz=1280
```

训练产物在 `runs\detect\train\`，最佳权重为 `weights\best.pt`。

4. 如果标注的是多边形轮廓，训练分割模型：

```powershell
yolo segment train model=yolo11s-seg.pt data=data.yaml epochs=100 imgsz=1280
```

分割训练产物在 `runs\segment\train\`。LabelImg 只能用于检测框标注；分割标注、LabelMe JSON 转换和完整数据集说明见《YOLO 训练自己的数据集指南》。

七、Win10 与 Win11 差异说明

| 项目 | 说明 |
|---|---|
| 安装步骤 | 完全一致，无差别 |
| 默认终端 | Win10 多为 CMD，Win11 多为 Windows Terminal（PowerShell）；激活虚拟环境时注意选用对应命令 |
| Python 兼容性 | 3.10 / 3.11 均支持两个系统 |
| 系统支持周期 | Win10 已于 2025 年 10 月停止常规支持，不影响 YOLO 使用 |

八、常见问题

| 问题 | 解决办法 |
|---|---|
| pip 下载慢 | 加清华镜像源 `-i https://pypi.tuna.tsinghua.edu.cn/simple`（GPU 版 torch 除外，见第三步） |
| PowerShell 禁止运行脚本 | 执行 `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| 报错 `torchvision::nms ... only available for CPU` | torch 和 torchvision 版本不匹配（一个 GPU 版一个 CPU 版）。两个一起重装：`pip uninstall torch torchvision -y`，然后官方源 `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130` 或阿里云镜像 `pip install torch torchvision -f https://mirrors.aliyun.com/pytorch-wheels/cu130`，确认两者版本号都带 `+cu130` 后缀 |
| CUDA out of memory | 训练时减小 batch，如 `batch=8` |
| 检测速度慢 | 换更小的模型；确认装的是 GPU 版 PyTorch（`python -c "import torch; print(torch.cuda.is_available())"` 应输出 True） |
| 模型选型 | `yolov8n.pt`（最快）→ s → m → l → x（最准），配置一般从 n 或 s 开始 |
| LabelImg 移动鼠标时闪退，提示 `drawLine ... unexpected type 'float'` | labelImg 与当前 PyQt5 的坐标参数类型不兼容，按第九节修改 `canvas.py` |

九、LabelImg 的 drawLine 闪退修复

如果启动 LabelImg 后，鼠标进入图片区域就退出，并出现以下错误：

```text
TypeError: arguments did not match any overloaded call:
drawLine(self, x1: int, y1: int, x2: int, y2: int): argument 1 has unexpected type 'float'
```

原因是 labelImg 将浮点型鼠标坐标直接传给了当前 PyQt5 的 `drawLine()`，而该接口的四参数形式要求整数。异常发生在 Qt 的 `paintEvent` 中且未被捕获，因此可能直接导致程序退出。这不是图片或标注文件损坏。

先关闭 LabelImg，备份并打开虚拟环境中的 `libs\canvas.py`。例如当前环境位于 `D:\ultralytics\yolo-envs` 时：

```powershell
notepad D:\ultralytics\yolo-envs\Lib\site-packages\libs\canvas.py
```

在 `paintEvent` 函数中找到下面两行（通常在第 530 行附近）：

```python
p.drawLine(self.prev_point.x(), 0, self.prev_point.x(), self.pixmap.height())
p.drawLine(0, self.prev_point.y(), self.pixmap.width(), self.prev_point.y())
```

替换为：

```python
p.drawLine(
    int(self.prev_point.x()), 0,
    int(self.prev_point.x()), int(self.pixmap.height())
)
p.drawLine(
    0, int(self.prev_point.y()),
    int(self.pixmap.width()), int(self.prev_point.y())
)
```

保存后重新执行 `labelImg`。如果其他绘图语句也出现相同的 `float`／`int` 类型错误，同样将坐标参数显式转换为 `int`。升级或重新安装 labelImg 可能覆盖此修改。

注意：LabelImg 仅用于检测框标注。需要标注 Segment 多边形时，请使用 LabelMe、X-AnyLabeling、CVAT 或 Roboflow，不要使用 LabelImg。
