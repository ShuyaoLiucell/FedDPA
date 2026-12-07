# 环境安装与运行

## 环境安装

将以下文件放在同一个项目目录中，并在该目录打开终端：

```text
utils.py
adaptive_aggregation.py
dynamic_fourier.py
losses.py
prototype_memory.py
```

创建虚拟环境：

```bash
python -m venv .venv
```

激活虚拟环境（根据操作系统选择）：

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

安装依赖：

```bash
python -m pip install --upgrade pip
python -m pip install torch numpy pillow
```

## 运行

在项目目录下执行以下命令，检查依赖和模块是否能够正常导入：

```bash
python -c "import utils, adaptive_aggregation, dynamic_fourier, losses, prototype_memory; print('All modules imported successfully.')"
```

