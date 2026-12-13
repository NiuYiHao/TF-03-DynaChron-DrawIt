# 开发者日志-20261213

> 我们关注于什么？

画图，画更多的图。画更好的图。为此，我们需要一个干净的项目。let's do it

## 首先，我们做什么？

把仓库搞定下来。仓库遵循一些格式。我们可以做：

### 阶段 1：环境初始化与版本控制（Day 1）

1. **创建独立环境** ：使用 `conda create -n dynachron python=3.10` 创建隔离环境，避免本地全局环境的包污染。
2. **配置 `.gitignore`** ：在写第一行代码前配置 `.gitignore`，屏蔽大体积原始数据（`.fastq`, `.bam`, `.h5`, `.nc` 等）、模型权重文件、系统缓存（`.DS_Store`, `__pycache__`）。
3. **固定随机种子** ：在 `src/utils.py` 中写好全局随机种子固定函数（涵盖 `random`, `numpy`, `torch` 等），确保所有结果 100% 可复现。

#### 1. 配置文件结构和环境

```
DynaChron/
├── configs/             # 实验与模型配置
├── data/
│   ├── raw/             # 原始数据
│   └── processed/       # 预处理数据
├── src/
│   ├── __init__.py
│   └── utils.py         # 通用工具函数
├── scripts/             # 数据处理及实验运行脚本
├── notebooks/           # 探索性分析
├── tests/               # 单元测试
├── checkpoints/         # 模型权重
├── outputs/             # 实验结果
├── .gitignore
├── environment.yml
├── main.py
└── README.md
```

```Shell
conda create -n dynachron python=3.10 -y
conda activate dynachron
```

#### 2. 配置 .gitignore

在 .gitignore 中写入：

```Shell
# ==============================
# Python
# ==============================
__pycache__/
*.py[cod]
*.egg-info/
.eggs/
build/
dist/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage

# ==============================
# Virtual environments
# ==============================
.env
.env.*
.venv/
venv/
env/

# ==============================
# Raw and processed data
# ==============================
data/raw/*
data/processed/*

!data/raw/.gitkeep
!data/processed/.gitkeep

# Sequencing data
*.fastq
*.fastq.gz
*.fq
*.fq.gz
*.bam
*.bai
*.sam
*.cram
*.vcf
*.vcf.gz

# Scientific data
*.h5
*.hdf5
*.h5ad
*.loom
*.nc
*.nc4
*.zarr/
*.npy
*.npz
*.parquet

# ==============================
# Model checkpoints
# ==============================
checkpoints/*
!checkpoints/.gitkeep

*.pt
*.pth
*.ckpt
*.safetensors
*.onnx
*.pkl
*.joblib

# ==============================
# Experiment outputs
# ==============================
outputs/*
!outputs/.gitkeep

logs/
runs/
wandb/
mlruns/
*.log

# ==============================
# Jupyter Notebook
# ==============================
.ipynb_checkpoints/

# ==============================
# IDE and system files
# ==============================
.DS_Store
Thumbs.db
.idea/
.vscode/
*.swp
*.tmp
```

Git 不会追踪空目录，因此创建 `.gitkeep`：

```
touch data/raw/.gitkeep
touch data/processed/.gitkeep
touch checkpoints/.gitkeep
touch outputs/.gitkeep
touch configs/.gitkeep
touch scripts/.gitkeep
touch tests/.gitkeep
touch notebooks/.gitkeep
```

#### 3. 配置environment.yml

使用 YAML 文件管理项目依赖，方便其他研究人员重建环境。

```Shell
name: dynachron

channels:
  - conda-forge

dependencies:
  - python=3.10
  - pip
  - numpy
  - pandas
  - scipy
  - scikit-learn
  - matplotlib
  - pyyaml
  - pytest
  - jupyterlab

  - pip:
      - torch
```

安装依赖：

```Shell
conda env update -n dynachron -f environment.yml --prune

conda activate dynachron
```

检查环境：

```Shell
python --version

python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```


导出当前平台实际安装的依赖版本：

```Shell
conda env export --no-builds > environment.lock.yml
```

碎碎念：配置环境花费了二十分钟的时间……好痛苦。

#### 4.固定全局随机种子

文件：src/utils.py

```Python
"""General utility functions for DynaChron."""

import os
import random

import numpy as np
import torch


DEFAULT_SEED = 42


def set_seed(
    seed: int = DEFAULT_SEED,
    deterministic: bool = True,
) -> None:
    """
    Set random seeds for reproducible experiments.

    Parameters
    ----------
    seed : int
        Global random seed.
    deterministic : bool
        Whether to enforce deterministic PyTorch operations.
    """

    # CUDA deterministic configuration
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # Python
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)

    # CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Deterministic operations
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic

    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id: int) -> None:
    """Initialize random seeds for DataLoader workers."""

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_generator(seed: int = DEFAULT_SEED) -> torch.Generator:
    """Create a reproducible PyTorch random generator."""

    generator = torch.Generator()
    generator.manual_seed(seed)

    return generator
```

这里额外实现了 seed_worker() 和 get_generator()，为后续 PyTorch DataLoader 多进程数据加载提供可复现性支持。

#### 5. 创建统一实验配置

文件：`configs/default.yaml`

```yaml
project:
  name: DynaChron

experiment:
  seed: 42
  deterministic: true

paths:
  raw_data: data/raw
  processed_data: data/processed
  checkpoints: checkpoints
  outputs: outputs
```

#### 6. 创建项目入口

文件：`main.py`

```python
"""Main entry point for DynaChron."""

import argparse
from pathlib import Path

import yaml

from src.utils import set_seed


def main():
    parser = argparse.ArgumentParser(
        description="DynaChron experiment runner"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
    )

    args = parser.parse_args()

    # Load configuration
    with args.config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Initialize random seeds
    seed = config["experiment"]["seed"]
    deterministic = config["experiment"]["deterministic"]

    set_seed(
        seed=seed,
        deterministic=deterministic,
    )

    print("=" * 50)
    print(f"Project: {config['project']['name']}")
    print(f"Random seed: {seed}")
    print(f"Deterministic: {deterministic}")
    print("Initialization successful.")
    print("=" * 50)


if __name__ == "__main__":
    main()
```

运行：
```shell
$env:PYTHONHASHSEED=42; python main.py --config configs/default.yaml
```

预期：

```
==================================================
Project: DynaChron
Random seed: 42
Deterministic: True
Initialization successful.
==================================================
```

#### 7. commit

```bash
# 检查待提交文件
git status

# 添加文件
git add .

# 检查提交内容
git diff --cached --stat

# 第一次提交
git commit -m "chore: initialize DynaChron repository and reproducible environment"

# 标记初始化版本
git tag -a v0.1.0 -m "Initial project scaffold"

# 查看提交记录
git log --oneline
```

### 阶段 2：探索性开发与模块化（研发期）

1. **Jupyter 快速试错**：在 `notebooks/` 中进行初期的数据探索和原型验证。
2. **代码抽离重构**：一旦某个功能（如数据标准化、核心计算）跑通，**立刻将其封装成函数移入 `src/` 目录**。严禁把几千行代码全堆在 Notebook 里，审稿人极难审查。
3. **参数配置化**：将超参数、文件路径抽离出来（可用 `argparse` 或 `config.yaml`），避免在代码里写死绝对路径（如 `/Users/yourname/...`）。

因此本步骤产出的文件是notebook里的和src、config里的。
