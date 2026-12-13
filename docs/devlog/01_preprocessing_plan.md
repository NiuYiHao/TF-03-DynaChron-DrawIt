# DynaChron Pipeline 重构计划 — Phase 01：影像预处理

**文档位置**　`docs/devlog/01_preprocessing_plan.md`  
**当前阶段**　探索性开发与模块化  
**重构对象**　`notebooks/01_Preprocessing.ipynb`  
**验证数据**　TDP-43 NP5，完整 150 帧  
**状态**　待实施

## 1. 项目目标

将现有 Notebook 中已经验证的科研计算逻辑抽离为独立、可配置、可测试的 Python 模块，逐步实现审稿人通过一条命令复现实验结果的目标。

最终统一运行命令为

```bash
python main.py --config configs/demo.yaml
```

本阶段完成影像预处理、结果导出和可视化验证，为后续三维轨迹重建提供标准化输入。

### 1.1 整体 Pipeline

```mermaid
flowchart TD
    A[原始实验数据] --> B[01 Preprocessing]
    B --> C[预处理数据 NPZ]
    B --> D[预处理检查图]
    C --> E[02 Run Analysis]
    F[MD 结构库 PDB] --> E
    E --> G[结构匹配]
    G --> H[结构优化]
    H --> I[三维轨迹 PDB]
    I --> J[03 Plot Figures]
    J --> K[最终轨迹图]
    style B fill:#dbeafe,stroke:#2563eb
    style C fill:#dcfce7,stroke:#16a34a
    style D fill:#dcfce7,stroke:#16a34a
```

| 阶段 | 核心任务 | 主要产物 | 本次范围 |
|---|---|---|---|
| 01 | 实验影像预处理 | `np5.npz` | 本次 |
| 01 | 预处理可视化 | `preprocessing_preview.png` | 本次 |
| 02 | 结构匹配与优化 | `frame_matches.npz`、轨迹 PDB | 后续 |
| 03 | 结构域轨迹可视化 | `trajectory.png` | 后续 |

### 1.2 重构原则

- 保持现有科研算法、运算顺序和数值精度。
- 核心计算全部封装至 `src/`。
- Notebook 仅承担交互演示、方法说明及结果检查。
- 文件路径、实验参数统一配置化。
- 每完成一个模块，立即进行独立测试。
- 使用原始实验结果进行回归验证。
- 命令行和 Notebook 调用同一套计算函数。

## 2. 目标项目结构

```text
TF-03-DynaChron-DrawIt/
├── configs/
│   ├── default.yaml
│   └── demo.yaml                    # Demo 实验配置
├── data/
│   ├── raw/demo/
│   │   ├── images/                  # 原始实验影像
│   │   └── masks/                   # 分割掩膜
│   └── processed/
│       └── np5.npz                  # 标准化中间数据
├── docs/devlog/
│   └── 01_preprocessing_plan.md
├── notebooks/
│   ├── 01_Preprocessing.ipynb
│   ├── 02_run_analysis.ipynb
│   └── 03_plot_figures.ipynb
├── src/
│   ├── __init__.py
│   ├── utils.py                     # 配置读取、随机种子
│   ├── filters.py                   # 公共数学计算
│   ├── preprocessing.py             # 实验影像预处理
│   └── visualization.py             # 可视化
├── tests/
│   ├── test_filters.py
│   ├── test_preprocessing.py
│   └── test_regression.py
├── outputs/
│   └── preprocessing_preview.png
├── main.py                          # 统一运行入口
├── environment.yml
├── environment.lock.yml
└── README.md
```

原始数据、中间数据和实验结果继续通过 `.gitignore` 排除，代码仓库保留目录结构及数据准备说明。

## 3. 预处理计算 Pipeline

### 3.1 数据流

```mermaid
flowchart TD
    A[原始 PNG] --> B[读取灰度影像]
    C[Mask PNG] --> D[掩膜二值化]
    D --> E[掩膜有效性检查]
    E --> F[计算前景质心]
    B --> G[亚像素中心裁剪]
    F --> G
    G --> H[64 × 64 Crop]
    H --> I[灰度取反]
    I --> J[DoG 高斯差分滤波]
    J --> K[超高斯窗加权]
    K --> L[去均值]
    L --> M[L2 归一化]
    M --> N[Target]
    H --> O[Raw]
    F --> P[Center XY]
    N --> Q[批量结果汇总]
    O --> Q
    P --> Q
    Q --> R[np5.npz]
    Q --> S[Preview PNG]
```

### 3.2 科研计算规范

以下参数及公式以现有 Notebook 为基准。

| 步骤 | 操作 | 默认参数 |
|---|---|---|
| 01 | 灰度读取 | PIL `L`，float64 |
| 02 | 掩膜二值化 | `> 127` |
| 03 | 前景质心 | 前景像素坐标均值 |
| 04 | 中心裁剪 | 64 × 64 |
| 05 | 亚像素插值 | `order=1` |
| 06 | 边界处理 | `reflect` |
| 07 | 灰度取反 | `-crop` |
| 08 | DoG 滤波 | σ₁ = 1.2，σ₂ = 8.0 |
| 09 | 超高斯窗 | radius = 25 |
| 10 | 去均值 | 全部像素 |
| 11 | L2 归一化 | ε = 1e-12 |

#### A. 前景质心

设二值掩膜为 $M$，前景像素集合为 $\Omega$。

$$
c_x=\frac{1}{|\Omega|}\sum_{(x,y)\in\Omega}x,\qquad
c_y=\frac{1}{|\Omega|}\sum_{(x,y)\in\Omega}y
$$

NumPy 数组使用 `(y, x)` 索引，输出质心统一保存为 `(x, y)`。

#### B. 超高斯窗

$$
W(x,y)=\exp\left[-\frac{\left((x-c)^2+(y-c)^2\right)^2}{2r^4}\right]
$$

其中 $c=(64-1)/2=31.5$，$r=25$。

#### C. 高斯差分滤波

设裁剪后的影像为 $I$。

$$
F=\left[G_{1.2}*(-I)-G_{8.0}*(-I)\right]\odot W
$$

#### D. 去均值和归一化

$$
F_c=F-\operatorname{mean}(F)
$$

$$
T=\frac{F_c}{\|F_c\|_2+10^{-12}}
$$

最终的 $T$ 为后续结构匹配使用的 `target`。

## 4. 分步实施计划

### Step 0 — 建立重构前的结果基准

- [ ] 保留原始 `01_Preprocessing.ipynb` 的 Git 版本。
- [ ] 检查原始影像和掩膜的 150 对文件。
- [ ] 将现有 `D:/Data-DynaChron/np5.npz` 作为只读参考结果。
- [ ] 记录参考文件 SHA-256、数组形状、数据类型及帧号。
- [ ] 确保重构后的程序使用独立输出位置。

**验收标准**　参考文件包含 150 帧，帧号为 0–149，能够用于后续逐帧数值对比。

### Step 1 — 抽离公共数学计算

目标文件为 `src/filters.py`。

- [ ] 抽离超高斯窗生成函数。
- [ ] 抽离 DoG 滤波及窗口加权函数。
- [ ] 抽离去均值和 L2 归一化函数。
- [ ] 编写函数文档和类型标注。
- [ ] 使用人工构造数据进行单元测试。

| 函数 | 输入 | 输出 |
|---|---|---|
| `make_super_gaussian_window()` | 尺寸、半径 | 二维窗口 |
| `apply_dog_filter()` | 影像、两个 σ、窗口 | 滤波影像 |
| `normalize_target()` | 滤波影像、ε | 归一化影像 |

公共滤波函数接收已经确定灰度方向的影像。01 的灰度取反由预处理模块负责，保留 02 自身的理论投影处理方式。

**验收标准**

- 窗口与原 Notebook 的计算结果一致。
- 滤波结果与原公式一致。
- 归一化后均值接近 0，L2 范数接近 1。
- 零范数输入触发明确异常。

### Step 2 — 抽离单帧预处理

目标文件为 `src/preprocessing.py`。

- [ ] 实现灰度影像读取。
- [ ] 实现掩膜二值化及有效性检查。
- [ ] 实现前景质心计算。
- [ ] 实现亚像素中心裁剪。
- [ ] 调用 Step 1 的公共滤波函数。
- [ ] 使用 `FrameResult` 统一单帧返回结果。

```python
@dataclass
class FrameResult:
    image: np.ndarray
    mask: np.ndarray
    center_xy: tuple[float, float]
    crop: np.ndarray
    target: np.ndarray
```

主要调用关系为

```text
load_and_preprocess_frame()
    ├── load_grayscale()
    └── preprocess_frame()
        ├── compute_centroid()
        ├── crop_centered()
        ├── apply_dog_filter()
        └── normalize_target()
```

**验收标准**　选取第 0、75、149 帧，分别比较新旧结果的质心、裁剪影像和归一化影像，确保计算一致。

### Step 3 — 抽离批量处理与数据导出

继续完善 `src/preprocessing.py`。

- [ ] 实现 `export_frames()`。
- [ ] 实现 `run_preprocessing(config)`。
- [ ] 检查帧号唯一性和递增顺序。
- [ ] 处理全部 150 帧。
- [ ] 使用 `np.savez_compressed()` 保存。
- [ ] 使用同目录临时文件完成写入，验证成功后再替换目标文件。
- [ ] 保留原始 NPZ 的八个字段。

#### 数据接口规范

| 字段 | 目标形状 | 内容 |
|---|---|---|
| `frame_ids` | `(150,)` | 原始帧编号 |
| `centers_xy` | `(150, 2)` | 质心坐标 |
| `raw` | `(150, 64, 64)` | 裁剪影像 |
| `targets` | `(150, 64, 64)` | 归一化影像 |
| `image_dir` | 标量字符串 | 原图目录 |
| `image_names` | `(150,)` | 原图文件名 |
| `mask_dir` | 标量字符串 | 掩膜目录 |
| `mask_names` | `(150,)` | 掩膜文件名 |

目录字段使用相对于项目根目录的路径，数值字段保持原计算精度。

**验收标准**　生成 `data/processed/np5.npz`，通过现有 02 的 `read_targets()` 输入检查，并完成全部 150 帧的回归测试。

### Step 4 — 抽离可视化

目标文件为 `src/visualization.py`。

- [ ] 实现 `plot_preprocessing()`。
- [ ] 保留原有灰度配色。
- [ ] 保留蓝色掩膜轮廓。
- [ ] 保留橙色裁剪框。
- [ ] 返回 Matplotlib `Figure`。
- [ ] 支持 Notebook 展示和命令行保存。
- [ ] 命令行输出 300 DPI PNG。

| Frame 0 | Crop | Fit input |
|---|---|---|
| 原始影像、掩膜轮廓、中心裁剪框 | 64 × 64 ROI | 滤波归一化影像 |

**验收标准**　生成 `outputs/preprocessing_preview.png`，第 0 帧的裁剪位置、掩膜轮廓和处理结果与原 Notebook 一致。

### Step 5 — 参数配置化

创建 `configs/demo.yaml`，作为可以独立加载的完整实验配置。

```yaml
project:
  name: DynaChron

experiment:
  seed: 42
  deterministic: true

paths:
  raw_data: data/raw/demo
  processed_data: data/processed
  outputs: outputs
  checkpoints: checkpoints

dataset:
  name: np5
  image_dir: images
  mask_dir: masks
  image_pattern: "{frame:05d}.png"
  mask_pattern: "{frame:05d}.png"

  frames:
    start: 0
    stop: 150
    step: 1

preprocessing:
  crop_size: 64
  mask_threshold: 127
  interpolation_order: 1
  boundary_mode: reflect

  filter:
    sigma_small: 1.2
    sigma_large: 8.0
    window_radius: 25.0

  normalization:
    epsilon: 1.0e-12

  preview:
    enabled: true
    frame: 0
    filename: preprocessing_preview.png
```

- [ ] 在 `src/utils.py` 中新增 `load_config()`。
- [ ] 统一使用 `pathlib.Path`。
- [ ] 相对数据路径统一基于项目根目录解析。
- [ ] 启动时检查必填配置和原始数据完整性。
- [ ] 当前版本限定裁剪尺寸为 64，以兼容 02。
- [ ] 保留现有 `default.yaml` 的初始化行为。

**验收标准**　核心计算代码不包含 `D:/Data-DynaChron` 等个人电脑绝对路径。更换数据集时只需要调整配置和准备对应的数据。

### Step 6 — 接入统一运行入口

扩展现有 `main.py`。

```mermaid
flowchart TD
    A[解析命令行参数] --> B[加载 YAML]
    B --> C[初始化随机种子]
    C --> D[检查输入配置与数据]
    D --> E[执行预处理]
    E --> F[导出 NPZ]
    F --> G[保存预览图]
    G --> H[验证输出]
    H --> I[打印成功日志]
```

- [ ] 复用已有 `argparse`。
- [ ] 复用已有 `set_seed()`。
- [ ] 当配置包含 `preprocessing` 时调用 `run_preprocessing()`。
- [ ] 使用标准日志输出处理进度及结果位置。
- [ ] 发生错误时返回非零退出码。
- [ ] 支持重复运行同一条 Demo 命令。

**验收标准**　在项目根目录执行

```bash
python main.py --config configs/demo.yaml
```

预期终端输出

```text
==================================================
Project: DynaChron
Random seed: 42
Deterministic: True
==================================================

[Preprocessing] Starting...
[Preprocessing] Dataset: np5
[Preprocessing] Processing 150 frames
[Preprocessing] Target shape: (150, 64, 64)
[Preprocessing] Saved: data/processed/np5.npz
[Preprocessing] Saved: outputs/preprocessing_preview.png
[Preprocessing] Completed successfully.
```

### Step 7 — 精简原始 Notebook

重构 `01_Preprocessing.ipynb`，保留以下五个部分。

| Cell | 内容 |
|---|---|
| 1 | 方法介绍及数学原理 |
| 2 | 导入项目模块 |
| 3 | 加载实验配置 |
| 4 | 单帧预处理与预览 |
| 5 | 批量预处理与导出 |

目标调用形式

```python
from src.utils import load_config
from src.preprocessing import load_and_preprocess_frame, run_preprocessing
from src.visualization import plot_preprocessing

config = load_config("configs/demo.yaml")

result = load_and_preprocess_frame(0, config)
fig = plot_preprocessing(result, frame_id=0)

output_path = run_preprocessing(config)
print(output_path)
```

Notebook 增加项目根目录定位代码，确保从项目根目录或 `notebooks/` 启动内核均可导入模块。

**验收标准**

- Notebook 中不存在重复的科研计算函数。
- 不存在个人绝对路径。
- Restart Kernel and Run All 可以完整执行。
- Notebook 与命令行输出的数值结果一致。

### Step 8 — 自动化测试与回归验证

#### 8.1 单元测试

- [ ] 超高斯窗数值及对称性。
- [ ] DoG 滤波正确性。
- [ ] L2 归一化正确性。
- [ ] 已知掩膜的质心计算。
- [ ] 整数及亚像素中心裁剪。
- [ ] 边缘反射处理。
- [ ] 空掩膜和全前景掩膜。
- [ ] 图像与掩膜尺寸不一致。
- [ ] 缺失文件及非法帧号。

#### 8.2 集成测试

- [ ] 使用临时生成的 PNG 数据执行完整预处理。
- [ ] 检查 NPZ 八个字段。
- [ ] 检查预览图能否正常打开。
- [ ] 检查重复执行结果一致。
- [ ] 检查运行失败时不会破坏已有有效结果。

#### 8.3 全量回归测试

使用原始 `np5.npz` 作为参考，对全部 150 帧进行比较。

| 比较对象 | 验收标准 |
|---|---|
| `frame_ids` | 完全一致 |
| `centers_xy` | `rtol=1e-12, atol=1e-12` |
| `raw` | `rtol=1e-12, atol=1e-12` |
| `targets` | `rtol=1e-12, atol=1e-12` |
| 每帧均值 | 绝对值 ≤ 1e-7 |
| 每帧 L2 范数 | 与 1 的误差 ≤ 1e-6 |
| 文件名 | 与原始数据对应 |

参考文件路径通过环境变量 `DYNACHRON_REFERENCE_NPZ` 提供，不硬编码到测试源码中。

常规测试命令

```bash
python -m pytest tests/ -v
```

全量回归测试命令

```powershell
$env:DYNACHRON_REFERENCE_NPZ = "D:/Data-DynaChron/np5.npz"
python -m pytest tests/test_regression.py -v
```

缺少外部参考数据时，常规测试允许跳过全量回归测试。但 Phase 01 正式验收必须通过全量回归测试。

### Step 9 — 环境与 README 完善

- [ ] 在 `environment.yml` 中显式添加 `pillow`。
- [ ] 核对已有锁定环境中的依赖版本。
- [ ] 整理 Demo 数据目录结构。
- [ ] 使用完整 NP5 数据进行一次独立环境复现。
- [ ] 保留用户现有 README 修改。
- [ ] 根据实际运行结果填写成功日志及结果文件。
- [ ] 在开发日志中记录重构过程和回归测试结果。

Demo 数据发布链接在数据正式托管后填写，不使用虚构链接。

## 5. 后续阶段衔接

### Phase 01 → Phase 02

01 输出 `data/processed/np5.npz`。02 读取方式如下。

```python
with np.load(path, allow_pickle=False) as data:
    frame_ids = data["frame_ids"]
    targets = data["targets"]
```

保持以下接口约束。

- 帧号唯一且包含第 0 帧。
- `targets.shape == (150, 64, 64)`。
- 每帧满足零均值和单位 L2 范数。
- 滤波参数与后续理论投影保持一致。

后续重构 02 时，复用 `src/filters.py` 的公共 NumPy 数学计算，另行验证 PyTorch 实现及梯度行为。

### Phase 02 → Phase 03

02 生成结构匹配结果、优化结果和三维轨迹 PDB。03 加载轨迹文件，生成结构域可视化结果，最终目标产物为 `outputs/figures/trajectory.png`。

Phase 01 暂不修改 02、03 的计算实现。

## 6. Git 提交计划

建议每个独立功能通过测试后进行一次提交，以便审稿、追踪和回退。

| 顺序 | Commit message |
|---|---|
| 01 | `test: establish preprocessing regression baseline` |
| 02 | `refactor: extract shared image filtering functions` |
| 03 | `refactor: extract single-frame preprocessing pipeline` |
| 04 | `refactor: implement batch preprocessing and NPZ export` |
| 05 | `refactor: extract preprocessing visualization` |
| 06 | `feat: add configurable preprocessing parameters` |
| 07 | `feat: integrate preprocessing into CLI entry point` |
| 08 | `refactor: simplify preprocessing notebook` |
| 09 | `test: validate preprocessing against all 150 reference frames` |
| 10 | `docs: document reproducible preprocessing workflow` |

建议阶段版本标签为 `v0.2.0`，在全部验收通过并确认提交后创建。

## 7. Phase 01 最终验收清单

### 代码质量

- [ ] 核心科研计算全部移入 `src/`。
- [ ] Notebook 只保留说明和函数调用。
- [ ] 不存在个人绝对路径。
- [ ] 不存在隐式全局数据依赖。
- [ ] 公共函数具备类型标注和文档说明。

### 科研正确性

- [ ] 150 帧全部处理成功。
- [ ] 新旧质心逐帧一致。
- [ ] 新旧裁剪结果逐帧一致。
- [ ] 新旧归一化结果逐帧一致。
- [ ] 满足 02 输入接口要求。

### 可复现性

- [ ] 环境能够独立安装。
- [ ] 单元测试和集成测试通过。
- [ ] 全量回归测试通过。
- [ ] Notebook 可以从头运行。
- [ ] 命令行可以重复执行。
- [ ] README 包含完整数据准备和运行说明。

### 最终交付效果

审稿人在完成环境安装和 Demo 数据准备后，在项目根目录执行

```bash
python main.py --config configs/demo.yaml
```

预期终端显示

```text
[Preprocessing] Processing 150 frames
[Preprocessing] Target shape: (150, 64, 64)
[Preprocessing] Completed successfully.
```

生成两个可核对的结果。

| 文件 | 验收内容 |
|---|---|
| `data/processed/np5.npz` | 150 帧标准化影像及相关元数据 |
| `outputs/preprocessing_preview.png` | 原图、质心裁剪区域、归一化拟合输入三联图 |

**Phase 01 的完成标志是单条命令能够复现原始 150 帧预处理结果，并通过逐帧数值一致性验证。**
