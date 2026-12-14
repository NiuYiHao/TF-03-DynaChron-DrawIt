# DynaChron Pipeline 重构计划 — Phase 01：影像预处理

**文档位置**　`docs/devlog/01_preprocessing_plan.md`  
**当前阶段**　探索性开发与模块化  
**重构对象**　`notebooks/01_Preprocessing.ipynb`  
**验证数据**　TDP-43 NP5，完整 150 帧  
**状态**　Step 0–9 已按本次授权范围完成。Step 9 完成 7/7 项，README 仅提供草稿，完整数据准备说明尚未发布。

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

- [x] 保留原始 `01_Preprocessing.ipynb` 的 Git 版本。
- [x] 检查原始影像和掩膜的 150 对文件。
- [x] 将现有 `D:/Data-DynaChron/np5.npz` 作为只读参考结果。
- [x] 记录参考文件 SHA-256、数组形状、数据类型及帧号。
- [x] 确认重构计划中的输出位置与参考文件路径独立。

**验收标准**　参考文件包含 150 帧，帧号为 0–149，能够用于后续逐帧数值对比。

#### 检查结果（2026-12-13）

**通过。** `frame_ids` 与 `np.arange(150)` 完全一致。参考文件只读打开，大小为 9,095,391 字节。计划输出 `data/processed/np5.npz` 位于项目内，检查时该文件不存在。本次未生成新结果，新旧结果的逐帧回归比较留待重构后执行。

| 基准项 | 记录值 |
|---|---|
| Notebook 最近一次修改提交 | `42e5b360d3891ba9a3d8ca893dede8fcdb80eb5f` |
| Notebook Git blob（工作区与 HEAD 一致） | `2d0d077800d3fbb72e67dcbb279bc7afb587297e` |
| Notebook SHA-256 | `751637fc0bfeac243a3a72fbebb0bed1cd1271171d8eb92fef51a46eed48d9a4` |
| 参考 NPZ SHA-256 | `756cc32d5782c41057669c60ca6f059cb207d144a32c0ab3e76f7460b33be9c5` |

**参考 NPZ 实测字段**

| 字段 | 形状 | NumPy dtype |
|---|---|---|
| `frame_ids` | `(150,)` | `int64` |
| `centers_xy` | `(150, 2)` | `float64` |
| `raw` | `(150, 64, 64)` | `float64` |
| `targets` | `(150, 64, 64)` | `float64` |
| `image_dir` | `()` | `<U60` |
| `image_names` | `(150,)` | `<U9` |
| `mask_dir` | `()` | `<U62` |
| `mask_names` | `(150,)` | `<U9` |

**逐帧检查**

- 原图与掩膜分别来自 `D:/Data-DynaChron/20250103_E2S5_TDP-43 150mM NaCl_NP5_origin` 和 `D:/Data-DynaChron/20250103_E2S5_TDP-43 150mM NaCl_NP5_mask_new`。两组文件名均从 `00000.png` 到 `00149.png`，与 NPZ 记录一致。全部 150 对均可解码，尺寸均为 137 × 137。
- 以灰度值 `> 127` 判定前景，每帧均有前景和背景。重新计算的 150 个质心按 `(x, y)` 排列后与 `centers_xy` 完全一致。
- `centers_xy`、`raw`、`targets` 均无 NaN 或无穷值。逐帧计算后，`targets` 的均值绝对值最大为 `7.589415207398531e-19`，L2 范数与 1 的最大绝对误差为 `1.3322676295501878e-15`，均满足 Step 8 的阈值。

**输入文件校验值**　原图和掩膜分别按帧号升序计算每个 PNG 的 SHA-256，将 150 个二进制摘要依次拼接后再计算一次 SHA-256。

- 原图组 `b7db551bade00e466a583bf7436c07784ba75ad1a7a5b5960f2035ec75056ea7`
- 掩膜组 `6c5cd89aa7a9ec35be0d62788665114dc153a3cdf00d0fc67240d8aa31951093`

### Step 1 — 抽离公共数学计算

目标文件为 `src/filters.py`。

- [x] 抽离超高斯窗生成函数。
- [x] 抽离 DoG 滤波及窗口加权函数。
- [x] 抽离去均值和 L2 归一化函数。
- [x] 编写函数文档和类型标注。
- [x] 使用人工构造数据进行单元测试。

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

#### 检查结果（2026-12-13）

**通过。** 在 `dynachron` 环境（NumPy 2.2.6、SciPy 1.15.2、pytest 9.2.0）中运行 `python -m pytest tests/test_filters.py -q`，9 项测试全部通过。AnyIO 的 pytest 插件产生 1 条关于 pytest 10 移除旧别名的警告。

| 检查项 | 实测结果 |
|---|---|
| 超高斯窗 | 63 × 63 和 64 × 64 窗口均上下、左右对称。64 × 64 窗口与 01 原公式逐元素相等。 |
| DoG 与窗口加权 | 对边缘脉冲、线性梯度、固定种子 42 的均匀噪声分别使用 `-crop`，三组输出均与 01 原公式逐元素相等。 |
| 归一化 | 三组输出均与原公式逐元素相等。均值绝对值 ≤ 1e-7，L2 范数与 1 的绝对误差 ≤ 1e-6。输入保持不变，自定义 ε 生效。 |
| 异常输入 | 零范数、窗口形状不匹配、半径为零、滤波尺度顺序颠倒及负 ε 均触发 `ValueError`。 |

本次仅验证 `src/filters.py` 的公共计算。原 Notebook 保持不变，尚未接入单帧预处理或执行 NP5 全量回归。

### Step 2 — 抽离单帧预处理

目标文件为 `src/preprocessing.py`。

- [x] 实现灰度影像读取。
- [x] 实现掩膜二值化及有效性检查。
- [x] 实现前景质心计算。
- [x] 实现亚像素中心裁剪。
- [x] 调用 Step 1 的公共滤波函数。
- [x] 使用 `FrameResult` 统一单帧返回结果。

**第 1 项检查结果（2026-12-13）**　`load_grayscale(path)` 沿用 01 的 Pillow `convert("L")`，返回二维 `float64` 数组，保留 0–255 灰度范围。在 `dynachron` 环境运行 `python -m pytest tests/test_preprocessing.py -q`，3 项测试均通过，覆盖灰度 PNG 像素与形状保留、RGB 转灰度、缺失文件异常。测试使用临时文件，尚未进行单帧全流程验收。

**第 2 项检查结果（2026-12-13）**　`binarize_mask(grayscale, image_shape, threshold=127)` 返回二维布尔掩膜，保留原始灰度数组。按 01 的严格大于规则，127 属于背景，128 属于前景。新增 6 项测试，覆盖默认阈值边界、自定义阈值、尺寸不一致、非二维输入、全背景和全前景。后四种情况均触发 `ValueError`。在 `dynachron` 环境运行 `python -m pytest tests -q`，全部 18 项通过，另有 1 条 AnyIO 插件兼容性警告。本次使用人工数据，未执行 NP5 全量回归。

**第 3 项检查结果（2026-12-13）**　`compute_centroid(mask)` 沿用 01 的 `np.argwhere(mask).mean(axis=0)`，按从零开始的 `(x, y)` 顺序返回前景像素的平均坐标，保留小数。新增 5 项测试，覆盖边缘单像素、非对称掩膜的小数质心、无前景、非二维输入和非布尔输入。在 `dynachron` 环境运行 `python -m pytest tests -q`，全部 23 项通过，另有 1 条 AnyIO 插件兼容性警告。

按参考 NPZ 的 `mask_names` 顺序读取 150 张 NP5 掩膜，以 `> 127` 二值化并计算质心。输出形状为 `(150, 2)`，与 Step 0 基准的 `centers_xy` 逐元素相等，最大绝对误差为 0 像素。本次仅核对质心，未执行裁剪。

**第 4 项检查结果（2026-12-13）**　`crop_centered(image, center_xy, size=64)` 保留浮点质心，沿用 01 的采样坐标顺序，以 `(size - 1) / 2` 计算中心偏移（64 × 64 时为 31.5）。默认使用双线性插值和反射边界。新增 10 项测试，覆盖整数与亚像素中心、插值权重、边角反射、非法尺寸、非有限坐标、空图及非二维输入。在 `dynachron` 环境运行 `python -m pytest tests -q`，全部 33 项通过，另有 1 条 AnyIO 插件兼容性警告。

从 NP5 原图和掩膜重新计算质心并裁剪全部 150 帧。结果形状为 `(150, 64, 64)`，类型为 `float64`。与 Step 0 参考 NPZ 的 `raw` 逐像素比较，614,400 个像素全部相等，最大绝对误差为 0。未接入公共滤波函数。

**第 5 项检查结果（2026-12-13）**　`prepare_target(crop)` 将裁剪影像转换为 float64 后取反，调用 Step 1 的超高斯窗、DoG 滤波和归一化函数。默认窗口半径为 25，两个 σ 分别为 1.2 和 8，ε 为 1e-12。新增 6 项测试，覆盖灰度方向、输入保留、参数传递、零范数和非法形状。在 `dynachron` 环境运行 `python -m pytest tests -q`，全部 39 项通过，另有 1 条 AnyIO 插件兼容性警告。

使用 `np.random.default_rng(42)` 生成 150 组 64 × 64 均匀随机灰度数组（0 至 255），与 01 原公式逐像素比较，最大绝对误差为 0。

**第 5 项 NP5 真实数据回归（2026-12-13）通过。** 参考 NPZ 的 SHA-256 与 Step 0 一致，帧号为 0–149。分别对参考 `raw` 直接调用 `prepare_target()`，以及从原图和掩膜重新计算质心、裁剪后调用 `prepare_target()`。重新裁剪的数组与 `raw` 逐元素相等。两条路径的输出均为 `(150, 64, 64)` 的 `float64` 数组，全部 150 帧均通过与参考 `targets` 的比较（`rtol=1e-12, atol=1e-12`）。

| 检查项 | 两条路径各自的结果 |
|---|---|
| 最大绝对误差 | `2.7755575615628914e-17` |
| 非零差异像素数 | 195,751 / 614,400，全部在容差内 |
| 单帧均值绝对值的最大值 | `7.589415207398531e-19` |
| 单帧 L2 范数与 1 的最大绝对误差 | `1.2212453270876722e-15` |

**运行环境记录**　沙箱内可见文件元数据，但读取内容被拒绝。沙箱外已成功读取参考数据，启用 Python 的 `-X faulthandler` 后定位到 `normalize_target()` 调用 `np.linalg.norm` 时出现 Windows 异常 `0xc06d007f`。仅在本次进程的 `PATH` 前端依次加入 `dynachron` 环境的 `Library\bin` 和环境根目录后，两条路径均运行成功。未修改系统设置，未确定具体冲突的动态库。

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
        ├── binarize_mask()
        ├── compute_centroid()
        ├── crop_centered()
        └── prepare_target()
            ├── make_super_gaussian_window()
            ├── apply_dog_filter()
            └── normalize_target()
```

**验收标准**　选取第 0、75、149 帧，分别比较新旧结果的质心、裁剪影像和归一化影像，确保计算一致。

**第 6 项检查结果（2026-12-13）通过。** `preprocess_frame(image, mask, config=None)` 接收灰度数组，`load_and_preprocess_frame(frame, config)` 按配置读取图像对。两者均返回包含 `image`、`mask`、`center_xy`、`crop` 和 `target` 的 `FrameResult`。新增 2 项测试，覆盖五个字段、文件名与参数配置、错误帧号提示。在 `dynachron` 环境执行 `python -m pytest tests -q`，41 项全部通过，另有 1 条 AnyIO 插件兼容性警告。

**Step 2 单帧验收**　参考 NPZ 的 SHA-256 与 Step 0 一致。通过文件入口分别读取下列三帧，返回的原图和布尔掩膜均与对应 PNG 的灰度值和 `> 127` 二值化结果一致。其余字段与参考 NPZ 比较如下。

| NP5 帧号 | 质心与 centers_xy | 裁剪与 raw | target 与 targets 的最大绝对误差 |
|---|---|---|---|
| 0 | 完全一致 | 完全一致 | 0 |
| 75 | 完全一致 | 完全一致 | 1.3877787807814457e-17 |
| 149 | 完全一致 | 完全一致 | 0 |

三帧的归一化结果均为 64 × 64，全部通过 `rtol=1e-12, atol=1e-12` 检查。未执行批量导出。

### Step 3 — 抽离批量处理与数据导出

继续完善 `src/preprocessing.py`。

- [x] 实现 `export_frames()`。
- [x] 实现 `run_preprocessing(config)`。
- [x] 检查帧号唯一性和递增顺序。
- [x] 处理全部 150 帧。
- [x] 使用 `np.savez_compressed()` 保存。
- [x] 使用同目录临时文件完成写入，验证成功后再替换目标文件。
- [x] 保留原始 NPZ 的八个字段。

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

#### Step 3 检查结果（2026-12-14）

**通过。** `run_preprocessing(config)` 按半开区间调用 `export_frames(frames, config, output_path)` 并返回路径。为兼容 02，要求帧号从 0 开始且严格递增，裁剪尺寸为 64 × 64。检查有限值及归一化后，压缩写入同目录临时文件，以 `allow_pickle=False` 回读核对各字段类型和内容，成功后替换目标文件。

使用内存配置读取本机 NP5 数据，生成 `data/processed/np5.npz`（9,095,278 字节）。参考文件 SHA-256 与 Step 0 一致。调用 02 Notebook 的 `read_targets()` 成功读取 0–149 帧，输出形状为 `(150, 64, 64)`。八个字段均使用 DEFLATE 压缩。

| 与参考 NPZ 比较 | 150 帧验收结果 |
|---|---|
| 帧号、原图及掩膜文件名 | 全部相等 |
| 质心、裁剪影像 | 最大绝对误差均为 0 |
| 归一化影像 | 最大绝对误差 2.7755575615628914e-17，全部满足 `rtol=1e-12, atol=1e-12` |
| 原图和掩膜目录 | 项目根目录相对路径，位于 `../../Data-DynaChron/` 下，解析后与参考目录一致 |

新增 `tests/test_export.py`，覆盖重复导出、非法帧号、尺寸及扩展名检查。模拟输入缺失、归一化不合格、写入失败和回读不一致，旧文件均保持不变，无临时文件残留。`python -m pytest tests -q` 共 54 项通过，出现 AnyIO 插件兼容性及 pytest 缓存写入权限两条警告。

### Step 4 — 抽离可视化

目标文件为 `src/visualization.py`。

- [x] 实现 `plot_preprocessing()`。
- [x] 保留原有灰度配色。
- [x] 保留蓝色掩膜轮廓。
- [x] 保留橙色裁剪框。
- [x] 返回 Matplotlib `Figure`。
- [x] 支持 Notebook 展示和命令行保存。
- [x] 命令行输出 300 DPI PNG。

| Frame 0 | Crop | Fit input |
|---|---|---|
| 原始影像、掩膜轮廓、中心裁剪框 | 64 × 64 ROI | 滤波归一化影像 |

**验收标准**　生成 `outputs/preprocessing_preview.png`，第 0 帧的裁剪位置、掩膜轮廓和处理结果与原 Notebook 一致。

#### Step 4 检查结果（2026-12-14）

**通过。** `src/visualization.py` 中的 `plot_preprocessing(result, frame_id=0)` 返回 Matplotlib `Figure`，供 Notebook 显示。`save_preprocessing_preview(result, output_path, frame_id=0)` 以 300 DPI 保存 PNG，随后关闭本次创建的图。命令行验证使用 Agg 后端直接调用保存函数，未改动统一入口和配置。

使用 NP5 第 0 帧原图和掩膜重新计算单帧结果，质心、裁剪影像及拟合输入均通过与 Step 3 输出的比较。生成的 `outputs/preprocessing_preview.png` 为 2700 × 900 像素。独立运行 01 的原始 `preview(0)`，在相同环境以 300 DPI 渲染后逐像素比较，2,430,000 个像素中差异数为 0。原函数调用 `plt.show()` 时出现 Agg 无交互窗口提示，不影响渲染。

新增 `tests/test_visualization.py`，检查三联图数据、标题和灰度色图、掩膜轮廓及裁剪框的位置和颜色、PNG 尺寸与分辨率、图形关闭和扩展名检查。运行 `python -m pytest tests -q -p no:cacheprovider`，57 项全部通过，另有 1 条 AnyIO 插件兼容性警告。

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

- [x] 在 `src/utils.py` 中新增 `load_config()`。
- [x] 统一使用 `pathlib.Path`。
- [x] 相对数据路径统一基于项目根目录解析。
- [x] 启动时检查必填配置和原始数据完整性。
- [x] 当前版本限定裁剪尺寸为 64，以兼容 02。
- [x] 保留现有 `default.yaml` 的初始化行为。

**验收标准**　核心计算代码不包含 `D:/Data-DynaChron` 等个人电脑绝对路径。更换数据集时只需要调整配置和准备对应的数据。

#### Step 5 检查结果（2026-12-14）

**通过。** 已创建 `configs/demo.yaml`。Step 0 的两组 SHA-256 校验通过后，将 150 对 NP5 文件复制到 `data/raw/demo/images/` 和 `data/raw/demo/masks/`。这些文件由 Git 忽略，在其他电脑上需要另行准备。原始数据保持不变。

`src.utils.load_config()` 使用项目根目录解析相对路径，检查必填项、帧范围、64 × 64 裁剪限制、滤波及预览参数。启动时逐对检查输入路径、解码和尺寸。300 张 PNG 均可读，150 对尺寸均匹配。`main.py` 和 `main.py --config configs/demo.yaml` 均完成初始化。默认配置未修改，入口尚未调度预处理。

在同一进程完成 Demo 初始化后，单独调用 `run_preprocessing()`，仅将处理结果目录改到临时目录。与 Step 3 输出相比，150 帧的帧号和文件名一致，质心与裁剪影像最大绝对误差均为 0，归一化影像最大绝对误差为 `2.7755575615628914e-17`。目录字段为项目内相对路径。原 NPZ 和预览图未覆盖。

Windows 上复现了 PyTorch 和 NumPy 的 OpenMP 运行库冲突。配置加载不再主动导入 PyTorch，入口在 NumPy 加载前为当前进程设置默认 `MKL_THREADING_LAYER=SEQUENTIAL`，保留已有环境值。未修改系统环境变量。

新增 `tests/test_config.py`，覆盖工作目录变化、配置缺项、非法值和末帧输入缺失、损坏、尺寸不匹配等情况。`python -m pytest tests -q -p no:cacheprovider` 共 70 项通过，另有 1 条 AnyIO 插件兼容性警告。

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

- [x] 复用已有 `argparse`。
- [x] 复用已有 `set_seed()`。
- [x] 当配置包含 `preprocessing` 时调用 `run_preprocessing()`。
- [x] 使用标准日志输出处理进度及结果位置。
- [x] 发生错误时返回非零退出码。
- [x] 支持重复运行同一条 Demo 命令。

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

#### Step 6 检查结果（2026-12-14）

**通过。** 在项目根目录使用 `dynachron` 环境连续执行两次 `python main.py --config configs/demo.yaml`，退出码均为 0，日志与上方预期关键行一致。入口复用 `argparse`、`load_config()` 和 `set_seed()`，完成预处理后回读 NPZ 检查帧号和形状。启用预览时使用 Agg 后端保存并校验 PNG，所有检查通过后才记录成功。

| 检查项 | 结果 |
|---|---|
| NPZ | 保留 8 个字段，帧号 0–149，目标形状 (150, 64, 64)。目录字段更新为 `data/raw/demo/images` 和 `data/raw/demo/masks`。 |
| 与 Step 3 比较 | 帧号、文件名、质心和裁剪影像完全一致，归一化影像最大绝对误差为 2.7755575615628914e-17。 |
| PNG | 第 0 帧三联图，2700 × 900，300 DPI，文件 SHA-256 与 Step 4 一致。 |
| 重复运行 | 两次生成的 NPZ 和 PNG 各自的 SHA-256 均一致。 |

新增 `tests/test_cli.py`，用独立进程检查默认配置仅初始化、配置文件缺失时返回非零退出码且不打印成功日志、预览开启及关闭。运行 `python -m pytest tests -q -p no:cacheprovider`，74 项全部通过，另有 1 条 AnyIO 插件兼容性警告。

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

- [x] Notebook 中不存在重复的科研计算函数。
- [x] 不存在个人绝对路径。
- [x] Restart Kernel and Run All 可以完整执行。
- [x] Notebook 与命令行输出的数值结果一致。

**Step 7 检查结果（2026-12-14）通过。** 01 已精简为 1 个方法说明单元和 4 个代码单元。预览帧号和开关取自 Demo 配置，保留实际运行生成的第 0 帧三联图。批量导出复用 `run_preprocessing()`。

首次对比发现归一化影像最大绝对差为 2.78 × 10⁻¹⁷。将 Windows 下的 MKL 默认线程设置与 CLI 对齐后，使用 `nbclient` 和独立 Jupyter 临时目录，分别从项目根目录和 `notebooks/` 启动全新内核执行全部单元。两次均生成内嵌 PNG 并导出 150 帧，验证进程退出码为 0。两次 NPZ 与 CLI 产物的 SHA-256 均为 `45e59ca78c0378a381194310582bd6a9d23be2e196e012f4b4c96642c2327add`。

### Step 8 — 自动化测试与回归验证

#### 8.1 单元测试

- [x] 超高斯窗数值及对称性。
- [x] DoG 滤波正确性。
- [x] L2 归一化正确性。
- [x] 已知掩膜的质心计算。
- [x] 整数及亚像素中心裁剪。
- [x] 边缘反射处理。
- [x] 空掩膜和全前景掩膜。
- [x] 图像与掩膜尺寸不一致。
- [x] 缺失文件及非法帧号。

#### 8.2 集成测试

- [x] 使用临时生成的 PNG 数据执行完整预处理。
- [x] 检查 NPZ 八个字段。
- [x] 检查预览图能否正常打开。
- [x] 检查重复执行结果一致。
- [x] 检查运行失败时不会破坏已有有效结果。

#### 8.3 全量回归测试

- [x] 使用原始 `np5.npz` 作为参考，对全部 150 帧进行比较。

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

#### Step 8 检查结果（2026-12-14）

**通过。** 在 `dynachron` 环境分两次验证全部 75 项。未设置 `DYNACHRON_REFERENCE_NPZ` 时，常规套件 74 项通过，仅跳过外部基准测试。设置该变量后，单独运行 `tests/test_regression.py`，1 项通过。两次运行均有 AnyIO 插件兼容性警告。显式提供的路径无效或文件哈希不匹配时，测试会失败。

- 单元测试覆盖 8.1 全部九项。集成测试使用临时 PNG、配置和输出目录，实际解码 2700 × 900 的预览图。用全背景掩膜触发 CLI 重跑失败后，原 NPZ 和 PNG 均逐字节保持不变。
- 全量回归先验证 Step 0 的参考 SHA-256，再用 Demo 配置从原图和掩膜重新处理 0–149 帧，写入独立临时目录。校验全部八个字段，帧号及两组文件名完全相同，两个相对目录解析后与 Demo 配置一致。未覆盖项目正式输出。

| 150 帧实测指标 | 最大绝对误差或偏差 |
|---|---:|
| 质心坐标 | 0 |
| 裁剪影像 | 0 |
| 归一化影像 | 2.7755575615628914e-17 |
| 单帧均值相对 0 的偏差 | 7.589415207398531e-19 |
| 单帧 L2 范数相对 1 的偏差 | 1.3322676295501878e-15 |

### Step 9 — 环境与 README 完善

- [x] 在 `environment.yml` 中显式添加 `pillow`。
- [x] 核对已有锁定环境中的依赖版本。
- [x] 整理 Demo 数据目录结构。
- [x] 使用完整 NP5 数据进行一次独立环境复现。
- [x] 保留用户现有 README 修改。
- [x] 根据实际运行结果填写成功日志及结果文件（按用户要求仅在下方草稿中记录）。
- [x] 在开发日志中记录重构过程和回归测试结果。

Demo 数据发布链接在数据正式托管后填写，不使用虚构链接。

#### Step 9 检查结果（2026-12-14）

**独立环境复现通过。** 在 Windows 上从本机缓存按 `environment.lock.yml` 离线新建 Conda 环境。Python 3.10.22，220 个 Conda 包和 6 个 pip 包的版本与锁定文件逐项一致，`pip check` 未发现依赖问题。已在 `environment.yml` 显式声明 Pillow，并从锁定文件移除本机安装前缀。未验证联网解析未锁定的环境文件。

全量 NP5（原图与掩膜各 150 张）运行退出码为 0。与 Step 6 的 CLI 结果比较，NPZ 八字段完全一致，NPZ 与预览 PNG 的 SHA-256 均未改变。新环境中 75 项测试全部通过，无跳过，1 条 AnyIO 兼容性警告。详见[当日开发日志](2026-12-14.md)。

#### README「运行示例」草稿（仅供审阅）

> 2026-12-14 用户确认本次只在计划中保存草稿。未经单独批准，不修改 README。

**准备数据**

NP5 Demo 数据尚未发布下载链接，Git 仓库不包含原始影像。取得数据后，在项目根目录按以下结构放置文件。原图与掩膜各 150 张，帧号从 0 到 149，每对 PNG 同名且尺寸一致。

```text
data/raw/demo/
├── images/    00000.png … 00149.png
└── masks/     00000.png … 00149.png
```

**运行影像预处理**

在项目根目录激活已安装的环境，然后执行以下命令。

```bash
conda activate dynachron
python main.py --config configs/demo.yaml
```

运行成功时，终端会显示以下关键行。

```text
[Preprocessing] Processing 150 frames
[Preprocessing] Target shape: (150, 64, 64)
[Preprocessing] Saved: data/processed/np5.npz
[Preprocessing] Saved: outputs/preprocessing_preview.png
[Preprocessing] Completed successfully.
```

打开 `outputs/preprocessing_preview.png`，从左至右应看到第 0 帧原图（蓝色掩膜轮廓和橙色裁剪框）、64 × 64 裁剪区域及归一化拟合输入。后续分析使用 `data/processed/np5.npz` 中的 `frame_ids` 和 `targets`。重复运行会更新这两个输出文件。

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

- [x] 核心科研计算全部移入 `src/`。
- [x] Notebook 只保留说明和函数调用。
- [x] 不存在个人绝对路径。
- [x] 不存在隐式全局数据依赖。
- [x] 公共函数具备类型标注和文档说明。

### 科研正确性

- [x] 150 帧全部处理成功。
- [x] 新旧质心逐帧一致。
- [x] 新旧裁剪结果逐帧一致。
- [x] 新旧归一化结果逐帧一致。
- [x] 满足 02 输入接口要求。

### 可复现性

- [x] 环境能够独立安装。
- [x] 单元测试和集成测试通过。
- [x] 全量回归测试通过。
- [x] Notebook 可以从头运行。
- [x] 命令行可以重复执行。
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
