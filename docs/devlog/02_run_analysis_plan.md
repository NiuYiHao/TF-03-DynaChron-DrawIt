# DynaChron Pipeline 重构计划 — Phase 02：三维轨迹重建

**状态**　待实施，Step 0–15 均未验收  
**重构对象**　[02_run_analysis.ipynb](../../notebooks/02_run_analysis.ipynb)  
**上下游**　[01 影像预处理](01_preprocessing_plan.md) → 02 → [03 轨迹绘图](03_plot_figures_plan.md)

## 1. 目标与计算流程

从 150 帧 NP5 影像和 MD 候选库出发，为每帧确定模板、朝向及平移，按模板优化构象，导出可由 03 直接读取的多模型 PDB。审稿人应能分别检查原始匹配、优化后的拟合程度和 PDB 舍入带来的误差。

```mermaid
flowchart TD
    A[01 的 np5.npz] --> C[数据校验]
    B[MD Cα 候选库] --> C
    C --> D[生成观察方向与理论投影库]
    D --> E[逐帧筛选前三个模板]
    E --> F[Powell 位姿细调]
    F --> G[frame_matches.npz]
    G --> H[按模板分组并核对起点]
    H --> I[CryoSTAR 构象优化]
    H --> J[可选固定构象对照]
    J --> K[运动误差评估]
    I --> L[cryostar_refined.npz]
    L --> M[RRM1 对齐]
    N[已有 CryoSTAR 或 CryoDyna 结果] --> M
    M --> O[多模型 PDB]
    O --> P[回读并重新投影]
    P --> Q[projection_check.npz 与逐帧检查图]
    P --> R[验证通过的轨迹交给 03]
```

## 2. 现有基准与科研方法

以下为现有 Notebook 参数及归档观察值，供后续比较。正式验收需重新生成记录。

| 项目 | 原始设置或归档观察值 |
|---|---|
| 输入 | NP5 帧 0–149，150 × 64 × 64，模型库 32 × 414 × 3 |
| 像素尺度 | 2.7090114 Å/像素，沿用归档，交付 PNG 的物理尺度仍待标定 |
| 观察方向 | 384 个，SciPy Rotation 随机种子 43 |
| 候选与优化 | 每帧 3 个不同模板，Powell 细调旋转和平移 |
| CryoSTAR | 每模板 20 步，batch 上限 32，AdamW 学习率 1e-4，种子 1 |
| 归档匹配 | 25 个模板组，第 0 帧 MD 208，对应 PDB MODEL 14 |
| 归档优化 | 坐标形状 (150, 414, 3)，CC 中位数约 0.47963258 → 0.48146255 |
| 设备差异 | 归档 PyTorch 2.6.0+cu124、CUDA；当前环境 PyTorch 2.14.1+cpu |
| 可选分支 | 刚性对照默认关闭；支持已有 CryoDyna 优化结果导出；24,000 步不纳入默认验收 |

### 投影、匹配与优化

- 结构坐标单位为 Å。以行向量约定计算 `camera = xyz @ rotation.T`，在前两列加上 `shift_xy_px × pixel_size_A`。投影像素坐标为 `camera[:, :2] / pixel_size_A + 31.5`。
- 用双线性权重把每个 Cα 分配到相邻四像素，忽略越界贡献。保持 float32 栅格，先做 σ=1.0 模糊，再做 σ=1.2 和 8.0 的高斯差分、半径 25 的超高斯窗加权、去均值及 L2 归一化。理论投影不做实验影像的灰度取反。
- 归一化影像 $T$ 与投影 $P$ 的相关分数为 $CC=\sum_{x,y}T(x,y)P(x,y)$。每个模板先保留最高分方向，再从不同模板中取前三名。Powell 最小化负 CC。
- CryoSTAR 固定位姿，按原实现联合计算相关损失、几何约束和 KL 正则。保留原 β 调度、free bits=3、KL 除以 4096 及末步后验均值读出。CC 衡量影像拟合，不单独作为结构真实性证明。

## 3. 目标模块与数据接口

拟在 `src/analysis/` 中按职责拆分。公共函数显式接收数组、参数和路径，避免依赖 Notebook 的执行顺序。

| 模块 | 计划接口与职责 |
|---|---|
| `io.py` | `read_targets`、`read_library`、`read_starts`，读取并校验输入 |
| `projection.py` | `project`、`reproject`、`make_bank`，NumPy 投影与投影库 |
| `matching.py` | `shortlist`、`refine`、`Fit`，筛选及位姿优化 |
| `cryostar/` | `model.py`、`projector.py`、`losses.py`、`training.py`，上游模型、可微投影、损失和分组训练 |
| `controls.py` | `rigid_control`，隔离固定构象对照 |
| `alignment.py`、`trajectory.py` | `align_to_reference`、`write_trajectory`、`read_trajectory`，坐标对齐及 PDB 读写 |
| `validation.py` | 复算 CC、检查坐标误差、生成逐帧对照图 |
| `pipeline.py` | `run_analysis(config, targets_path=None)`，返回按方法命名的已验证 PDB 路径映射 |

**数据约定**

- 默认输入为 `data/processed/np5.npz` 和 `data/raw/demo/md_ca_library.pdb`。完整流程按原始帧号配对。候选库数组下标 $k$ 对应 MODEL $k+1$ 和 MD 帧 $16k$。
- 匹配表保留 `frame_ids`、`candidate_ids`、`pdb_model_ids`、`rotations`、`shifts_xy_px`、`cc`、`pixel_size_A`、`targets_sha256`、`library_sha256`。旋转形状为 (150, 3, 3)，平移为 (150, 2) 像素。新增匹配参数签名。
- 优化 NPZ 保留原始帧号与模型编号，`coords_A`、`frame0_reference_A`、链、残基编号、插入码、残基名、位姿、像素尺度、`cc_before`、`cc_step0`、`cc_after`、`settings`、`run_key` 和库哈希。外部优化结果使用原第 10 节规定的最小字段集。
- PDB 每帧一组 MODEL / ENDMDL。REMARK 950 保存原始帧号、优化 CC 和恢复成像坐标的变换。03 使用原始帧号，不将 MODEL 序号当作时间。
- `projection_check.npz` 保存 `frame_ids`、`cc_optimized`、`cc_from_pdb`、`delta_cc`、`max_camera_error_A`、`gray_limits` 和 `residual_limit`。

## 4. 分步骤实施计划

### Step 0 — 冻结基准

- [ ] 记录原始 Notebook 的 Git 版本、哈希、内嵌源码元数据和实际运行参数。
- [ ] 记录 01 两份输入、候选库、旧匹配、优化 NPZ、轨迹 PDB 和投影检查结果的路径、SHA-256、字段与形状。
- [ ] 单独保存归档设备、依赖、帧号、模板分布及 CC 摘要，建立隔离的重算目录。

**验收**　能从清单定位完整归档。原始输入和新 01 的 targets 字节哈希分别记录，归档文件保持不变。

### Step 1 — 读取影像与结构库

- [ ] 抽离 NPZ 读取，禁用 pickle，检查帧号、形状、有限值、零均值和单位范数。
- [ ] 按 MODEL 解析 Cα，检查每个模型残基顺序、链和插入码，逐模型去中心。
- [ ] 测试重复模型、异常坐标、缺帧、重复帧及错误尺寸。

**验收**　完整 NP5 模式只接受 0–149 帧，32 个模型均有相同顺序的 414 个 Cα，编号映射正确。

### Step 2 — NumPy 理论投影

- [ ] 抽离双线性投点、位姿变换、模糊及归一化，参数显式传递。
- [ ] 核对 01 的公共函数是否改变 float32 中间精度。仅在数值验证通过后复用，保留原运算顺序。
- [ ] 覆盖小数平移、边界、已知旋转和零范数异常。

**验收**　相同环境固定输入下，逐阶段对照原公式，记录最大像素误差并验证 CC 误差不超过 1e-8。

### Step 3 — 共用观察方向与投影库

- [ ] 以种子 43 生成共用的 384 个旋转矩阵，检查正交性及行列式。
- [ ] 按模板和方向原顺序生成 float32 投影库，记录内存占用。

**验收**　形状为 (32, 384, 4096)，同环境重复生成结果一致，抽样与原 Notebook 对照通过。

### Step 4 — 候选筛选与 Powell 位姿优化

- [ ] 按模板保留最高分方向，保持原排序和并列分数处理。
- [ ] 对前三个候选分别细调。旋转向量各维范围 ±0.5，平移各维 ±5 像素，maxfev=100，xtol=0.01，ftol=0.001。
- [ ] 回读第 0 帧前三名，绘制实验与理论投影，记录模板、旋转、平移和 CC。

**验收**　固定归档输入应复现第 0 帧 MD 208。新输入出现排名差异时记录分数与原因，禁止直接写死模板。

### Step 5 — 全量匹配与缓存

- [ ] 计算并保存 150 帧的获胜位姿，临时写入后回读，复算每帧 CC。
- [ ] 缓存签名覆盖实际 targets、帧序、候选库、尺度、投影和匹配参数。签名不符则重算。
- [ ] 旧匹配文件缺少 `targets_sha256`，仅允许显式归档验证，核对库、帧号、MD 映射、位姿及全部 CC，禁止静默作为新缓存。

**验收**　旋转正交及行列式误差 ≤1e-5，像素尺度误差 ≤1e-10，重投影 CC 绝对误差 ≤1e-8。验证无缓存重算、有效复用和失效重算。

### Step 6 — 抽离 CryoSTAR 上游实现

- [ ] 从 Notebook 的 `cryostar_source` 保留上游 URL、版本、源码路径、校验值、版权、Apache 2.0 许可全文和适配说明。
- [ ] 拆分原生 VAE、E3 坐标变形与损失，区分[上游源码](https://github.com/bytedance/cryostar)和 NP5 适配代码。
- [ ] 对照原模块的参数名、形状、初始化及固定权重前向输出。

**验收**　重构前后可加载同一组参数，固定输入前向结果通过比较，来源记录可独立审查。

### Step 7 — 可微投影与损失

- [ ] 抽离 NP5Projector，保留反射边界、卷积矩阵、窗口及归一化。
- [ ] 抽离键长、局部几何、碰撞及相关损失和 KL 正则。
- [ ] 测试有限梯度、设备与批量维度，对照 NumPy 投影器的逐帧分数。

**验收**　全部起点 CC 绝对误差 ≤1e-5；非退化测试样本的反向梯度有限且非零。

### Step 8 — 分组训练与中断恢复

- [ ] 按 MODEL 分组，保留种子、优化器、批次、步数、线程上限和禁用 TF32 的策略。
- [ ] 每组保存帧号、坐标、初末 CC 和运行签名。校验输入、参数、设备、版本与分组内容后才复用。
- [ ] 按原帧序合并，独立用 NumPy 复算末步分数，写入并回读优化 NPZ。

**验收**　默认每模板 20 步。150 帧坐标均有限，形状为 (150, 414, 3)，起点与末步 CC 复算误差均 ≤1e-5。中断重启只重算缺失或失效组。

### Step 9 — 可选固定构象对照

- [ ] 抽离原 Notebook 的已知姿态模拟实验，使用独立输出目录和缓存标识。
- [ ] 记录模拟真值、回收运动误差及 `rigid_motion_error.npz`。

**验收**　关闭时无对照计算，开启时结果可回读，主实验归档不被覆盖。

### Step 10 — 结构对齐及轨迹导出

- [ ] 以第 0 帧匹配起点的 X 链 104–176 为 RRM1 参考，对每帧整分子应用同一个刚体变换。
- [ ] 支持从已有优化 NPZ 单独导出。两种方法并存时共用 CryoSTAR 参考，单方法使用自身参考。歧义输入要求明确指定。
- [ ] 写入各方法独立目录的多模型 PDB，记录对齐后恢复成像坐标所需的旋转与 Å 平移。

**验收**　150 个完整模型，残基标识和帧序保持一致，变换可逆，03 可直接读取。

### Step 11 — PDB 回读及投影审计

- [ ] 独立解析输出 PDB，恢复成像坐标，检查方法、尺度、残基及 CC。
- [ ] 使用整条轨迹统一灰度和残差范围，生成 150 张实验、投影、差值三联图。红色代表实验较强，蓝色代表投影较强。
- [ ] 保存逐帧误差表，所有检查通过后再发布结果目录。

**验收**　记录的 CC 与优化输入差 ≤1e-12，原坐标复算差 ≤1e-5，PDB 回读差 ≤1e-4，最大成像坐标误差 ≤`sqrt(3) × 0.0005 + 1e-7` Å。上述比较均用绝对容差。

### Step 12 — 配置与命令行

- [ ] 新增独立分析配置，集中管理候选库、输入、尺度、匹配、训练、缓存、对照及导出参数。
- [ ] 设置 `analysis.mode` 为 `full` 或 `export_only`。默认 full，设备 auto，刚性对照关闭，CryoDyna 仅在明确提供已有结果时导出。
- [ ] 日志打印实际设备、缓存命中、模板组进度、CC 摘要、PDB 与审计文件位置。

**验收**　完整分析与仅导出均可独立运行。仅导出跳过训练；失败返回非零退出码，保留上一次有效结果。

### Step 13 — 精简 Notebook

- [ ] 保留方法说明、配置、首帧匹配检查、训练摘要、可选对照及回读展示。
- [ ] 删除重复实现和个人路径，保留上游引用及许可索引。

**验收**　全新内核从头运行成功。相同输入、设备及参数下，命令行与 Notebook 的输出按第 5 节标准比较。

### Step 14 — 自动化测试及全量回归

- [ ] 编写合成数据单元测试、临时目录集成测试及只读归档回归测试。
- [ ] 从空缓存完整执行一次 150 帧，再验证复用、参数变化及损坏缓存场景。
- [ ] 单独验证归档导出和可选对照路径，记录各阶段耗时及数值差异。

**验收**　下列各类测试有独立结果，外部数据缺失时不得将跳过计为正式通过。

### Step 15 — 独立环境与开发日志

- [ ] 在独立环境核对依赖、设备、种子、输入哈希及许可证材料。
- [ ] 用完整 NP5 验证命令，写入实测日志和交付清单。

**验收**　可从 01 产物和候选库生成已通过回读的轨迹，无需手工编辑 Notebook。

## 5. 回归策略与最终验收

- [ ] **归档回读**　用 `DYNACHRON_ANALYSIS_REFERENCE_DIR` 指向只读参考目录；检查原始配对、帧号、模板、旋转、位移、残基、坐标和 CC。原始与新 01 的 targets 哈希不同，分别建档。
- [ ] **同环境重算**　用相同输入运行原实现和抽离实现；比对获胜模板、每帧位姿、坐标、CC 和误差摘要，应用 Step 5、7、8、11 的绝对容差。未解释的模板或位姿差异保留为待查项。
- [ ] **跨设备比较**　CPU 默认验收包括完整 20 步训练及独立重投影。逐帧报告相对 CUDA 归档的坐标差异和 CC 分布，区分设备差异与同设备回归。CUDA 重跑可选，不强制不同设备逐字节一致。
- [ ] **交付检查**　确认 150 个 PDB 模型、150 张投影图、审计 NPZ 和 03 读取均通过，旧归档无写入。

建议按 Step 分批提交，顺序为 `test: freeze NP5 reference`、`refactor: extract matching`、`refactor: isolate CryoSTAR`、`feat: export verified trajectories`、`test: validate analysis pipeline`。提交前分别检查差异，不自动提交。

## 6. 统一入口与交付约定

以下是计划新增的调用方式。现有 `demo.yaml` 继续只运行 01。

| 从项目根目录执行 | 预期行为 |
|---|---|
| `python main.py --config configs/demo.yaml` | 01 预处理，生成 `data/processed/np5.npz` |
| `python main.py --config configs/analysis.yaml` | 02 读取已有 NPZ 和候选库，重建并验证轨迹 |
| `python main.py --config configs/figures.yaml` | 03 读取已有轨迹，输出逐帧图与组合图 |
| `python main.py --config configs/pipeline.yaml` | 依次执行 01、02、03，任一步失败即停止并返回非零退出码 |

各 YAML 独立可加载。按 `preprocessing`、`analysis`、`figures` 配置段选择阶段，路径以项目根目录为基准。完整流程将 01 实际返回的 NPZ 路径传给 02，再将 02 本次验证通过的 CryoSTAR PDB 路径直接传给 03。不得从历史输出中猜测最新文件。

```text
data/processed/np5.npz
outputs/
├── preprocessing_preview.png
├── analysis/
│   ├── frame_matches.npz
│   ├── cryostar/<run_id>/
│   │   ├── model_<id>.npz
│   │   └── cryostar_refined.npz
│   └── trajectories/<trajectory_id>/
│       ├── cryostar_trajectory.pdb
│       ├── projection_check.npz
│       └── projections/cryostar_frame_00000.png … cryostar_frame_00149.png
├── frames/frame_0.png … frame_149.png
└── figures/trajectory.png
```

每完成一个 Step，在对应小节记录日期、命令、环境、输入、实测结果和未解决问题。仅勾选已验证的事项。原始数据及归档只读，临时测试与正式输出分离。未经用户单独批准，不修改 README。
