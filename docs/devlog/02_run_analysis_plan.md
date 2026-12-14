# DynaChron Pipeline 重构计划 — Phase 02：三维轨迹重建

**状态**　02 的 Step 0–15 已验收，Step 15 完成 2/2 项，第 5 节回归检查完成 4/4 项。旧归档与当前重算的位姿差异见 Step 5。本次未执行 03。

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

- [x] 记录原始 Notebook 的 Git 版本、哈希、内嵌源码元数据和实际运行参数。
- [x] 记录 01 两份输入、候选库、旧匹配、优化 NPZ、轨迹 PDB 和投影检查结果的路径、SHA-256、字段与形状。
- [x] 单独保存归档设备、依赖、帧号、模板分布及 CC 摘要，建立隔离的重算目录。

**验收**　能从清单定位完整归档。原始输入和新 01 的 targets 字节哈希分别记录，归档文件保持不变。

#### Step 0 检查结果（2026-12-14）

**通过。** 以下为本次只读盘点的归档基准。未执行匹配、训练或重新投影。已有空目录 `outputs/analysis/recompute/` 与归档分离，留给后续重算。所有记录均保存在本节。

##### A. 版本与文件指纹

02 最近修改提交 `42e5b360d3891ba9a3d8ca893dede8fcdb80eb5f`，Git blob `c200aa4e73b9ad5bfe300b303d9d9dd20e08072e`，工作区 Notebook 与 HEAD 一致。以下相对路径从项目根目录解析，外部路径只用于定位本机原始归档。

| 对象 | 文件路径 | SHA-256（原始文件字节） |
|---|---|---|
| 原始 Notebook | `notebooks/02_run_analysis.ipynb` | `cfdf77b95a7a32d33dc0006fed3f3109f6b089e1c1da601c89febd1b9c8c1bf8` |
| 原始 01 | `D:/Data-DynaChron/np5.npz` | `756cc32d5782c41057669c60ca6f059cb207d144a32c0ab3e76f7460b33be9c5` |
| 重构后 01 | `data/processed/np5.npz` | `45e59ca78c0378a381194310582bd6a9d23be2e196e012f4b4c96642c2327add` |
| 候选库 | `D:/Data-DynaChron/md_ca_library.pdb` | `76e2c378f0c5569d779fe7a2b549273b3ba886c5600475edd65896b4f87ba6f2` |
| 旧匹配表 | `D:/Data-DynaChron/results/frame_matches.npz` | `121c4f7ac86fdee36f88e7dc54e9843c12e274b581183e06119550ca6754d786` |
| 优化结果 | `D:/Data-DynaChron/results/cryostar/NP5_s20_dacb845c49/cryostar_refined.npz` | `61310eb06ac60d1df7c9a6406b3b4d32deca28d86f2cb13a0d55eaf290a0033f` |
| 对齐轨迹 | `D:/Data-DynaChron/results/trajectories/cryostar_2cceb4838820/cryostar_trajectory.pdb` | `eeaec26e94e81cd48687ff6b2115ced384e2f15ad583254b62843337c8ba0b2b` |
| 投影检查 | `D:/Data-DynaChron/results/trajectories/cryostar_2cceb4838820/projection_check.npz` | `488f0ddb70e840668e9143315c2c6d138bb59eeee70ef5263dbac65856efda97` |
| 首帧检查图 | `D:/Data-DynaChron/results/frame_00000_top2.png` | `cace92de6a9df90aae086a31b460d0ab9fcdd86654c580397d474e82c35ba155` |

**独立的 targets 指纹**　对原帧序的 float64 数组取 C 连续字节，不含 NPZ 封装及目录字段。

| 输入 | SHA-256 |
|---|---|
| 原始 01 | `2df5fb69379c3965888970ba53cd784f0f3e6e45adf0c65f723b9ce2d617311a` |
| 重构后 01 | `688eff9f4e60ebc76e450b3f927e07a8be0488042e8cc8c4584e7528fa73d606` |

两份输入的质心和裁剪值逐元素相等，targets 最大绝对差为 2.7755575615628914e-17。旧匹配表没有 `targets_sha256`，无法据此确认其影像字节来源。两份指纹不得互换。匹配表和优化 NPZ 中的 `library_sha256` 均与候选库实测值一致。

##### B. 文件结构与完整性

五份主 NPZ 均以 `allow_pickle=False` 加载，`frame_ids` 均按 0–149 排列，浮点字段全部有限。以下记法为 `字段名(形状):类型`，空括号表示标量。

- **原始 01**　`frame_ids(150,):int64`、`centers_xy(150, 2):float64`、`raw(150, 64, 64):float64`、`targets(150, 64, 64):float64`、`image_dir():<U60`、`image_names(150,):<U9`、`mask_dir():<U62`、`mask_names(150,):<U9`
- **重构后 01**　`frame_ids(150,):int64`、`centers_xy(150, 2):float64`、`raw(150, 64, 64):float64`、`targets(150, 64, 64):float64`、`image_dir():<U20`、`image_names(150,):<U9`、`mask_dir():<U19`、`mask_names(150,):<U9`
- **旧匹配表**　`frame_ids(150,):int64`、`candidate_ids(150,):int64`、`pdb_model_ids(150,):int64`、`rotations(150, 3, 3):float64`、`shifts_xy_px(150, 2):float64`、`cc(150,):float64`、`pixel_size_A():float64`、`library_sha256():<U64`
- **优化结果**　`frame_ids(150,):int64`、`coords_A(150, 414, 3):float32`、`cc_before(150,):float64`、`cc_step0(150,):float64`、`cc_after(150,):float64`、`candidate_ids(150,):int64`、`pdb_model_ids(150,):int64`、`rotations(150, 3, 3):float64`、`shifts_xy_px(150, 2):float64`、`pixel_size_A():float64`、`frame0_reference_A(414, 3):float64`、`chain_ids(414,):<U1`、`residue_ids(414,):int64`、`residue_names(414,):<U3`、`insertion_codes(414,):<U1`、`coordinate_system():<U50`、`settings():<U276`、`run_key():<U64`、`library_sha256():<U64`
- **投影检查**　`frame_ids(150,):int64`、`cc_optimized(150,):float64`、`cc_from_pdb(150,):float64`、`delta_cc(150,):float64`、`max_camera_error_A(150,):float64`、`gray_limits(2,):float64`、`residual_limit():float64`
- **候选 PDB**　32 个连续编号 MODEL，32 条 ENDMDL，每个模型 414 个 Cα。
- **轨迹 PDB**　150 个连续编号 MODEL，150 条 ENDMDL，每个模型 414 个 Cα。REMARK 950 的 FRAME_ID 按 0–149 排列。CC_AFTER 与优化结果最大绝对差为 4.9960e-16。

同组文件按文件名升序排列，将每个文件的 SHA-256 二进制摘要依次拼接后再计算 SHA-256。以下相对路径以 `D:/Data-DynaChron/results/` 为基准。

| 文件组 | 数量 | 组 SHA-256 |
|---|---:|---|
| `cryostar/NP5_s20_dacb845c49/model_*.npz` | 25 | `e287923fc75c3a363dc471d4be251422152a2dde4d994f764accb6dbd91bba63` |
| `trajectories/cryostar_2cceb4838820/projections/cryostar_frame_*.png` | 150 | `b2490a8dd8080de824b03cf5c1ec7bc87b3aad1c759f1575bc8446a28dd4671f` |

分组文件包含 `frame_ids`、`run_key`、`coords_A`、`cc_step0`、`cc_final`。逐组核对帧号、运行签名及坐标，均与汇总文件对应。投影图编号 00000–00149，全部通过 Pillow 文件校验，首张为 1620 × 579，300 DPI。

##### C. 运行参数与依赖来源

- **Notebook 配置**　像素尺度 2.7090114 Å/像素，384 个方向，种子 43，Top 3，Powell 细调参数见 Step 4。`REUSE_MATCHES=True`，保存的输出显示已找到旧匹配表。上述匹配参数是 Notebook 设置，旧表未保存完整参数，不能反推首次生成时的所有设置。
- **归档优化设置**　`NP5-star-v1`，标签 NP5，CryoSTAR atom VAE/E3，固定姿态，每模板 20 步，batch 32，种子 1，学习率 1e-4，末步后验均值读出。Notebook 使用 AdamW，β 为 `0.5 × min(step / 10000, 1)`，刚性对照关闭。`run_key` 为 `dacb845c49831bff527d401ee3eb75d04a53abc969adecaace0cfdcfd0c7cd61`。
- **环境边界**　归档 settings 记录 CUDA、PyTorch 2.6.0+cu124。Notebook 元数据记录 Python 3.11.18。未据此推断原训练的 GPU 型号或其他依赖版本。本次盘点使用 Python 3.10.22、NumPy 2.2.6、SciPy 1.15.2、Matplotlib 3.10.9、Pillow 12.3.0、PyTorch 2.14.1（CPU 环境）。

##### D. 模板分布与 CC 摘要

匹配表和优化结果的模板编号、MD 编号、旋转、平移及起始 CC 逐元素相等。全部符合 `MD = 16 × (MODEL − 1)`。第 0 帧是 MODEL 14、MD 208。下表按 MODEL 1–32 列出帧数，25 个非空组共 150 帧。

| MODEL 范围 | 按编号升序的帧数 |
|---|---|
| 01–08 | 16、2、5、12、8、1、2、0 |
| 09–16 | 0、0、22、6、0、3、2、2 |
| 17–24 | 0、2、0、1、2、0、4、1 |
| 25–32 | 7、10、2、4、1、12、17、6 |

| 归档 CC | 第 0 帧 | 最小值 | 中位数 | 最大值 | 均值 |
|---|---:|---:|---:|---:|---:|
| 匹配 / 优化前 | 0.507673623 | 0.308526134 | 0.479632583 | 0.623793596 | 0.484221607 |
| 优化后 | 0.509456341 | 0.310673203 | 0.481462549 | 0.624660498 | 0.485748790 |
| PDB 回读 | 0.509457674 | 0.310673044 | 0.481462016 | 0.624659879 | 0.485748806 |

归档中 150 帧的 `cc_after` 均高于 `cc_before`。`cc_step0` 与匹配 CC 最大绝对差为 1.05618e-7，`cc_after` 与审计表 `cc_optimized` 完全一致。审计表记录的最大绝对 ΔCC 为 2.50439e-6，最大成像坐标误差为 0.0008471331 Å。上述数值来自归档统计，后续独立复算仍按 Step 11 验收。

##### E. 内嵌 CryoSTAR 来源

Notebook 的 `metadata.cryostar_source` 声明[上游项目](https://github.com/bytedance/cryostar)版本 0.1.0，Copyright 2023 Bytedance Inc.，Apache-2.0。元数据说明选定的上游定义按原文嵌入，NP5 观测模型、固定姿态初始化、本地训练、验证与输出属于适配部分。以 UTF-8 编码计算许可全文与第 18 个单元（索引 17，拼接 source）的哈希。

| 对象 | SHA-256 |
|---|---|
| 许可全文（实测） | `a392cc71e1e691ebf74d8312e5cf11b87a5d71464218798101bb5dc827c4c51e` |
| 内嵌定义单元（实测） | `7715f1cdbfb8f2f60b49f14a6ef5b03f68682ece4c2430c1bf1b2c59db876424` |
| `cryostar/gmm/deformer.py` | `1fc2af5e76e886e760913431ef4587460c91ca60c13ea91f027ee07952070415` |
| `cryostar/utils/losses.py` | `9580ea1341b9f851d97a23e5905c8fe6b8abe18164d65ac87a0036c6ca3d778e` |
| `cryostar/utils/misc.py` | `b5b7a54c097cbe8baf6bc76065d1335a7c730fa622800bb7da2b6bd00414f4d6` |
| `cryostar/utils/ml_modules.py` | `f3b448f431d48889e7747a53cfa99603576c1e2b75c01f4dbb760cb92d771b2f` |
| `projects/star/miscs.py` | `d6a7c39003d7f69d02dd8edcc26e6e52282ceec9ef7ddb339dab73bb5b966e27` |

最后五项直接摘自 `selected_source_sha256`，本步骤未联网校验上游文件。

### Step 1 — 读取影像与结构库

- [x] 抽离 NPZ 读取，禁用 pickle，检查帧号、形状、有限值、零均值和单位范数。
- [x] 按 MODEL 解析 Cα，检查每个模型残基顺序、链和插入码，逐模型去中心。
- [x] 测试重复模型、异常坐标、缺帧、重复帧及错误尺寸。

**验收**　完整 NP5 模式只接受 0–149 帧，32 个模型均有相同顺序的 414 个 Cα，编号映射正确。

#### Step 1 检查结果（2026-12-14）

**通过。** 在 `src/analysis/io.py` 中实现 `read_targets()` 和 `read_library()`。从原 Notebook 单独提取两个读取函数作为对照，分别读取 Step 0 的两份 NPZ 和外部只读候选库，未调用投影器。两份 targets 的字节哈希及 PDB 文件哈希均与 Step 0 记录一致。

| 检查项 | 实测结果 |
|---|---|
| 影像读取 | 两份输入各 150 帧，帧号 0–149，形状 (150, 64, 64)，float64。各自与原函数读取同一文件的结果逐元素相等。 |
| 归一化 | 两份输入的单帧均值最大绝对值均为 7.59 × 10⁻¹⁹，L2 范数与 1 的最大绝对差均为 1.33 × 10⁻¹⁵。 |
| 模型与残基 | 按 MODEL 1–32 排序，坐标形状 (32, 414, 3)，X 链 414 个 Cα。保留 PDB 第 18–27 列的定宽残基标识，坐标及标识均与原函数逐元素相等。 |
| 去中心 | 每个模型分别减去自身 Cα 坐标均值，去中心后各轴均值最大绝对值为 1.59 × 10⁻¹⁴ Å。 |
| 编号映射 | 旧匹配表 150 条记录均符合 `MD_FRAME_IDS[MODEL - 1]`，第 0 帧为 MODEL 14、MD 208。 |

默认完整模式先按帧号同步排序，再要求恰好覆盖 0–149。仅显式使用 `full_np5=False` 时允许子集，仍须包含第 0 帧。均值和 L2 范数检查分别采用 1e-7 和 1e-6 的绝对容差，均设 `rtol=0`。

`tests/test_analysis_io.py` 新增 28 项测试，覆盖帧与影像配对、错误尺寸、缺失或重复编号、对象数组、非有限值、归一化偏差、模型边界、残基顺序、链和插入码等。使用独立环境及 Step 0 的原始 NP5 基准运行全套 pytest，103 项通过、无跳过，另有 1 条 AnyIO 插件兼容性警告。

### Step 2 — NumPy 理论投影

- [x] 抽离双线性投点、位姿变换、模糊及归一化，参数显式传递。
- [x] 核对 01 的公共函数是否改变 float32 中间精度。仅在数值验证通过后复用，保留原运算顺序。
- [x] 覆盖小数平移、边界、已知旋转和零范数异常。

**验收**　相同环境固定输入下，逐阶段对照原公式，记录最大像素误差并验证 CC 误差不超过 1e-8。

#### Step 2 检查结果（2026-12-14）

**通过。** 在 `src/analysis/projection.py` 实现 `project()` 和 `reproject()`。显式传入 Å/像素，先按行向量旋转，再将像素平移转换为 Å 加到相机 x、y 坐标。投点时仅丢弃越界邻点的贡献，不重新分配权重。全部点落在视野外导致零范数时抛出 `ValueError`。

使用 Step 0 候选库与旧匹配表中的 150 组位姿，尺度 2.7090114 Å/像素，在同一环境与 02 原函数逐帧比较。仅使用已有位姿，未生成观察方向或投影库。

| 对照项 | 最大绝对误差 |
|---|---:|
| 双线性投点栅格、σ=1.0 模糊结果 | 各为 0 |
| DoG 加窗结果、归一化投影 | 各为 0 |
| 新旧函数使用原始影像复算的 CC | 0 |
| 原始 01 影像复算 CC 与旧匹配表 | 1.11022302e-16 |
| 重构后 01 影像复算 CC 与旧匹配表 | 1.66533454e-16 |

**精度选择。** 对照试验中直接调用 01 的 `apply_dog_filter()` 会在滤波前转为 float64，相对原公式的最大像素差为 1.40424253e-8，最大 CC 差为 3.27658434e-9。为保持逐像素一致，02 沿用 float32 栅格、模糊及高斯差分，乘以 float64 窗口后归一化。复用 01 的 `make_super_gaussian_window()` 和 `normalize_target()`。

`tests/test_analysis_projection.py` 新增 15 项测试，覆盖双线性累加、边界裁切、已知旋转与小数平移、不同精度输入、参数传递、非法位姿和零范数。设置原始 NP5 参考路径后运行全套 pytest，118 项通过、无跳过，另有 1 条 AnyIO 插件兼容性警告。

### Step 3 — 共用观察方向与投影库

- [x] 以种子 43 生成共用的 384 个旋转矩阵，检查正交性及行列式。
- [x] 按模板和方向原顺序生成 float32 投影库，记录内存占用。

**验收**　形状为 (32, 384, 4096)，同环境重复生成结果一致，抽样与原 Notebook 对照通过。

#### Step 3 检查结果（2026-12-14）

**通过。** 在 `src/analysis/projection.py` 中实现 `make_views(n_views=384, seed=43)` 和 `make_bank(models, views, pixel_a, **projection_options)`。所有模板共用同一组方向，先按 MODEL 编号、再按方向序号排列，每张 64 × 64 投影按行展平。

核对 Step 0 候选库 SHA-256 后，使用 Python 3.10.22、NumPy 2.2.6、SciPy 1.15.2 和 2.7090114 Å/像素进行两次独立生成。仅在内存中验证，未写入投影库文件。

| 检查项 | 实测结果 |
|---|---|
| 观察方向 | (384, 3, 3)，与原 `Rotation.random(384, random_state=43)` 的矩阵及顺序逐元素相等 |
| 正交性及行列式 | 旋转矩阵乘其转置与单位阵的最大元素偏差为 1.11 × 10⁻¹⁵，行列式与 1 的最大绝对差为 1.33 × 10⁻¹⁵ |
| 投影库 | (32, 384, 4096)，float32，共 12,288 张投影。单份数组 201,326,592 字节（192 MiB，不含临时数组） |
| 重复生成 | 两次全库逐元素相等，构建耗时约 5.30 秒和 5.27 秒 |
| 原 Notebook 抽样 | 32 个模板各取方向下标 0、1、95、191、192、287、382、383，原始 `project` 和 `make_bank` 生成的 256 张投影与新库最大像素差为 0 |
| 归一化 | 全部投影的均值最大绝对值为 2.73 × 10⁻¹¹，L2 范数与 1 的最大绝对差为 8.44 × 10⁻⁹ |

数组按 C 顺序取原始字节计算 SHA-256，便于同环境复核。

- 观察方向：`842a79759bc48508e3e24523d64e4f716f803c120f9a96e0fad16cd79ff1aa27`
- 两次完整投影库：`fd557c6fb52814701c786b5bfa3d3ab5b86b2267bc8c84c5f5ae7b01ff988e3e`

`tests/test_analysis_projection.py` 新增 11 项测试，覆盖方向序列、正交性、行列式、非法参数、空输入、模板与方向顺序、参数传递及重复生成。设置原始 NP5 参考路径后全套 pytest 共 129 项通过、无跳过，另有 1 条 AnyIO 插件兼容性警告。

### Step 4 — 候选筛选与 Powell 位姿优化

- [x] 按模板保留最高分方向，保持原排序和并列分数处理。
- [x] 对前三个候选分别细调。旋转向量各维范围 ±0.5，平移各维 ±5 像素，maxfev=100，xtol=0.01，ftol=0.001。
- [x] 回读第 0 帧前三名，绘制实验与理论投影，记录模板、旋转、平移和 CC。

**验收**　固定归档输入应复现第 0 帧 MD 208。新输入出现排名差异时记录分数与原因，禁止直接写死模板。

#### Step 4 检查结果（2026-12-14）

**通过。** 在 `src/analysis/matching.py` 抽离 `shortlist()`、`Fit` 和 `refine()`。方向并列时 `argmax` 取第一个；模板按原 `np.argsort` 取末三项并逆序。Powell 从五个零参数出发，旋转增量左乘初始方向，平移沿相机 x、y 轴。沿用上述边界及停止参数，达到函数评估上限时保留原算法返回的有限结果。最终按 CC 稳定降序排列。

使用 Step 3 同哈希投影库及 2.7090114 Å/像素，仅对原始和重构后的 01 输入各处理第 0 帧。两份输入初筛顺序均为 MD 208、224、48。细调后前两名通过原 Notebook 的 `check_frame_zero()`；两份输入的前三名、旋转、平移和 CC 均与原函数在相同环境下重算的结果逐元素相等。

| 细调排名 | PDB MODEL | MD 帧 | 初始方向下标（从 0 起） | x 平移（px） | y 平移（px） | CC |
|---|---|---|---|---:|---:|---:|
| 1 | 14 | 208 | 179 | 0.07369858972659242 | -0.711577877892966 | 0.5076736234715699 |
| 2 | 4 | 48 | 172 | -0.36440509777112196 | -0.3622422772673225 | 0.50333733461525 |
| 3 | 15 | 224 | 352 | -0.20600588813973203 | 1.2794666846060085 | 0.4974700150934625 |

以下为各候选的最终旋转矩阵 R，按行记录，坐标变换为 `model @ R.T` 后再平移。

```text
MD 208
[-0.216531426613875,-0.8469631670837571,0.4855589921853079]
[-0.28281848632921813,0.5304505683489941,0.799146981680266]
[-0.9344131019410046,0.035715376824010804,-0.3543960592039773]

MD 48
[-0.32156168289531206,-0.7118651447099898,0.6243765689394182]
[-0.33994131138748046,0.7022284901290328,0.6255517983854406]
[-0.8837635367595196,-0.011097900617870242,-0.46780214588667823]

MD 224
[0.4337764320509714,0.8659583794720134,0.24890578944519118]
[0.500344840437319,-0.001765777029393266,-0.8658244179273513]
[-0.7493283977301828,0.5001129542950145,-0.4340437596618917]
```

旧匹配表仅保留获胜模板。首帧获胜者为 MODEL 14、MD 208，与旧表 CC 差为 0，旋转元素最大绝对差为 2.57 × 10⁻¹⁴，平移最大绝对差为 1.68 × 10⁻¹⁴ px。三组位姿均独立重新投影，CC 绝对误差通过 1e-8 检查。

`src/visualization.py` 的 `plot_frame_zero()` 以统一灰度范围绘制实验影像与三张理论投影。检查图位于 `outputs/analysis/recompute/frame_00000_top3.png`，原归档前两名检查图保持不变。未运行其余 149 帧的匹配或写入匹配缓存。

`tests/test_analysis_matching.py` 新增 8 项测试，覆盖并列排序、无效输入、Powell 参数、旋转组合、实际优化及绘图复算。设置原始 NP5 参考路径后，全套 pytest 137 项通过、无跳过，另有 1 条 AnyIO 插件兼容性警告。

### Step 5 — 全量匹配与缓存

- [x] 计算并保存 150 帧的获胜位姿，临时写入后回读，复算每帧 CC。
- [x] 缓存签名覆盖实际 targets、帧序、候选库、尺度、投影和匹配参数。签名不符则重算。
- [x] 旧匹配文件缺少 `targets_sha256`，仅允许显式归档验证，核对库、帧号、MD 映射、位姿及全部 CC，禁止静默作为新缓存。

**验收**　旋转正交及行列式误差 ≤1e-5，像素尺度误差 ≤1e-10，重投影 CC 绝对误差 ≤1e-8。验证无缓存重算、有效复用和失效重算。

#### Step 5 检查结果（2026-12-14）

**通过。** `src/analysis/matching.py` 的 `run_matching(targets_path, library_path, output_path)` 按原 Notebook 的第 0 帧与其余 149 帧两批筛选，逐帧细调并选取最高 CC。以重构后 01 影像及 Step 0 原始候选库为输入，生成 `outputs/analysis/recompute/frame_matches.npz`。在目标目录内临时写入，调用 `src/analysis/io.py` 的 `read_starts()` 逐帧重投影，验证通过后替换目标文件。

| 检查项 | 实测结果 |
|---|---|
| 无缓存运行 | 27.15 秒，帧号 0–149，第 0 帧 MD 208，CC 0.5076736235，全段 CC 中位数 0.4796325838 |
| 位姿与尺度 | 旋转正交最大误差 9.99 × 10⁻¹⁶，行列式最大偏差 1.33 × 10⁻¹⁵，像素尺度 2.7090114 Å/像素，偏差 0 |
| 回读复算 | 新表 150 帧 CC 最大绝对误差 0。旧表显式使用 `verify_legacy=True` 配合原始 01 验证，全部通过 1e-8 检查 |
| 有效缓存 | 0.14 秒，逐项一致，文件修改时间未变 |
| 失效重算 | 在临时目录改写签名，触发完整重算；返回的帧号、模板、位姿及 CC 与首次运行完全一致 |

签名包含协议版本、实际 targets 哈希、排序后的帧号、候选库哈希、尺度、投影参数、观察方向数、随机种子、候选数和 Powell 参数。旧表缺少签名和 targets 哈希，禁止自动复用或覆盖。新表在原八字段基础上增加 `targets_sha256` 和 `signature`。

- 缓存签名：`1a7a53da0049868e00cc220c253dd8fbb32de45acd9dcc03e8e2b9fad877524a`
- 文件 SHA-256：`cdaad0b16501e466e89f1461693b22e8b1a51946e3754735005e078c184271a3`

**同环境对照与历史差异。** 当前环境下用原 Notebook 代码及重构后 01 输入独立重算，150 帧的模型编号、旋转、平移和 CC 与新实现逐元素相等。与 Step 0 旧匹配表比较，150 帧模板编号均相同，但旋转元素最大差 0.00210470，平移最大差 0.01239044 px；6 帧的 CC 绝对差超过 1e-8，最大差 0.000129314（第 71 帧）。改用原始 01 输入运行原 Notebook 代码，仍与旧表有差异，最大 CC 差 0.00184334。旧表未记录输入哈希及完整生成环境，历史位姿差异原因待查。1e-8 验收阈值用于同一位姿的重投影复算，不表示两次独立优化的结果相等。

`tests/test_match_cache.py` 新增 19 项测试，覆盖缓存命中、强制重算、输入和参数变化、字段损坏、旧表只读验证及写入失败保护。启用原始 NP5 参考文件后，全套 pytest 156 项通过，无跳过，另有 1 条 AnyIO 插件兼容性警告。

### Step 6 — 抽离 CryoSTAR 上游实现

- [x] 从 Notebook 的 `cryostar_source` 保留上游 URL、版本、源码路径、校验值、版权、Apache 2.0 许可全文和适配说明。
- [x] 拆分原生 VAE、E3 坐标变形与损失，区分[上游源码](https://github.com/bytedance/cryostar)和 NP5 适配代码。
- [x] 对照原模块的参数名、形状、初始化及固定权重前向输出。

**验收**　重构前后可加载同一组参数，固定输入前向结果通过比较，来源记录可独立审查。

#### Step 6 检查结果（2026-12-14）

**通过。** 以 Step 0 固定的 `star-native` 单元为基准。按 Python 语法树定位并逐字比较 13 个类和函数定义，均与原单元一致。仅调整模块分组、显式导入与来源注释。未修改原 Notebook。

| 位置（相对 `src/analysis/cryostar/`） | 内容与核验 |
|---|---|
| [source.py](../../src/analysis/cryostar/source.py) | `CRYOSTAR_SOURCE` 与 Notebook 的 `metadata.cryostar_source` 逐字段相等。保留 CryoSTAR 0.1.0 的上游地址、版权、五个源码路径及其声明哈希、Apache-2.0 许可全文和适配说明。未联网重新校验上游。 |
| [model.py](../../src/analysis/cryostar/model.py) | 残差线性层、MLP、编码器、解码器、重参数采样和 VAE |
| [deformer.py](../../src/analysis/cryostar/deformer.py) | 形状检查、变形接口和 E3Deformer |
| [losses.py](../../src/analysis/cryostar/losses.py) | 上游原生碰撞、相关性和 KL 损失函数。未接入 NP5 可微投影或组合损失。 |

**同环境对照。** 使用 PyTorch 2.14.1+cpu、4 个线程及原 NP5 网络尺寸（输入 4096，隐变量 8，输出 414 × 3）。以种子 1 分别初始化，26 个参数张量共 3,085,226 个参数，键名、形状、类型及初始值全部一致，双向 `load_state_dict(strict=True)` 通过。

从 `data/processed/np5.npz` 读取全部 150 帧，按 32、32、32、32、22 分批。先保留非零输出层，每次对照前重置采样种子 43。采样解码输出、均值、对数方差、后验均值解码、固定测试坐标上的 E3 变形及三项原生损失逐元素一致，最大绝对差为 0。再按原 Notebook 将解码器输出层权重和偏置置零，确认初始坐标精确等于参考坐标。未执行训练。

`tests/test_cryostar_native.py` 新增 8 项测试。Windows 下混合加载 NumPy 与 PyTorch 曾触发运行库冲突，`tests/conftest.py` 在收集测试前沿用 CLI 的 MKL 默认设置，保留已有环境值。混合测试 34 项通过；启用原始 NP5 参考文件后，全套 pytest 164 项通过、无跳过，另有 1 条 AnyIO 插件兼容性警告。

### Step 7 — 可微投影与损失

- [x] 抽离 NP5Projector，保留反射边界、卷积矩阵、窗口及归一化。
- [x] 抽离键长、局部几何、碰撞及相关损失和 KL 正则。
- [x] 测试有限梯度、设备与批量维度，对照 NumPy 投影器的逐帧分数。

**验收**　全部起点 CC 绝对误差 ≤1e-5；非退化测试样本的反向梯度有限且非零。

**检查结果（2026-12-14）**　PyTorch 2.14.1+cpu，4 线程。使用重构后 01 的 `data/processed/np5.npz`、Step 0 候选库、Step 5 重算的 `outputs/analysis/recompute/frame_matches.npz` 及其签名，尺度 2.7090114 Å/像素。未训练或写入优化缓存。

| 检查 | 结果 |
|---|---|
| `cryostar/projector.py` | 保留双线性散点累加、reflect 高斯矩阵、半径 25 的窗口和归一化。150 帧投影与 Notebook 单元 20 逐元素相等。按 32、32、32、32、22 分批核对缓存，最大绝对误差 1.61 × 10⁻⁷。 |
| NumPy 独立复算 | 150/150 帧通过。逐帧 CC 绝对误差均值 4.72 × 10⁻⁸，最大值 1.61 × 10⁻⁷（帧 48）。每帧 CC 对坐标的梯度范数约 0.0023–0.0060，均有限且非零。 |
| `cryostar/objective.py` | 32 个模板的残基对、参考距离和每模板 3 份扰动坐标上的几何损失均与单元 22 一致。复用 Step 6 上游损失，保留 KL 下限 3、权重线性增长至 0.5 和 4096 像素归一化。 |
| `tests/test_cryostar_projection.py` | 新增 4 例，覆盖单帧、多帧、边界、尾批、错配、残基断号、跨链碰撞、方差筛选、KL 权重及坐标、旋转、平移和潜变量参数反传。CPU 通过，当前环境无 CUDA，未实测 GPU。 |

指定 `DYNACHRON_REFERENCE_NPZ=D:/Data-DynaChron/np5.npz` 运行全套测试，168 项通过，耗时 23.98 秒。仅有 1 条 AnyIO 插件的 pytest 弃用警告。

### Step 8 — 分组训练与中断恢复

- [x] 按 MODEL 分组，保留种子、优化器、批次、步数、线程上限和禁用 TF32 的策略。
- [x] 每组保存帧号、坐标、初末 CC 和运行签名。校验输入、参数、设备、版本与分组内容后才复用。
- [x] 按原帧序合并，独立用 NumPy 复算末步分数，写入并回读优化 NPZ。

**验收**　默认每模板 20 步。150 帧坐标均有限，形状为 (150, 414, 3)，起点与末步 CC 复算误差均 ≤1e-5。中断重启只重算缺失或失效组。

**检查结果（2026-12-14）**　[training.py](../../src/analysis/cryostar/training.py) 的 `run_star` 使用 Step 7 同一批输入与 Step 5 重算匹配签名。PyTorch 2.14.1+cpu，4 线程，未实测 CUDA。每个 MODEL 重置种子 1，AdamW 学习率 1e-4，批量上限 32，训练 20 步，按后验均值读出。CUDA 分支禁用矩阵乘法和 cuDNN 的 TF32。

| 检查 | 实测结果 |
|---|---|
| 训练与合并 | 25 个 MODEL，150 帧按 0–149 排列，坐标形状 (150, 414, 3)，全部有限。起点和末步 CC 中位数分别为 0.4796、0.4815。 |
| 独立复算 | 起点与经 NumPy 验证的匹配 CC 最大绝对差 1.45 × 10⁻⁷。按保存精度的坐标用 NumPy 重投影，与末步 PyTorch CC 最大绝对差 1.57 × 10⁻⁷。合并文件的 `cc_after` 保存 NumPy 分数。 |
| 中断重启 | MODEL 1 的 16 帧落盘后，在第二组开始前模拟中断。重启复用第一组，训练剩余 24 组。再次运行复用 25/25 组，合并文件 19 个字段逐项相等。组内中断时该组从头训练。 |
| 损坏恢复 | 在真实缓存临时副本中截断 MODEL 2 文件，仅重训该组的 2 帧，合并后 19 个字段均与原结果一致。 |

输出为 `outputs/analysis/recompute/cryostar/NP5_s20_6d3536e84f/cryostar_refined.npz`，同目录保留 25 个分组 NPZ。运行签名为 `6d3536e84f8b1139256a4d326c0ea05962ce1d76e3fe78cba78970d251c42075`。采用 `NP5-star-v2` 区分旧缓存，签名覆盖数据、位姿、库哈希、匹配签名、训练设置、设备与依赖版本。每组另验帧序、内容校验和、形状、精度、有限性及初末 CC。临时文件逐字段回读后再原子替换。

[test_cryostar_training.py](../../tests/test_cryostar_training.py) 新增 2 项测试，覆盖交错帧序、缺组、截断、错误签名、错帧、坐标与分数损坏、变更种子及写入失败保护。启用原始 NP5 参考文件后，全套 pytest 170 项通过，无跳过，耗时 26.26 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 9 — 可选固定构象对照

- [x] 抽离原 Notebook 的已知姿态模拟实验，使用独立输出目录和缓存标识。
- [x] 记录模拟真值、回收运动误差及 `rigid_motion_error.npz`。

**验收**　关闭时无对照计算，开启时结果可回读，主实验归档不被覆盖。

**检查结果（2026-12-14）**　[controls.py](../../src/analysis/controls.py) 的 `rigid_control(library, output_dir)` 默认直接返回 None，不读库、不训练、不创建目录。传入 `enabled=True` 启用，复用 Step 8 的分组训练与校验，标签为 `rigid_control`，模拟签名为 `rigid-control-v1`。

- **模拟真值**　固定 MD 0（MODEL 1），150 帧零平移，初始旋转种子 731，绕归一化轴 (0.37, 0.61, 0.70) 每帧旋转 2.4°。尺度 2.7090114 Å/像素。构象不变，RRM2 相对 RRM1 的真实位移与转角均为零。
- **实测误差**　CPU 运行 20 步，回读坐标形状 (150, 414, 3)。按 X 链 RRM1（104–176）配准后，RRM2（192–262）质心误差中位数为 3.28166 × 10⁻⁵ Å，转角误差中位数为 7.96034 × 10⁻⁵°。150 帧误差均有限。模拟影像、起点字段和基于同一批优化坐标计算的两项误差与 Notebook 单元 27 逐元素一致。
- **输出与隔离**　`outputs/analysis/recompute/cryostar/rigid_control_s20_caeb4fcfaf/rigid_motion_error.npz` 含参考坐标、帧号、模板编号、位姿、尺度、起点 CC、运行签名及两项逐帧误差。同目录保存分组与合并 NPZ。再次运行未调用训练函数。对照运行前后，`outputs/analysis/recompute` 下 28 个既有非对照文件的 SHA-256 均未变化。
- **回归**　[test_analysis_controls.py](../../tests/test_analysis_controls.py) 新增 3 项测试，覆盖关闭分支、整体刚体变换下回收已知 5 Å 和 30° 运动、残基不足、归档回读及缓存隔离。启用原始 NP5 参考文件后，全套 pytest 173 项通过，无跳过，耗时 26.64 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 10 — 结构对齐及轨迹导出

- [x] 以第 0 帧匹配起点的 X 链 104–176 为 RRM1 参考，对每帧整分子应用同一个刚体变换。
- [x] 支持从已有优化 NPZ 单独导出。两种方法并存时共用 CryoSTAR 参考，单方法使用自身参考。歧义输入要求明确指定。
- [x] 写入各方法独立目录的多模型 PDB，记录对齐后恢复成像坐标所需的旋转与 Å 平移。

**验收**　150 个完整模型，残基标识和帧序保持一致，变换可逆，03 可直接读取。

**检查结果（2026-12-14）**　[alignment.py](../../src/analysis/alignment.py) 按链、残基号、插入码和残基名匹配 RRM1，使用 SVD 求解无反射刚体变换。[trajectory.py](../../src/analysis/trajectory.py) 的 `export_trajectories` 接受已有优化 NPZ，未提供影像时要求帧号为 0–149。自动发现多份候选时拒绝猜测，固定构象对照不得作为主实验导出。

| 检查 | 结果 |
|---|---|
| 真实 CryoSTAR 轨迹 | 使用 Step 8 的优化 NPZ 及 01 影像，按第 0 帧初始参考的 73 个 Cα 对齐。与 02 单元 30、31 原函数生成的 PDB 逐字节相同。仅提供优化 NPZ 时输出内容也相同。 |
| 03 兼容性 | 直接调用 03 单元 4 的 `read_trajectory`，读出 (150, 414, 3)，帧号 0–149，全部模型残基标识一致。 |
| 变换可逆性 | 每帧写入 `CAM_R1–3`、`CAM_T_A`。使用舍入前对齐坐标按 `aligned @ CAM_R.T + CAM_T_A` 恢复成像坐标，最大欧氏误差 1.11 × 10⁻¹³ Å 以内。磁盘坐标舍入及投影审计留给 Step 11。 |
| 多方法与异常输入 | 用合成双方法数据验证 CryoDyna 单独导出使用自身参考，同时导出共用 CryoSTAR 参考，两者目录独立。覆盖逆序帧、不同原子排列、插入码、歧义路径、错误方法、退化配准及非法位姿。未使用真实 CryoDyna 归档。 |

输出为 `outputs/analysis/recompute/trajectories/cryostar_e857fcd61646/cryostar_trajectory.pdb`，SHA-256 为 `db157a97851cf86002a584ce3747bc27a2e064f93d4e324c56c0af4656b0eb80`。新增 [test_analysis_trajectory.py](../../tests/test_analysis_trajectory.py) 9 项测试。启用原始 NP5 参考文件后，全套 pytest 182 项通过，无跳过，耗时 26.16 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 11 — PDB 回读及投影审计

- [x] 独立解析输出 PDB，恢复成像坐标，检查方法、尺度、残基及 CC。
- [x] 使用整条轨迹统一灰度和残差范围，生成 150 张实验、投影、差值三联图。红色代表实验较强，蓝色代表投影较强。
- [x] 保存逐帧误差表，所有检查通过后再发布结果目录。

**验收**　记录的 CC 与优化输入差 ≤1e-12，原坐标复算差 ≤1e-5，PDB 回读差 ≤1e-4，最大成像坐标误差 ≤`sqrt(3) × 0.0005 + 1e-7` Å。上述比较均用绝对容差。

**检查结果（2026-12-14）**　使用 Step 8 的 CryoSTAR 优化结果、Step 10 的磁盘 PDB 和 `data/processed/np5.npz`。[trajectory.py](../../src/analysis/trajectory.py) 独立解析 MODEL、REMARK 和 Cα 固定列，[validation.py](../../src/analysis/validation.py) 恢复成像坐标并用 NumPy 复算投影。150/150 帧通过，方法、尺度、帧序和残基标识一致，重新导出的 PDB 与 Step 10 逐字节相同。

| 全轨迹最大绝对误差 | 实测值 | 验收上限 |
|---|---:|---:|
| PDB 记录 CC 与优化 CC | 4.996 × 10⁻¹⁶ | 1 × 10⁻¹² |
| 原坐标复算 CC 与优化 CC | 0 | 1 × 10⁻⁵ |
| PDB 回读复算 CC 与优化 CC | 2.76064 × 10⁻⁶（帧 40） | 1 × 10⁻⁴ |
| 回读成像坐标欧氏误差 | 0.000825456 Å（帧 44） | 约 0.000866125 Å |

- **产物**　`outputs/analysis/recompute/trajectories/cryostar_e857fcd61646/` 下的 `projection_check.npz` 已回读，7 个字段与独立复算及输入逐项相等。`projections/` 中 00000–00149 共 150 张 RGB PNG 全部解码成功，1620 × 579 像素，300 dpi。
- **图像**　[visualization.py](../../src/visualization.py) 统一使用灰度范围 [−0.07729737, 0.12667930]，残差为实验减投影，范围 ±0.10685078。抽查第 40 帧，三联图顺序及红正蓝负方向正确。
- **发布与回归**　传入 `target_path` 时在临时目录完成所有方法的审计及绘图后再发布。新目录整体移入，已有目录逐文件替换。省略影像时保留 Step 10 的纯 PDB 导出。[test_analysis_validation.py](../../tests/test_analysis_validation.py) 新增 10 项测试，覆盖损坏记录、错配影像、统一色阶、归档回读及绘图失败时保留已有结果。启用原始 NP5 参考文件后，全套 pytest 192 项通过，无跳过，耗时 26.80 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 12 — 配置与命令行

- [x] 新增独立分析配置，集中管理候选库、输入、尺度、匹配、训练、缓存、对照及导出参数。
- [x] 设置 `analysis.mode` 为 `full` 或 `export_only`。默认 full，设备 auto，刚性对照关闭，CryoDyna 仅在明确提供已有结果时导出。
- [x] 日志打印实际设备、缓存命中、模板组进度、CC 摘要、PDB 与审计文件位置。

**验收**　完整分析与仅导出均可独立运行。仅导出跳过训练；失败返回非零退出码，保留上一次有效结果。

**检查结果（2026-12-14）**　[main.py](../../main.py) 按配置段调用 [run_analysis](../../src/analysis/pipeline.py)。[analysis.yaml](../../configs/analysis.yaml) 使用项目相对路径。已将与 Step 0 哈希相符的候选库复制到本机 Git 忽略的 `data/raw/demo/md_ca_library.pdb`。其他环境需自行准备该文件及 01 的 `data/processed/np5.npz`。原 `demo.yaml` 保持只执行 01。

| 项目根目录实测命令 | 结果 |
|---|---|
| `python main.py --config configs/analysis.yaml` | 退出码 0。auto 选择 CPU。首次从空缓存执行，384 个方向，150 帧匹配 CC 中位数 0.479633，25 组各 20 步。最终配置复跑命中匹配缓存及 25/25 组。 |
| `python main.py --config configs/analysis.yaml --analysis-mode export_only` | 退出码 0。等效于本次将 `analysis.mode` 设为 `export_only`。跳过匹配、训练和对照，匹配及训练文件的哈希与修改时间均未变化，重新导出的文件内容一致。 |

两种模式均导出 150 帧，PDB 回读 CC 中位数 0.481466，最大绝对误差 2.76063 × 10⁻⁶。当前优化文件为 `outputs/analysis/cryostar/NP5_s20_a17862b46c/cryostar_refined.npz`，轨迹目录为 `outputs/analysis/trajectories/cryostar_55605d10a475/`，含 PDB、审计 NPZ 和 150 张 PNG。完整运行直接使用本次优化结果。仅导出可在 `analysis.export` 中指定各方法 NPZ，CryoSTAR 自动选择遇到多份候选时报错，CryoDyna 仅接受显式路径或 null。

**缓存与数值核对**　CLI 启用 PyTorch 确定性算法。与 Step 8 相比，匹配表逐字段一致，优化坐标分量最大差 0.000358582 Å，末步 CC 最大差 5.213 × 10⁻⁸。旧签名未区分确定性设置，现已纳入 `deterministic_algorithms`。签名更新前后两次 CLI 独立训练的坐标与末步 CC 逐元素一致。首次 CLI 训练与轨迹移至 `outputs/analysis/step12_initial_training/`，避免自动发现歧义。原 Step 8–11 结果保留在 `recompute/`。

**失败与回归**　用缺少优化字段的 01 NPZ 作为仅导出输入，退出码 1，已有结果的哈希与修改时间均未变。[test_analysis_pipeline.py](../../tests/test_analysis_pipeline.py) 新增 6 项测试。启用原始 NP5 参考文件后，全套 pytest 198 项通过，无跳过，耗时 28.83 秒，仅 1 条 AnyIO 插件弃用警告。未实测 CUDA。

### Step 13 — 精简 Notebook

- [x] 保留方法说明、配置、首帧匹配检查、训练摘要、可选对照及回读展示。
- [x] 删除重复实现和个人路径，保留上游引用及许可索引。

**验收**　全新内核从头运行成功。相同输入、设备及参数下，命令行与 Notebook 的输出按第 5 节标准比较。

**检查结果（2026-12-14）**　[02_run_analysis.ipynb](../../notebooks/02_run_analysis.ipynb) 从 37 个单元、1,046 行代码精简至 4 个说明单元和 4 个代码单元，共 56 行代码（含空行）。共用 `configs/analysis.yaml` 与 `run_analysis`，保留已执行的首帧候选图和回读三联图。原首帧检查移入 [matching.py](../../src/analysis/matching.py) 的 `check_frame_zero`，即使缓存命中也独立核对前两名 MD 208、48 及 CC。未在 Notebook 内定义函数或类，无个人绝对路径。元数据 `cryostar_source` 与 Step 6 来源及许可索引逐字段一致，nbformat 校验通过。前文引用的原单元编号指精简前版本。

在隔离目录中从 `notebooks/` 启动全新 Python 3.10.22 内核，CPU、150 帧、384 个方向、25 组各 20 步，固定构象对照沿用默认关闭。首次空缓存比对通过后外层进程返回 1。改用 Windows Selector 事件循环并显式记录 Python 退出码，分别以已有缓存和空缓存重跑，两次均依次执行 4 个代码单元，临时目录清理完成，退出码 0。

| 与 Step 12 命令行结果比较 | 结果 |
|---|---|
| 匹配表、25 个分组、合并优化结果、投影审计表 | 28 个 NPZ 的字段集合及各数组逐元素一致，模板、位姿、坐标和 CC 均无差异 |
| 多模型 PDB 和投影三联图 | 1 个 PDB、150 张 PNG 均逐字节一致 |
| Notebook 摘要 | 匹配 CC 中位数 0.479633，优化及回读 CC 中位数均为 0.481466，最大回读 CC 绝对误差 2.761 × 10⁻⁶，最大成像坐标误差 0.000825456 Å |

### Step 14 — 自动化测试及全量回归

- [x] 编写合成数据单元测试、临时目录集成测试及只读归档回归测试。
- [x] 从空缓存完整执行一次 150 帧，再验证复用、参数变化及损坏缓存场景。
- [x] 单独验证归档导出和可选对照路径，记录各阶段耗时及数值差异。

**验收**　下列各类测试有独立结果，外部数据缺失时不得将跳过计为正式通过。

#### Step 14 检查结果（2026-12-14）

[test_analysis_regression.py](../../tests/test_analysis_regression.py) 新增 4 项测试，分别覆盖合成首帧候选、临时目录全流程与缓存、固定构象对照、只读归档及跨设备比较。设置 `DYNACHRON_ANALYSIS_REFERENCE_DIR` 为含原始 `np5.npz`、候选库和 `results/` 的目录，`DYNACHRON_REFERENCE_NPZ` 指向其中的 `np5.npz`。本次使用 Step 0 的参考目录和项目内重构后 01 输入。全套 pytest **202 项通过，0 跳过**，165.38 秒，仅 1 条 AnyIO 插件弃用警告。未设置分析参考目录时，3 项外部数据测试会标记跳过。

| CPU 实测项目 | 耗时 | 结果 |
|---|---:|---|
| 空缓存全流程 | 51.01 秒 | 150 帧，匹配 28.99 秒，25 组各 20 步训练 10.06 秒，导出与审计 11.96 秒。起点与末步 CC 最大复算差分别为 1.452 × 10⁻⁷ 和 1.591 × 10⁻⁷，PDB 回读最大差 2.761 × 10⁻⁶。 |
| 缓存复用 | 12.55 秒 | 禁止重建投影库及重训时仍完整通过，重新导出并审计。 |
| 损坏恢复 | 0.68 / 26.68 秒 | 截断 MODEL 2 缓存仅重训 1 组，合并结果逐字段相等。破坏匹配表后重建，签名与逐帧 CC 恢复一致。 |
| 改变参数 | 1.82 / 21.47 秒 | 每组 20 步改 1 步生成新签名，末步 CC 最大差 0.00278330。观察方向 384 改 16 后匹配签名改变，120 帧更换模板，CC 最大差 0.0925535。 |
| 固定构象对照 | 0.86 秒 | 独立输出 150 帧，RRM2 质心和转角误差中位数为 3.282 × 10⁻⁵ Å 和 7.960 × 10⁻⁵°。 |
| 仅导出旧归档 | 11.99 秒 | 禁止训练。150 帧残基、PDB 坐标及记录 CC 一致。14 行相机参数末位不同，旋转元素最大差约 1 × 10⁻¹³，平移最大差约 1 × 10⁻¹² Å。回读 CC 与旧审计表最大差 1.666 × 10⁻¹⁶。 |

**同环境比较**　从 Git 提交 `1fb2e35` 读取精简前 02，指定隔离路径、同一重构后影像、候选库和确定性设置。原实现匹配、训练、导出分别耗时 24.36、10.30、12.36 秒。与本次抽离实现比较，帧号、模板、旋转、平移、坐标、各阶段 CC 和审计表 7 个字段全部逐元素相等。优化归档的 `settings` 和 `run_key` 因签名方案更新而不同。PDB 与 150 张 PNG 逐字节一致。03 原读取函数返回 (150, 414, 3)，原帧号 0–149。

**旧归档及跨设备比较**　原始和重构后 targets 分别按 Step 0 两个指纹核对。6 份只读输入及归档的 SHA-256 和修改时间前后不变。为排除 Step 5 所述重新匹配的位姿差异，固定原始影像和原有位姿，在 CPU 上另跑 20 步并独立重投影，耗时 9.82 秒。对照历史 CUDA 归档，未重跑 GPU。两端 PyTorch 版本也不同，差异不能单独归因于设备。

逐帧结果见 `outputs/step14/cpu_vs_cuda.npz`。同一模板坐标系内，每帧 414 个 Cα 的 RMSD 中位数 0.003086 Å，95 分位 0.004117 Å，单个 Cα 最大距离 0.039447 Å。CPU、CUDA 末步 CC 中位数分别为 0.481466、0.481463。CPU 减 CUDA 的 CC 差范围为 [−6.057 × 10⁻⁵, 6.506 × 10⁻⁵]，最大绝对差出现在第 62 帧。

### Step 15 — 独立环境与开发日志

- [x] 在独立环境核对依赖、设备、种子、输入哈希及许可证材料。
- [x] 用完整 NP5 验证命令，写入实测日志和交付清单。

**验收**　可从 01 产物和候选库生成已通过回读的轨迹，无需手工编辑 Notebook。

#### Step 15 检查结果（2026-12-14）

**独立环境**　Windows x64，Conda 24.5.0。按 [environment.lock.yml](../../environment.lock.yml) 离线新建 `.venv/step15`。使用本机 Conda 缓存和从 pip 缓存提取的 6 个 wheel，禁用用户级包和 pip 索引。220 个 Conda 包与 6 个 pip 包版本逐项符合锁定文件，`python -m pip check` 返回 `No broken requirements found.`。未验证联网安装或 CUDA。

~~~powershell
# 已具备上述本机缓存时，在项目根目录建环境
$env:PIP_NO_INDEX = "1"
$env:PIP_FIND_LINKS = "$PWD\.venv\wheels15"
$env:PYTHONNOUSERSITE = "1"
conda env create --offline -p .venv/step15 -f environment.lock.yml --no-default-packages -q
~~~

解释器和主要依赖的导入路径均位于新环境。Python 3.10.22、NumPy 2.2.6、SciPy 1.15.2、PyTorch 2.14.1+cpu、Matplotlib 3.10.9、Pillow 12.3.0、PyYAML 6.0.3、pytest 9.2.0。auto 选择 CPU，4 线程，确定性算法开启。全局种子 42，匹配种子 43，训练种子 1。尺度 2.7090114 Å/像素，384 个方向，AdamW 学习率 1e-4，批量上限 32，每组 20 步，固定构象对照关闭。

**输入与许可核对**　以下为实测 SHA-256。两份数据与 Step 0 对应记录一致。

| 文件 | SHA-256 |
|---|---|
| `environment.lock.yml` | `b54060d3cf35cfa308f76f0fa86bc508f475dae1fdf3581f7ac15d39a9f0cbfb` |
| `configs/analysis.yaml` | `1d64ce3c2dc72e0ef1ddd9d5da1efabf91bcbbc25c79e6706393992e2b277ae2` |
| `data/processed/np5.npz` | `45e59ca78c0378a381194310582bd6a9d23be2e196e012f4b4c96642c2327add` |
| `data/raw/demo/md_ca_library.pdb` | `76e2c378f0c5569d779fe7a2b549273b3ba886c5600475edd65896b4f87ba6f2` |

[CryoSTAR 来源索引](../../src/analysis/cryostar/source.py) 与 02 Notebook 的许可元数据逐字段相等。核对版本 0.1.0、Copyright 2023 Bytedance Inc.、五个上游源码路径及声明哈希和 Apache-2.0 许可全文。许可全文 SHA-256 与 Step 0 相同。未联网重新下载上游源码。新环境运行 `tests/test_cryostar_native.py` 和 `tests/test_analysis_pipeline.py`，14 项通过，耗时 3.34 秒，1 条 AnyIO 插件弃用警告。全套测试结果见 Step 14。

**完整验证命令**　在新环境中从项目根目录执行。实测使用隔离的项目副本，只放入 `main.py`、`src/` 中的 Python 源码、原样的分析配置及两份输入，启动时无 `outputs/`。未复制 Notebook 或缓存。退出码 0，耗时 55.63 秒。

~~~powershell
python main.py --config configs/analysis.yaml
~~~

**实测日志节选**

~~~text
Random seed: 42
Deterministic: True
[Analysis] Device: cpu; matching 384 views; training 20 steps per MODEL
[Analysis] Matched 150 frames, 25 MODEL groups, median CC 0.479633
[src.analysis.cryostar.training] NP5: 150 frames, median CC 0.4796 -> 0.4815
[Analysis] CryoSTAR: 150 frames, median PDB CC 0.481466, max absolute CC error 2.76063e-06
[Analysis] Completed successfully.
~~~

**交付清单**　常规运行写入 `outputs/analysis/`。本次独立验证结果另存于 `outputs/step15/`，下表路径相对于该目录。原主实验及历史归档未覆盖。

| 产物 | 数量及检查结果 |
|---|---|
| `frame_matches.npz` | 150 帧，按签名重新读取并逐帧复算 CC |
| `cryostar/NP5_s20_a17862b46c/model_*.npz` | 25 组均重新训练。起点、末步 CC 最大复算差分别为 1.452 × 10⁻⁷ 和 1.591 × 10⁻⁷ |
| `cryostar/NP5_s20_a17862b46c/cryostar_refined.npz` | 坐标形状 (150, 414, 3)，帧号 0–149 |
| `trajectories/cryostar_55605d10a475/cryostar_trajectory.pdb` | 150 个完整模型，SHA-256 为 `09141a02facc583e069e753be6cb107ead1e3c1696745bcc4892bc948f0c1ac8` |
| `trajectories/cryostar_55605d10a475/projection_check.npz` | 记录 CC 最大差 4.996 × 10⁻¹⁶，回读 CC 最大差 2.761 × 10⁻⁶，成像坐标最大误差 0.000825456 Å |
| `trajectories/cryostar_55605d10a475/projections/*.png` | 150 张逐张解码成功，RGB，1620 × 579 像素 |

独立回读通过。共 179 个产物与 Step 12 的同配置结果核对，28 个 NPZ 的字段集合与数组逐项一致，PDB 和 150 张 PNG 逐字节相同。

## 5. 回归策略与最终验收

- [x] **归档回读**　用 `DYNACHRON_ANALYSIS_REFERENCE_DIR` 指向只读参考目录；检查原始配对、帧号、模板、旋转、位移、残基、坐标和 CC。原始与新 01 的 targets 哈希不同，分别建档。
- [x] **同环境重算**　用相同输入运行原实现和抽离实现；比对获胜模板、每帧位姿、坐标、CC 和误差摘要，应用 Step 5、7、8、11 的绝对容差。未解释的模板或位姿差异保留为待查项。
- [x] **跨设备比较**　CPU 默认验收包括完整 20 步训练及独立重投影。逐帧报告相对 CUDA 归档的坐标差异和 CC 分布，区分设备差异与同设备回归。CUDA 重跑可选，不强制不同设备逐字节一致。
- [x] **交付检查**　确认 150 个 PDB 模型、150 张投影图、审计 NPZ 和 03 读取均通过，旧归档无写入。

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
