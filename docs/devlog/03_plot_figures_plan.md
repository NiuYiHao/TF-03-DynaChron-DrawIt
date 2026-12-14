# DynaChron Pipeline 重构计划 — Phase 03：结构域轨迹可视化

**状态**　Step 0–12 已验收，Step 12 完成 3/3 项。第 5 节回归检查完成 5/5 项。

**重构对象**　[03_plot_figures.ipynb](../../notebooks/03_plot_figures.ipynb)  
**上游**　[01 影像预处理](01_preprocessing_plan.md) → [02 三维轨迹重建](02_run_analysis_plan.md) → 03

## 1. 目标与计算流程

读取 02 已按 RRM1 对齐的多模型 PDB，在同一正交视角和空间尺度下比较 RRM2 的位置与朝向。默认输出 150 张逐帧 PNG 和一张含 5 个代表帧的 300 DPI 横向组合图。03 不再对单帧独立拟合、旋转或缩放。

```mermaid
flowchart TD
    A[02 验证通过的多模型 PDB] --> B[解析 MODEL 和 FRAME_ID]
    B --> C[核对 Cα 残基身份及帧号]
    C --> D[标识 RRM1 与 RRM2]
    D --> E[构建连续主链边]
    E --> F[计算统一正交视角及全局范围]
    F --> G[按深度排序并渲染]
    G --> H[逐帧 PNG 与元数据]
    C --> I[选择代表帧]
    H --> J[核对 RenderID 和 FrameID]
    I --> J
    J --> K[组装图例和帧号]
    K --> L[trajectory.png]
```

## 2. 现有基准与方法

以下来自 Notebook 参数及本机已有归档，冻结记录与逐文件清单见 Step 0。

| 项目 | 基准 |
|---|---|
| 输入 | `cryostar_trajectory.pdb`，NP5 全量 150 帧，每帧预期 414 个 Cα |
| RRM1 | X 链 104–176，含两端，蓝色 `#277DA8` |
| RRM2 | X 链 192–262，含两端，橙色 `#D47B26` |
| 其余残基 | 灰色 `#C9CFD2` |
| 视角与边界 | 共用正交视角，全部帧的平面坐标绝对最大值乘 1.06，下限 1 |
| 渲染规格 | 300 DPI，每面板 1.40 英寸，预期 420 × 420 像素 |
| 原始归档 | 150 张逐帧图，组合图 2166 × 564 像素 |
| 默认原始帧号 | 0、37、75、112、149 |

### 公共视角

取按原始帧号排序后的首帧。以 RRM1 的 Cα 均值为原点 $o$，从 $o$ 指向 RRM2 均值的单位向量为横轴 $u$。把首帧 RRM1 相对坐标投影到垂直于 $u$ 的平面，取 SVD 第一主方向，去除沿 $u$ 的分量并归一化为纵轴 $v$。使 $v$ 绝对值最大的分量为正，减少符号翻转。深度轴为 $w=u\times v$。

所有帧统一应用 $Q_t=(X_t-o)[u,v,w]$。只用前两列决定绘图位置，第三列用于稳定排序。双域中心重合时横轴退回 x 轴；主方向退化时选择与横轴最不平行的坐标轴，再正交化。退化判断沿用 1e-8。

### 代表帧

默认在排序后的帧索引上均匀选取 `min(N_SHOW, 帧数)` 个位置，使用 `floor(position + 0.5)` 取整，再映射回原始帧号。显式指定 `SHOW_IDS` 时检查非空、整数、唯一且属于当前轨迹，按升序输出。非连续轨迹不可用列表下标替代原始帧号。

## 3. 目标模块与接口

| `src/figures/` 模块 | 拟抽离的接口 |
|---|---|
| `trajectory.py` | `find_trajectory`、`read_trajectory`，复用 02 基础 PDB 解析，保留 03 的残基重排与验证 |
| `domains.py` | `domain_mask`、`backbone_edges`，提取结构域与连接关系 |
| `camera.py` | `common_view` 返回投影坐标与全局显示范围 |
| `rendering.py` | `draw_frame`、`png_metadata`、`render_frames`，使用 Matplotlib Agg 和 Pillow |
| `assembly.py` | `choose_frames`、`assemble`，核对来源与组装横图 |
| `pipeline.py` | `run_figures(config, trajectory_path=None)`，返回已验证的组合图路径 |

**输入契约**　02 输出的标准 PDB 使用 MODEL / ENDMDL 包围每帧，每帧包含唯一的 `REMARK 950 FRAME_ID`。每个 Cα 由链、残基号、插入码唯一标识，保留残基名。坐标数组为 `(帧数, 原子数, 3)`，单位 Å。独立绘图可接受符合约定的短轨迹。

**输出契约**　逐帧 PNG 使用原始文件名规则 `frame_<原始帧号>.png`，携带 `RenderID` 和 `FrameID`。组合图携带 `RenderID`、逗号分隔的 `FrameIDs` 和 `Source`。元数据须能证明所选帧来自同一条轨迹与同一套渲染参数。

## 4. 分步骤实施计划

### Step 0 — 冻结轨迹与图像基准

- [x] 记录 Notebook 的 Git 版本、PDB 文件及 SHA-256、原始帧号、残基名和坐标形状。
- [x] 保存逐帧 PNG 与组合图的清单、文件哈希、像素尺寸、DPI 和元数据。
- [x] 记录 NumPy、Matplotlib、Pillow、字体和后端版本，将基准与新输出分开。

**验收**　归档可只读定位，确认 150 帧、原始选帧和来源文件。单独标识 Notebook 的五帧示例，不把示例图当作完整轨迹。

#### Step 0 检查结果（2026-12-14）

**冻结范围**　以 `D:/Data-DynaChron/results/` 为只读归档根目录，以下相对路径均以此为准。复核前后 PDB 和 151 张 PNG 的 SHA-256、修改时间均未变化。未执行 Notebook 的写图语句，未创建新基准文件。

| 对象 | 冻结值 |
|---|---|
| Notebook | `notebooks/03_plot_figures.ipynb`，最后修改提交 `42e5b360d3891ba9a3d8ca893dede8fcdb80eb5f`，核对时 HEAD 为 `1fb2e35d89561b3c0df009b871d99da27da7fda9` |
| Notebook 内容 | 工作区与 HEAD 的 Git blob 均为 `380badf0a7f70cc4fd8ebe7f71478905037be12a`。工作区文件 SHA-256 为 `2aa0b823b2180ca622fdd57048633e5d114ff011c92b923d99b1b2e92a99f87b` |
| 唯一归档输入 | `trajectories/cryostar_2cceb4838820/cryostar_trajectory.pdb`，SHA-256 为 `eeaec26e94e81cd48687ff6b2115ced384e2f15ad583254b62843337c8ba0b2b` |
| 原始帧及残基 | 150 个完整模型，FRAME_ID 0–149 连续且唯一。各帧 X 链 1–414，插入码均为空，残基身份一致。坐标形状 `(150, 414, 3)`，单位 Å，全部有限 |
| 坐标指纹 | 按原始帧号、残基键升序，xyz 小端 float64、C 顺序字节 SHA-256 为 `84a899ddd0079d597563bdae34bd744d0229a3652c8d08137aeb495ccab24f37` |
| 公共视角 | 归档 PDB 原函数计算的全局半轴范围为 ±87.79371156793682 Å。参数与第 2 节一致，版本 `orthographic-v1` |
| 归档 RenderID | `f9f16dbe1e7d34a22ecd5a6a3960106da8013d5ac8acdb840209ca92200037a3`。由 PDB 原始字节和原单元 9 的参数元组复算，与全部 151 张 PNG 一致 |
| 逐帧 PNG | `frames/frame_0.png` 至 `frames/frame_149.png`，文件名无补零，150/150 张可解码，RGB，420 × 420。每张的 `FrameID` 为文件名中的十进制帧号字符串，另含上述 `RenderID` 和 `dpi` |
| 组合 PNG | `figures/trajectory.png`，RGB，2166 × 564，`Source=cryostar_trajectory.pdb`，`FrameIDs=0,37,75,112,149`，与默认选帧结果一致，另含同一 `RenderID` 和 `dpi` |
| DPI | 全部 151 张均按 300 DPI 保存，Pillow 实际读值为 `(299.9994, 299.9994)` |

**示例与正式数据的区别**　Notebook 开头的 `examples/np5_tm_start` 指五帧模板匹配起点示例。项目根目录、`notebooks/` 和归档数据根目录下均未找到该示例目录，未推断其帧号或哈希。Markdown 附件 `frame0.png` 仅展示原始帧 0、MD 208，444 × 564，`FrameIDs=0`，`Source=cryostar_trajectory.pdb`，`RenderID=7ae6ce4a13e8f5e5bf943acdb838dabc55af084bc342d443170bd7d5204724c4`，附件 SHA-256 为 `f9251ef00cc2bc5f7f77e3023033d193af9b06bb94cdee08971f8b356ffc5fe6`。两者均不计入本次 150 帧基准。末单元内嵌组合预览与正式组合 PNG 的 RGB 逐像素相等，预览不含归档来源元数据。

**与新输出隔离**　02 新结果 `outputs/analysis/trajectories/cryostar_55605d10a475/cryostar_trajectory.pdb` 的 SHA-256 为 `09141a02facc583e069e753be6cb107ead1e3c1696745bcc4892bc948f0c1ac8`。按相同公式预计算 RenderID 为 `644c65577da8ceeb4eaafdb3641146662a57c0c72b4eca2dec030d0bca8f893e`。这条轨迹不参与历史图像基准。后续项目输出使用 `outputs/frames/` 和 `outputs/figures/`，不写入归档根目录。

**环境与复核方式**　用 `git log -1 -- notebooks/03_plot_figures.ipynb`、`git rev-parse HEAD:notebooks/03_plot_figures.ipynb`、`git hash-object notebooks/03_plot_figures.ipynb` 及 `Get-FileHash` 核对版本和文件。用 `natcomm_env` 的 `python -B` 只读加载 Notebook 原单元 2、4、7、8、11、12 及单元 9 的签名计算部分（从 0 编号）。逐帧调用原 `draw_frame`，用原 `assemble` 从归档单帧图组装，均只在内存比较。150 张单帧图和组合图的 RGB 差异像素数均为 0。

| 本机实测环境 | Python | NumPy | Matplotlib / 画布 | Pillow | FreeType |
|---|---|---|---|---|---|
| Notebook 所指定的 `natcomm_env` | 3.11.18 | 2.4.6 | 3.11.2 / FigureCanvasAgg | 13.0.0 | 2.14.3 |
| 项目独立环境 `.venv/step9`，仅登记版本 | 3.10.22 | 2.2.6 | 3.10.9 / Agg | 12.3.0 | 2.15.0 |

两个环境均解析到 Matplotlib 自带的 DejaVu Sans 2.35，`DejaVuSans.ttf` SHA-256 为 `3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22`。原环境独立进程默认后端为 TkAgg，Notebook 单帧和组合图显式使用 Matplotlib 同版本的 Agg 画布。表内为本次实测，历史 PNG 未记录生成时的依赖版本。

<details>
<summary>归档残基名清单（X 链，按原始编号，保留 HID、HIE、HIP）</summary>

按编号升序用英文逗号连接 414 个三字母名称，无空格或末尾换行，UTF-8 SHA-256 为 `061c9709039a847651eb9840911e7714d3173b989f1e76c7be77d4e039fb1293`。

~~~text
  1– 20  MET SER GLU TYR ILE ARG VAL THR GLU ASP GLU ASN ASP GLU PRO ILE GLU ILE PRO SER
 21– 40  GLU ASP ASP GLY THR VAL LEU LEU SER THR VAL THR ALA GLN PHE PRO GLY ALA CYS GLY
 41– 60  LEU ARG TYR ARG ASN PRO VAL SER GLN CYS MET ARG GLY VAL ARG LEU VAL GLU GLY ILE
 61– 80  LEU HID ALA PRO ASP ALA GLY TRP GLY ASN LEU VAL TYR VAL VAL ASN TYR PRO LYS ASP
 81–100  ASN LYS ARG LYS MET ASP GLU THR ASP ALA SER SER ALA VAL LYS VAL LYS ARG ALA VAL
101–120  GLN LYS THR SER ASP LEU ILE VAL LEU GLY LEU PRO TRP LYS THR THR GLU GLN ASP LEU
121–140  LYS GLU TYR PHE SER THR PHE GLY GLU VAL LEU MET VAL GLN VAL LYS LYS ASP LEU LYS
141–160  THR GLY HIE SER LYS GLY PHE GLY PHE VAL ARG PHE THR GLU TYR GLU THR GLN VAL LYS
161–180  VAL MET SER GLN ARG HIE MET ILE ASP GLY ARG TRP CYS ASP CYS LYS LEU PRO ASN SER
181–200  LYS GLN SER GLN ASP GLU PRO LEU ARG SER ARG LYS VAL PHE VAL GLY ARG CYS THR GLU
201–220  ASP MET THR GLU ASP GLU LEU ARG GLU PHE PHE SER GLN TYR GLY ASP VAL MET ASP VAL
221–240  PHE ILE PRO LYS PRO PHE ARG ALA PHE ALA PHE VAL THR PHE ALA ASP ASP GLN ILE ALA
241–260  GLN SER LEU CYS GLY GLU ASP LEU ILE ILE LYS GLY ILE SER VAL HIP ILE SER ASN ALA
261–280  GLU PRO LYS HIE ASN SER ASN ARG GLN LEU GLU ARG SER GLY ARG PHE GLY GLY ASN PRO
281–300  GLY GLY PHE GLY ASN GLN GLY GLY PHE GLY ASN SER ARG GLY GLY GLY ALA GLY LEU GLY
301–320  ASN ASN GLN GLY SER ASN MET GLY GLY GLY MET ASN PHE GLY ALA PHE SER ILE ASN PRO
321–340  ALA MET MET ALA ALA ALA GLN ALA ALA LEU GLN SER SER TRP GLY MET MET GLY MET LEU
341–360  ALA SER GLN GLN ASN GLN SER GLY PRO SER GLY ASN ASN GLN ASN GLN GLY ASN MET GLN
361–380  ARG GLU PRO ASN GLN ALA PHE GLY SER GLY ASN ASN SER TYR SER GLY SER ASN SER GLY
381–400  ALA ALA ILE GLY TRP GLY SER ALA SER ASN ALA GLY SER GLY SER GLY PHE ASN GLY GLY
401–414  PHE GLY SER SER MET ASP SER LYS SER SER GLY TRP GLY MET
~~~

</details>

<details>
<summary>归档 PNG 逐文件 SHA-256 清单（150 张单帧图及 1 张组合图）</summary>

每行依次为文件 SHA-256 和归档相对路径。每行对应的尺寸、DPI 与完整元数据规则见上表。

~~~text
ecb59764ba465c7757ee217873d3c578e23bbbcee0502cc2b68906bb05b1e40a  frames/frame_0.png
82edcf34fb1b06449e85f311351b1fb0bd3dbe0c1c385ef6f82e9fddc56e380f  frames/frame_1.png
ad1c061663531038b28460d5e809009be14bad3980c76a237e1d8a39e5170a1e  frames/frame_2.png
88dec9ea5e5207122108db50d3fbc1059270091297f70dc2cd5ea0c305519268  frames/frame_3.png
7133f3eecbd6908d63543b3da705a3ef0b0f0b74e05cae3a4b239c71c83975df  frames/frame_4.png
3625c9ec7cdcfb95715e3392dfc998fc3ef09ac23f0b187d1e6576e09142e8a3  frames/frame_5.png
8601dc00969ee75f2fc4566229420665b001bcbc8623676843089f02add1ca54  frames/frame_6.png
6371503d5abc63955fed0dc052ddafb0a4e57e5299b9d4eaeff50b33b6dbe9b1  frames/frame_7.png
1cc4792a7480d9c498406b836c9951a9111f1488b5836ecb48233de1290001bf  frames/frame_8.png
6b9d215f7f69227c3ec25be397fc1addb193689ba3eca33276c6429d149c8586  frames/frame_9.png
5acba0b5d44a7c683c2490462e3fefe225584a1d930e98a8aa462c275a10c14e  frames/frame_10.png
d9c6277ece840b2249e774fd77d2a8ed43beddf59637da73c1a80d7c71d4231b  frames/frame_11.png
f4a2b78cd201a73f01043ef5dfd7dd65cdc9e756fbed4d9b6ad00d90ef62673e  frames/frame_12.png
c3d6dbfe8864f53fad3f1014c14fcfe73e92053a5e5b0702b0ece4e34256de9a  frames/frame_13.png
1b38cef03f8d728af286a72e382632ceecedb755c05ad78767184f1545ed6456  frames/frame_14.png
d2d88b41d953c3474dc3e2f7d26e72122faa0884e33051cd0ae92a5e8fb21217  frames/frame_15.png
8370cd98ce26a97e5b31197695644d224d9720b50647bdfc0956b77d3fca08a7  frames/frame_16.png
f86f30fc3bdfd82449e9946ebd8cddcbc8642b0bfcfc8a75d9bc10d111209b9c  frames/frame_17.png
58d58525c49e024633a4405155de84d5c0cc4e40576872cb4e52cea24d489e01  frames/frame_18.png
29581ce46b0444bc11e2bdc2557cbdf30acf29fbb0dfe4c2bd53efe1e8e41186  frames/frame_19.png
3b85827835200f7221d36387853964f04396b586e9554217a2da6275fced9ecb  frames/frame_20.png
f35d211282034542f17e94de2e15bd5cf6880c673c9826ba2d14cc6cb5165444  frames/frame_21.png
f3169b98eafbd80c066b0e27e8d0398625a83409bf75373840685062a439a26c  frames/frame_22.png
c9c00d3c506f168c7aaca025a265d12cd21f82a3f9cddf98bdca686504f5f520  frames/frame_23.png
ae49c0e245cb717e4238a403961bb23a415d70f6e71c50369fd51defb0e6f7a5  frames/frame_24.png
5065ffae602a70fa2e187d64dc2c6f2adc86a52215a03f5bde6950d4206ea2cb  frames/frame_25.png
816318f4f47df7f728f35b0bf67fe64a1cf6c2d7733c931ad3db393dfefa757f  frames/frame_26.png
0dd37c2461ad6b1d0c6b0e94c5d2f49c275a7ef278340022904e39edf55bdfa8  frames/frame_27.png
c837fc1251fca32d674076ddade123584c9aa5354344f64b252a1ad35fc82a9e  frames/frame_28.png
8df0e2e3673a4f93df31e20f005d486154182d5fe9d5729824d7d6d3354bb55c  frames/frame_29.png
df64970e7977a1acf314a693bb122d45fa272504ec26eacc4c792e68fb06ddac  frames/frame_30.png
4fb0d79ff5b2217f4f4f70be34b2674b94722f199d3abc0034bbafce4a407347  frames/frame_31.png
6bb41154862c0406ba5ad1b54150bd87233589c2bc26207ee8af7cd0d7791bc5  frames/frame_32.png
aedc000e8fd503197898c99fed9edf44674f9eda3d5a3d7bb0a35ca2d4dba43b  frames/frame_33.png
af935ab301817e8cd2202a38b7695a631c1739ce09e83f707ba0ca9396afd7d6  frames/frame_34.png
69c7d9198c134ed0067fe65be29ac40c1c24996d309e2cbc94d1966eba754cbd  frames/frame_35.png
8bf4ca67cc427e4c046169d4cf74b0225c92cbbde27f5a6e449ce4064c76d560  frames/frame_36.png
f1dbf155d86ca9ab3335463e62ee2b4b9d63f35232b278201a3cbe2227429dd5  frames/frame_37.png
7f37b2aba0b80f61b0d485a6b6724c1f0a898133008bacf1bd89c8ac79b4d3a4  frames/frame_38.png
0a5f6059c2aab546cf4a702218d8168514202d151b36615e23e51c1dc27247d4  frames/frame_39.png
52c96969b8af7c7d0d4d4895029b21d8fd0789d6fc97dee0a3c7bf489475162d  frames/frame_40.png
959eb9a09751b3608be5a1519959f481b5eebc87613b4409ec9da5a656704afd  frames/frame_41.png
573209ea3f9bb8fb56d8864348851aee8201539b801a33689ff766c0de0ddf02  frames/frame_42.png
49f7b5a3d9de6a49c58a6f288187b759f8935f3015342c00b013a95d997003b6  frames/frame_43.png
887d9f1c1e13fee5652169a76bca99d18dd7c220a7b59370203b6e030cfad79e  frames/frame_44.png
8100b5a78f81bea8a4cb1d06d06a3dacd07e9816e7dffdf2d1645cce2367486e  frames/frame_45.png
64762c2bf8a4638d455bc7d3ca827d3d6426918a2ce3308a741e455c078f566e  frames/frame_46.png
1f74a59ba1757c08c6138ecb60c38b00b375823da742f02356ca68e481653bda  frames/frame_47.png
c65faa12e7ca88a02f9df4df2f57a56dcae8ceefde75cbc3d010ec6557efe868  frames/frame_48.png
0577c736f2e1dd0739fc1648f775f55dbf466e95db5cf576174dba93e4fe67b7  frames/frame_49.png
36c489315da233aa5294470a5e728d7013231a51204e208c9f061d656792850c  frames/frame_50.png
6c20fa0ff38dac05e7a8c8f1490d591443cdf41bee5e4666f2cecf17fd93df45  frames/frame_51.png
55e8df82cbf755f27dcefa06c17f7f48b73ea9d612f07a9232b48e48727356b5  frames/frame_52.png
e09dcda3b70f0b655f551db1c55ce7b01712f01cb602e021447846d719c3d55c  frames/frame_53.png
9e6d503f27d1ebc27a0a5ba15f786fe6f3b46134c41b345cb03becd3fd0c73a6  frames/frame_54.png
adbc585aa2a6a1067ddf07cdf7fee926affaa1fdd0a94f1f9d18f174b5de0c35  frames/frame_55.png
9ae7e5b910a88bc7309137588ea7ea32bcba9e9ddd9a1699104643b76538bb2e  frames/frame_56.png
203fd1d1a96dd68b7ae57ade9e195905f02a09afe5f475267923c48193aa4e37  frames/frame_57.png
b07226f73e3438ecfcf5aa09f0244e1f2f481e57a4bad74240ee5c5279d69883  frames/frame_58.png
2f9120acbcd54e908888f46808727fd1a9fe8a91d08aea5d0f3f3688ed3af758  frames/frame_59.png
d97b93278365f33a955b23e2bdf204f4898a163020104db655bcbe70d7302a0f  frames/frame_60.png
871be6b43fd773dc9871a4cc7d85da854579dcc5c210c017c04475bc0bbe9ffa  frames/frame_61.png
dc9e47dd0d3eb6a8c345bc4b39a5a1feae0214e41df8aced0ec405d54db09cda  frames/frame_62.png
45a9df0f21662528cd91937bb370bc02cd32befb17416a465ef2678318f9adc6  frames/frame_63.png
1a3eec07ad2bcc90de68fb7e1b3cd473e325992e633438ba2fbcefc6d84098f4  frames/frame_64.png
8531b99e7537eb17019eddb481531fe51a78a2566f8d15966a540cd1ebdbd6a4  frames/frame_65.png
d9d744f0c7f5d8761ba35e0d0a9c69f6ec7074e27780c662c0f8511a68ec1fb4  frames/frame_66.png
cc3c10083edec7b04111252bac7796529fada216b6fba766b1657ba9ee94c75e  frames/frame_67.png
ea24ad0862e0c9024e21d3005c0e660c169c98589d391e2954dc40c64ae24ae3  frames/frame_68.png
014e40b630a250a4f8852c9e4324144de50f02bb870ad916c91114cdaa4b9832  frames/frame_69.png
8c56ef146123d5f32f49ee7850cceeb12751d8c3f38e3e533dd61b89df415141  frames/frame_70.png
b5bf2a0b3153db34acf2f544fd7374cf6c0a9a86c0dae6f90ee92927ce6ab073  frames/frame_71.png
cbadd2f9ae72ac43e54c2f61e19f719750faf6fc17c2b11b59e5663a9b0f3a1d  frames/frame_72.png
2ccb793b34eb650e39f0d87d286daeb24c3a1b1f798b9ea6c97e433979d13953  frames/frame_73.png
7a783c4f29333562aa2ae30f77d4415ba762ff9412652ee15439f2a39cd21795  frames/frame_74.png
311ea6384bbd7702fb47d19b5321713812300170d389740c353b2d9bd7a7c013  frames/frame_75.png
684ce44388c53583ab98ee5e670fc6fff1b23b84995624652ee6c4b2ea5350f6  frames/frame_76.png
9522eb14daccfc3bb2b60e235bec7ce0b6288d25b130a4a9c13b7259fea2749e  frames/frame_77.png
dbf854c6d2e9b0189d26916cf33a14217c6a66d49083b50e464dfe7bc8f583f9  frames/frame_78.png
1e754a091f0da0cd156f4b382d9ed0b37c6a54f17bf8a91abb2f0e0d61864ca8  frames/frame_79.png
4440d90b8a5b3ab7dc701f701d9c2d591fcc92bc202aa9c169324ae423438aa2  frames/frame_80.png
5c12b40d0baafb337f240b2e6d3d389d7cd6ca8143b17f82b682f9261ec34cd8  frames/frame_81.png
f5766b6d4d1f9924e4dd515a9b1a22f8d315154a41e2603543bb180fec1ec017  frames/frame_82.png
bc7da2cf5506fe5875a013efb9b0a615075862f3bec745962b8dba72359ee375  frames/frame_83.png
52772545354013ab3430985c67b2bb41c3a76d7f9741ea19e5edf28a1dfb6ba5  frames/frame_84.png
8745222e09a7ffdc8af408371def5790f3062baf407f852e4ffc8657618d845b  frames/frame_85.png
740da90c7a90edb233c428d22a227f20858fefc5c3a7d5328b47410fc2132528  frames/frame_86.png
f3b4610a5bc9e6421a58a2eb33645cd8b112bd37fe73365c5ac63f1a56ad201c  frames/frame_87.png
08e8333729cf39727801be2fbc4be571591fd7031c4d24b1e4b8c30fa0113e98  frames/frame_88.png
16b4f84765438b5f85f0fb729f21a2b0eeffa2e3f9699b4eab8407fffef4dc4f  frames/frame_89.png
d74047bfe522ba144a2748ef23663c4758cf284b59842739e541988f1026d3f7  frames/frame_90.png
fc5048962b9c39f0fa8a4a664f2fea6139caeadedd00c8e762994acc4fa16e75  frames/frame_91.png
e436307f74a7caa9e3212245202cdf647089b2baf5af88c22123541f1ba295cc  frames/frame_92.png
65f1cfb25730d30a4718f31dc1805b21302d5bfb637df0e916fa770bc8c0cb84  frames/frame_93.png
98ec470477c7a0dad03047b8785291c9572c049b81f8bd7ff874f64d5c939222  frames/frame_94.png
580a352f3c4c9cb585483afc4166caae6afc9a3bb288051b6e40432a68d3a047  frames/frame_95.png
39fa8993669088f21f6b3311a8e9ae454907c2ce4bfab6d8b1b4cc7527057fec  frames/frame_96.png
8c2974b56b716fdb2580c12f3e437b9ca09968c6869378d8a1c86dbf936a1029  frames/frame_97.png
0b67953b20c1f69e50d82a424e6818984d65c089f48714bc360b16f8274f64de  frames/frame_98.png
a5c028c6eb72266ce5e7322c32593d09dac56bd52e1a47dda034f90122e76e3a  frames/frame_99.png
c371c2ecb2831f554faed60317ee8505e3cfb59bdf837fda7d798944d302e408  frames/frame_100.png
7836df468562e1eeb3c9e19f4ba042d02503c1f810bf300c1874e4c876260198  frames/frame_101.png
20d32f5295636f0f92f4867b42f7b37824e4ceaf070479816f40336a04a70612  frames/frame_102.png
27597692a29a6b2505ad72db7cc903377192312498bdfa8c4430054fc89d29a3  frames/frame_103.png
8c24f5f9a303a2ac594bee48d4287042272be532dca231ec43b22e87ad69eea9  frames/frame_104.png
c535865009912a39d936ed778c5a45cf365fdae5716d6a0e6ab542b1134b19ed  frames/frame_105.png
b49c4f95c1eb66b295dabf8c8f9284497a5162020dd7895c454edd0612134eac  frames/frame_106.png
89de42ecc48d2d91228d2cddf233421465c50207fb865261becbd4b07a496c4d  frames/frame_107.png
7e79e0721186c85a2b05baa2be7fac8813ffa19cd909575bb97adc744c428c7e  frames/frame_108.png
423f7c718fdc30783d16c856f24745a2e552ee645d31feaca25dedf1e607cc45  frames/frame_109.png
59bf208fa96814d30c412a2e7ada19559626d59e1d4a56006989935582c1973e  frames/frame_110.png
6d708c1a553b2432ec13a8e1ee99dd005c0b084405524f7e508e6b87d7f694b1  frames/frame_111.png
8999cf649deba2072864145f8a8c7304e75be408634a6b9a893b7b01f527bbb9  frames/frame_112.png
dae2dbcdc6f579d4ad20b0e228959398d9fa0d53f5e3309476238e486637e1ef  frames/frame_113.png
27440e4f9fa7850c1d293c2bb4590fa00691d87225b79d4afbc3e95e9987a6e1  frames/frame_114.png
ce45cda3b1716f99864068ff7f5e16aa8bc0018dbc7a3946e3912968da740c08  frames/frame_115.png
9332e6670b22bf5bc6818212bbb496a930fec6a373ba2cf5a5195a79d191a6a2  frames/frame_116.png
f43747c0b7688f0ac0097047273b3f4847b69f845233af578947a136dda22968  frames/frame_117.png
28ae9383707f62aa06e87636506a8cf38686dd834b352958b052f1e442ef6d69  frames/frame_118.png
62924addc9996ede675d693a5c8c0d27a32603a3b046dbc218a69776394a9aa1  frames/frame_119.png
6c299eeb506eaf7278fc487fa246e17d860787e19f78e512aca5b8238f100238  frames/frame_120.png
23d30c959b7097835e1096dfb48ee7fe2ec7f854a5e214de89bdcf0d41eb8d13  frames/frame_121.png
4374972194a6be5a31896dc7aeae612941fc9d8235ae4f5d874bfedbb9b4b666  frames/frame_122.png
5e4a9f5da8b10ccbbe8472243b06b7987d1bb6b996984daa8335aeb551021e8d  frames/frame_123.png
85ffde066f86c75a62a90954d0d7d9e71c85f8f81b2a7db0041455a6fa34cfa3  frames/frame_124.png
ee9a71f3a603eb4337b985e9873c8a9409289694d8e79be3d98ae13e9c5b9d13  frames/frame_125.png
9ac1c4e1d16cd99a8be78b2c8dd579527cfaf25bc7043014b60770158555c30a  frames/frame_126.png
9cee301c83260d1e10ac7192ad6c8b70a4ae7cf4823fb4b3ccc58ba77daf0648  frames/frame_127.png
92e124be10ad8a9841ca81e14dfe03335687e2aae3d515a0e1230996a16ae235  frames/frame_128.png
568fc7d2f4e09e63486af3b563ce19fdcdfb124a8c65b14405cd6a2a975f7554  frames/frame_129.png
b070aacc558eafede5731c8ee001dacaa0537aa09b287fb6075c8db8e9eaf5d9  frames/frame_130.png
dc9e2fad1b50008a938a76a64dad59fd9365ff194f1a6c75836eaa40aef51666  frames/frame_131.png
b7f11f5a430d7bb4c1e4e1246bdaeaed4603830849e61b01e77814d72c1b52a8  frames/frame_132.png
f9c97525d1e889d31d503f43247951ec06315d89f1f562b2386d2ef0199f1e79  frames/frame_133.png
922b86669155ca7e630d42be91de3672aad0afeb8b5dd5590848d04ba21c81d3  frames/frame_134.png
eb5e8ebd7cf880530b180618826f6c97ca889c83f828705a8561182e5564ff71  frames/frame_135.png
c0bd4908373b112abd3aaa206a5d09d99de8ffbbafbd0f1ce3937386508c8c97  frames/frame_136.png
af46feb726dc74fd0984f8b506e2452f6b83eac8c9d4fb2a32d83e85b3fca705  frames/frame_137.png
9b853aa6f8a411f459da9f42fd991a3b3867006cbb778f890ff7d96bcd9e3b17  frames/frame_138.png
2d67792cf8c5890cae39769b51422e81d3e1d572a9378c0b937b02ae4a42bd36  frames/frame_139.png
ae3dec4d14e14d529c7581d115ffebf568b068faebdd53bb530cee4950934f11  frames/frame_140.png
3afd10caea08e5abc50caf33de16deed8a6680836bab214ed59efa10a5b7e938  frames/frame_141.png
a9015020d69e7e1e7e5080d46f63a2e33b7d613836c8b424b1b35dc0df3444f0  frames/frame_142.png
91cf5a229d337a676b64a8dbbd39a7baaa68dada84bc0fee189866bec28f3c3f  frames/frame_143.png
4d4232c3fe6cdb7242d0b440a7399a92fa87aac5b59c1fd21aa0b2076a0a37c5  frames/frame_144.png
065da8a47264672e3c0f482ac8a3d1c22e302f1b2eae50f90220b5ac3239dd08  frames/frame_145.png
7ebaa6266bc24fa4731cf216c80112d7ba7dd249d5507719c43356f85e03e8aa  frames/frame_146.png
4a3784c9b3eb4cd5f29a7c3f1541e75900a48bf7d93f5fe191206f5e95b86ac9  frames/frame_147.png
3e9e7c1d3430b52e81cb13dd49f406d0cd43d6ea965b2f2e3515c6b9dfa1bcf8  frames/frame_148.png
78427a398b50a3beba6666e1a4f4d52389d86ce3c5ef8877ea4710172958e712  frames/frame_149.png
473aa841dfd4d23e783c2af99c345b9b61e681d32800c489b3b98558456eb8e1  figures/trajectory.png
~~~

</details>

### Step 1 — 轨迹发现与读取

- [x] 依次使用上游显式传入路径、配置指定路径、唯一候选文件。指定文件缺失时报错，不回退到其他历史结果。
- [x] 复用 02 的基础记录解析，读取每个 MODEL 中的 FRAME_ID 和 Cα，接受空白或 A 交替位置标识。
- [x] 按残基键排序重排坐标，检查重复帧、残基缺失、残基名称变化、非有限坐标和未闭合模型。

**验收**　NP5 输出帧号 0–149、坐标形状 (150, 414, 3)。找不到文件或自动发现多个候选时列出查找位置及候选路径。

#### Step 1 检查结果（2026-12-14）

[trajectory.py](../../src/figures/trajectory.py) 的 `find_trajectory` 优先使用上游 `trajectory_path`，其次使用配置传入的 `specified`。相对路径按项目根目录解析。两者均未提供时，只在 `outputs/analysis/trajectories/` 递归搜索唯一的 `*_trajectory.pdb`，也可传入独立的搜索目录。指定文件缺失时直接报告该路径。自动发现失败时报告搜索范围，多份候选时逐行列出路径。

02 与 03 共用 [pdb_records.py](../../src/pdb_records.py) 解析 REMARK 950 和 Cα 固定列。03 的 `read_trajectory` 按 FRAME_ID 和（链、残基号、插入码）升序返回原始帧号、Å 坐标和残基键，兼容原 Notebook 的三项返回值。传入 `with_residue_names=True` 可额外取得同序残基名。短轨迹无需 02 的相机或 CC 字段。02 仍校验完整投影审计元数据。

**真实数据**　在 Windows 的 `.venv/step15`（Python 3.10.22、NumPy 2.2.6）只读核对以下三份文件。每份分别与 03 原 Notebook 单元 4 及 02 审计读取器比较，帧号、残基键与坐标逐元素相等，最大坐标差 0 Å。三份均为帧号 0–149、坐标形状 `(150, 414, 3)`，414 个残基名与 Step 0 的指纹一致。文件哈希符合冻结记录，修改时间未变。

| 输入 | 坐标 SHA-256（沿用 Step 0 字节规则） |
|---|---|
| Step 0 历史归档 `cryostar_2cceb4838820/cryostar_trajectory.pdb` | `84a899ddd0079d597563bdae34bd744d0229a3652c8d08137aeb495ccab24f37` |
| 默认发现的 `outputs/analysis/trajectories/cryostar_55605d10a475/cryostar_trajectory.pdb` | `8805fd9043ff0b732eb1a7ac3b2e8949374ded6d7536711b4f6fb11bd58eaed2` |
| 02 独立环境 `outputs/step15/trajectories/cryostar_55605d10a475/cryostar_trajectory.pdb` | `8805fd9043ff0b732eb1a7ac3b2e8949374ded6d7536711b4f6fb11bd58eaed2` |

**专项测试**　执行 `python -m pytest tests/test_figures_trajectory.py tests/test_analysis_trajectory.py tests/test_analysis_validation.py -q -p no:cacheprovider`，使用独立临时目录。新增 22 项 03 测试和 19 项既有 02 轨迹与审计测试均通过，共 41 项，无跳过，耗时 1.86 秒。覆盖路径优先级、缺失和歧义、非连续与乱序帧、单帧、交替位置、插入码、跨链重排、缺失或重复记录、残基变化及非有限坐标。仅 1 条 AnyIO 插件弃用警告。

### Step 2 — 结构域识别

- [x] 将两个结构域的链与闭区间配置化，按残基键生成布尔掩膜。
- [x] 检查结构域非空且不重叠，按其他、RRM1、RRM2 映射为 0、1、2。

**验收**　对照原 Notebook 的残基清单逐项比较，覆盖端点、错误链、空区间及重叠区间。

#### Step 2 检查结果（2026-12-14）

[domains.py](../../src/figures/domains.py) 的 `domain_mask` 按链号及残基编号闭区间生成布尔掩膜，保留区间内全部插入码。`identify_domains` 通过 `rrm1` 和 `rrm2` 参数分别接收（链号，起点，终点），按输入顺序返回两组掩膜和整数标签。区间倒置、未命中残基或同一残基同时属于两域时均报错。YAML 接入留至 Step 9。

在 `.venv/step15`（Python 3.10.22、NumPy 2.2.6）只读核对 Step 1 的三份轨迹。每份均含 150 帧，共用 414 个残基键。用 03 原 Notebook 单元 2、4、7、9 中的参数、读取及分类逻辑对照，三份轨迹的残基键、两组掩膜及标签均逐项一致，重叠数为 0。

| 类别 | 标签 | 残基数 | 含端点的范围 |
|---|---:|---:|---|
| 其他 | 0 | 270 | X 链 1–103、177–191、263–414 |
| RRM1 | 1 | 73 | X 链 SER 104 至 LYS 176 |
| RRM2 | 2 | 71 | X 链 LYS 192 至 PRO 262 |

三份标签按残基顺序转为 uint8 后的 SHA-256 均为 `6d3c5d040313507a458c8d992e1826cbf6b0245efea4ada0b655e2cf1396b6a1`。执行 `python -m pytest tests/test_figures_trajectory.py tests/test_figures_domains.py -q -p no:cacheprovider`，新增 10 项结构域测试，覆盖端点及相邻位置、插入码、跨链同号、单残基、错误链、无命中、倒置、非法边界及端点重叠。与既有 22 项读取测试合计 32 项通过，无跳过，耗时 0.37 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 3 — 主链连接

- [x] 仅连接同链连续残基和合法的连续插入码。
- [x] 测试跨链、跳号、插入码、缺失连接和单残基情况。

**验收**　原轨迹的连接边索引与 Notebook 相同，缺失区域不出现跨越连线。

#### Step 3 检查结果（2026-12-14）

[domains.py](../../src/figures/domains.py) 的 `backbone_edges(keys)` 返回一维整数数组，每个索引 i 表示连接第 i 和 i+1 个 Cα。仅检查同链相邻键。允许编号递增 1 且下一残基无插入码，或同号下从空码到 A、再按连续字母或数字连接。额外排除字符编码相邻的标点，例如 Z 到左方括号。空列表和单残基返回空数组。

在 `.venv/step15`（Python 3.10.22、NumPy 2.2.6）只读核对 Step 1 的三份轨迹。每份 150 帧共用 414 个残基，连接边均为 413 条，起点索引 0–412，与 03 原 Notebook 单元 4、7 的结果逐项相同。索引按小端 int64 转为字节后的 SHA-256 为 `93e8459ff67eca081698277e3eb00ca7e8ae5cce82e24daf6a7c5a381545dc5f`。

在内存中移除 X 链 101–105 号残基后，三份轨迹均剩 407 条边，100 与 106 之间无连线，与原函数一致。执行 `python -m pytest tests/test_figures_trajectory.py tests/test_figures_domains.py -q -p no:cacheprovider`，新增 10 项主链测试。合计 42 项通过，无跳过，耗时 0.36 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 4 — 公共正交视角

- [x] 独立实现第 2 节的基底、退化处理、符号约定和跨帧显示范围。
- [x] 以固定输入对照原实现的坐标、深度和显示范围，检查所有帧使用同一变换。

**验收**　同一数值环境下使用 `rtol=1e-12, atol=1e-12` 核对投影和范围；基底正交、右手且全部结果有限。另测中心重合和共线样本。

#### Step 4 检查结果（2026-12-14）

[camera.py](../../src/figures/camera.py) 的 `common_view(xyz, rrm1, rrm2)` 仅从已排序的首帧确定原点与右手正交基底，按第 2 节处理双域中心重合、共线退化及 SVD 符号。所有帧共享同一变换，返回平面坐标、深度和统一半幅。半幅仅取决于全部帧的 x、y 极值，保留 1.06 倍边距与下限 1 Å。

在 `.venv/step15`（Python 3.10.22、NumPy 2.2.6）只读对照 03 原 Notebook 单元 7。三份轨迹各 150 帧、414 个 Cα，投影全部有限。按首帧基底逐帧独立计算，与整批结果在指定容差内一致。表中误差均为最大绝对差，正交误差取基底转置乘基底与单位阵之差。

| 输入 | 统一半幅（Å） | x、y、深度及半幅与原函数的误差 | 正交误差 | 行列式 |
|---|---:|---:|---:|---:|
| Step 0 历史归档 | 87.79371156793682 | 0 | 2.22 × 10⁻¹⁶ | 1.0000000000000002 |
| 02 正式输出 | 87.79383809464338 | 0 | 1.11 × 10⁻¹⁶ | 0.9999999999999999 |
| 02 独立环境输出 | 87.79383809464338 | 0 | 1.11 × 10⁻¹⁶ | 0.9999999999999999 |

执行 `python -m pytest tests/test_figures_trajectory.py tests/test_figures_domains.py tests/test_figures_camera.py -q -p no:cacheprovider`。新增 13 项测试，覆盖中心重合、共线、全部坐标重合、极小中心偏移、跨帧运动、深度不影响半幅和异常输入。合计 55 项通过，无跳过，耗时 0.41 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 5 — 单帧渲染

- [x] 把每条主链边在中点分成两段，按各端点所属结构域着色。
- [x] 线段与 Cα 一起按平均深度稳定排序，保留白底、圆形端点和等比例坐标。
- [x] 保留结构域内外线宽 0.82 / 0.45、Cα 宽度 1.58 / 0.76，返回 RGB 图。

**验收**　固定归档 PDB 的第 0、75、149 帧与原绘制结果对照，检查配色、遮挡关系、尺寸和边缘裁切。

#### Step 5 检查结果（2026-12-14）

[rendering.py](../../src/figures/rendering.py) 的 `draw_frame(points, domains, edges, limit)` 使用 Agg 在内存中绘制单帧，返回 Pillow RGB 图像。默认沿用第 2 节配色、300 DPI 和 1.40 英寸面板。两段主链各自按端点着色，与 Cα 一起按平均深度稳定排序。同深度保留原顺序。

**归档对照**　确认输入 PDB 的 SHA-256 与 Step 0 相同。在 `natcomm_env`（NumPy 2.4.6、Matplotlib 3.11.2）和 `.venv/step15`（NumPy 2.2.6、Matplotlib 3.10.9）分别对照原 Notebook 的单帧函数和只读归档 PNG。两环境结果相同，均为 420 × 420 RGB，差异像素数和最大通道差均为 0。白边按最外侧非白像素到画布边缘的距离计算，三帧均无裁切。

| 原始帧号 | 纯色像素数（灰 / 蓝 / 橙） | 四侧白边像素（左 / 右 / 上 / 下） |
|---|---|---|
| 0 | 1620 / 1131 / 997 | 129 / 78 / 87 / 159 |
| 75 | 1592 / 1073 / 806 | 134 / 117 / 93 / 156 |
| 149 | 1700 / 1124 / 951 | 139 / 75 / 12 / 141 |

**孤立残基**　合成样本发现 Agg 默认像素吸附可能使表示孤立 Cα 的极短线段消失。仅为无连接边的 Cα 关闭吸附，按连续深度顺序分批绘制。此项与原函数在孤立残基上的显示可能不同。已复核上述三帧，归档画面不变。

**专项测试**　执行 `python -m pytest tests/test_figures_trajectory.py tests/test_figures_domains.py tests/test_figures_camera.py tests/test_figures_rendering.py -q -p no:cacheprovider`。新增 16 项测试，覆盖中点分色、线宽、等比例、交叉遮挡、同深度顺序、孤立残基、面板参数及异常输入。合计 71 项通过，无跳过，耗时 0.82 秒，仅 1 条 AnyIO 插件弃用警告。未写入帧图或来源元数据。

### Step 6 — 全量渲染与来源校验

- [x] 按原始帧号渲染全部帧，写入隔离的临时目录。
- [x] 按原算法用 PDB 字节、结构域、配色、DPI、面板尺寸和 `orthographic-v1` 计算 RenderID。修改绘图算法时同步升级版本标识。
- [x] 每张写入 FrameID 与 RenderID，回读验证后再发布。只按当前帧清单组图，排除历史残留。

**验收**　150 张逐帧 PNG 全部可解码，均为 300 DPI，元数据与输入一致。模拟中断时不发布不完整的新图集。

#### Step 6 检查结果（2026-12-14）

[rendering.py](../../src/figures/rendering.py) 的 `render_frames(trajectory_path, frames_dir)` 从 PDB 读取原始帧号，返回 RenderID 及本次帧号到路径的有序映射，供后续组图使用。两份真实轨迹均沿用 `orthographic-v1` 签名。含孤立 Cα 的轨迹使用 `orthographic-v2-isolated`，标识 Step 5 对孤立点像素吸附的修正。

在 `.venv/step15`（Python 3.10.22、NumPy 2.2.6、Matplotlib 3.10.9、Pillow 12.3.0、Agg）独立渲染两份输入。每套均为原始帧号 0–149，150/150 张 PNG 可解码，RGB、420 × 420，标称 300 DPI，实际读值为 (299.9994, 299.9994)。FrameID 与文件名一致，两个 RenderID 分别匹配 Step 0 冻结值。

| 输入与隔离输出 | 耗时 | RenderID |
|---|---:|---|
| 历史归档 → `outputs/figures_step6/archive/frames/` | 4.16 秒 | `f9f16dbe1e7d34a22ecd5a6a3960106da8013d5ac8acdb840209ca92200037a3` |
| 02 正式轨迹 → `outputs/figures_step6/current/frames/` | 4.00 秒 | `644c65577da8ceeb4eaafdb3641146662a57c0c72b4eca2dec030d0bca8f893e` |

历史轨迹重绘结果与只读归档的 150 张 PNG 逐字节一致，RGB 差异像素总数为 0。新轨迹使用独立目录和签名，不与历史轨迹混用。

**中断保护**　先在同一文件系统的临时目录写完整套图，再逐张解码、检查尺寸和元数据，并复核输入 PDB 未变化。通过后才切换目录。模拟第二帧中断时未发布新目录；已有图集遇到渲染中断、元数据缺失、输入变化或目录切换失败时原内容均保持不变。成功更新时移除过期帧图，保留无关普通文件。未模拟断电或操作系统强制终止。

执行 `python -m pytest tests/test_figures_trajectory.py tests/test_figures_domains.py tests/test_figures_camera.py tests/test_figures_rendering.py tests/test_figures_frames.py -q -p no:cacheprovider`。新增 [17 项测试](../../tests/test_figures_frames.py)，包括稀疏帧号、签名变化、回读校验、历史残留及失败恢复。合计 88 项通过，无跳过，耗时 1.51 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 7 — 代表帧选择

- [x] 实现默认等间距选择和用户指定原始帧号两条路径。
- [x] 测试单帧、短轨迹、稀疏帧号、非法数量、重复或缺失帧号。

**验收**　150 帧默认返回 `[0, 37, 75, 112, 149]`。不足五帧时不重复补帧。

#### Step 7 检查结果（2026-12-14）

[assembly.py](../../src/figures/assembly.py) 的 `choose_frames(ids, count=5, requested=None)` 在排好序的帧序列上等间距选取位置，按 `floor(position + 0.5)` 取整后映射回原始帧号。显式帧号优先，校验非空、整数、唯一且存在后升序返回。不会修改调用方的输入。

在 `.venv/step15` 中读取 Step 6 两套 PNG 的 FrameID，均为 0–149，默认均返回 `[0, 37, 75, 112, 149]`，指定 `[149, 37, 0]` 均返回 `[0, 37, 149]`。两套输入分别遍历 count 1–151，另用长度 1–150 的稀疏序列逐一验证默认及显式选择，全部与 03 原 Notebook 单元 11 一致。

执行 `python -m pytest tests/test_figures_trajectory.py tests/test_figures_domains.py tests/test_figures_camera.py tests/test_figures_rendering.py tests/test_figures_frames.py tests/test_figures_assembly.py -q -p no:cacheprovider`。新增 [26 项选帧测试](../../tests/test_figures_assembly.py)，覆盖单帧、短轨迹不补帧、乱序与稀疏编号、半数进位、非法数量、布尔值、重复及缺失帧号。合计 114 项通过，无跳过，耗时 1.53 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 8 — 横向轨迹图组装

- [x] 读取所选 PNG，逐张核对 FrameID 和 RenderID，发现缺失或不匹配立即报错。
- [x] 使用原面板间距 0.035 英寸、边距 0.04 英寸、额外高度 0.48 英寸。顶部放图例，底部标原始帧号，沿用 DejaVu Sans。
- [x] 写入 FrameIDs、Source 及 RenderID，以临时文件保存并验证后替换正式结果。

**验收**　默认 PNG 为 2166 × 564、300 DPI，蓝色 RRM1 与橙色 RRM2 标识正确，五帧顺序及来源可回读。

#### Step 8 检查结果（2026-12-14）

[assembly.py](../../src/figures/assembly.py) 的 `assemble(picks, frames, trajectory_path, output_path)` 根据 PDB 和绘制参数复算来源签名，仅从 Step 6 的路径映射读取所选帧。逐张检查 FrameID、RenderID、尺寸、模式及 DPI。临时组合图回读后比对像素和来源字段，确认 PDB 未变再替换目标。

**真实输入**　分别使用 Step 6 的归档重绘与 02 新轨迹帧图，按 Step 7 选择原始帧 0、37、75、112、149。两套结果均为 RGB、2166 × 564、300 DPI（读值 299.9994），顶部蓝色 RRM1、橙色 RRM2，底部按序显示帧号。回读 `FrameIDs=0,37,75,112,149`、`Source=cryostar_trajectory.pdb`，RenderID 分别与 Step 6 两套签名一致。

| 环境 | 两套图分别与同环境原 Notebook 单元 12 对照 | 归档输入的组合图与历史 PNG 对照 |
|---|---|---|
| `natcomm_env`，Matplotlib 3.11.2 | 两套均 0 差异像素 | 逐字节相同，SHA-256 为 `473aa841dfd4d23e783c2af99c345b9b61e681d32800c489b3b98558456eb8e1` |
| `.venv/step15`，Matplotlib 3.10.9 | 两套均 0 差异像素 | 8,928 个差异像素，最大通道差 255。原函数在此环境同样出现该差异，未单独定位至具体依赖 |

项目环境结果位于 `outputs/figures_step8/{archive,current}/figures/trajectory.png`，原环境结果位于 `outputs/figures_step8/natcomm_env/{archive,current}/figures/trajectory.png`。归档只读。

**专项测试**　执行 `python -m pytest tests/test_figures_trajectory.py tests/test_figures_domains.py tests/test_figures_camera.py tests/test_figures_rendering.py tests/test_figures_frames.py tests/test_figures_assembly.py -q -p no:cacheprovider`。新增 9 项组装测试，覆盖五帧、单帧、缺图、坏图、错帧、混用渲染来源、PDB 改动、输出元数据损坏及写入中断。失败时原结果未被覆盖。共 123 项通过，无跳过，耗时 2.97 秒，仅 1 条 AnyIO 插件弃用警告。

### Step 9 — 参数配置化及命令行

- [x] 新增 `figures` 配置段，包含 `trajectory_pdb`、两个结构域、配色、DPI、面板尺寸、`n_show` 和 `show_ids`，默认值沿用第 2 节。
- [x] 独立运行时允许显式路径；未指定时在 `outputs/analysis/trajectories/` 中查找唯一的 `*_trajectory.pdb`。
- [x] 接入统一入口，记录轨迹来源、总帧数、实际选帧及保存路径；失败返回非零退出码。

**验收**　独立绘图只读取指定轨迹，无需执行 01 或重新训练 02。多份轨迹并存时显式选择有效。

#### Step 9 检查结果（2026-12-14）

新增 [figures.yaml](../../configs/figures.yaml) 与 [run_figures](../../src/figures/pipeline.py)，从 [main.py](../../main.py) 按配置段调用。独立运行按命令行 `--trajectory-pdb`、配置 `figures.trajectory_pdb`、唯一候选的顺序选取输入。完整流程优先接收 02 本次返回的 CryoSTAR 路径。

在 `.venv/step15` 执行 `python main.py --config configs/figures.yaml`，退出码 0。只运行 03，读取 `outputs/analysis/trajectories/cryostar_55605d10a475/cryostar_trajectory.pdb`，记录 150 帧、选帧 [0, 37, 75, 112, 149]、RenderID 和输出路径。结果位于 `outputs/frames/` 和 `outputs/figures/trajectory.png`。

运行 `python -m pytest tests/test_figures_pipeline.py tests/test_cli.py -q`，6 项通过。临时目录内两份候选并存时，显式指定有效，未指定返回 1 并保留原组合图。另验证配置路径、上游优先和失效路径报错。

### Step 10 — 精简 Notebook

- [x] 保留结构域和视角说明、配置加载、轨迹摘要、单帧预览和组合图展示。
- [x] 移除硬编码路径和重复计算，复用公共函数，确保在项目根目录和 notebooks 目录启动均可运行。

**验收**　新内核从头执行成功，同一输入和环境下选帧、图片与 CLI 一致。

#### Step 10 检查结果（2026-12-14）

[03_plot_figures.ipynb](../../notebooks/03_plot_figures.ipynb) 从 14 个单元精简为 3 个 Markdown 和 3 个代码单元。保留结构域与公共视角说明、轨迹统计、首帧预览和组合图回读，调用 `load_config`、`run_figures` 等公共函数。原五帧示例说明和单帧附件由本次轨迹实测预览代替，原版定位见 Step 0，前文单元编号均指精简前版本。

在 `.venv/step15` 使用 `nbclient.NotebookClient` 分别以项目根目录和 `notebooks/` 为工作目录，用两个新内核从头执行。两次均通过 nbformat 校验。150 帧、每帧 414 个 Cα，RRM1 / RRM2 各 73 / 71 个，组合图选帧 0、37、75、112、149。两次的 150 张帧图及组合图逐文件 SHA-256 均与 Step 9 CLI 输出相同。

### Step 11 — 自动化测试与图像回归

- [x] 使用人工多模型 PDB 和临时 PNG 测试输入异常、视角、绘制、元数据和文件保护。
- [x] 固定原始 PDB，比较原实现和抽离实现的全部逐帧图及组合图。
- [x] 使用 02 重算结果独立完成第二轮渲染，区分上游坐标变化与绘图差异。

**验收**　按第 5 节分别记录两轮结果，测试不覆盖归档文件，缺失外部参考时不得将跳过计为全量通过。

#### Step 11 检查结果（2026-12-14）

新增 [全量回归测试](../../tests/test_figures_regression.py)。将 `DYNACHRON_FIGURES_REFERENCE_DIR` 设为 `D:/Data-DynaChron/results`，用 Git 读取 Step 0 原 Notebook 的固定 blob，校验 SHA-256 后仅取原定义及内存计算部分。复测需保留该 Git 对象和 Step 12（02）生成的新 PDB，历史输入只读，新图均写入临时目录。未设置参考目录时两项测试会跳过，不能计为全量通过。

在项目独立环境以 Agg 运行 `python -m pytest` 及 `tests/test_figures*.py` 对应的全部测试文件，127 项通过，0 跳过，23.61 秒，1 条 AnyIO 插件弃用警告。合成样本覆盖输入错误、退化视角、遮挡、来源冲突、文件缺失与中断保护。在原环境另运行 `python -m pytest tests/test_figures_regression.py -q -s`，2 项通过，17.78 秒。

| 输入 | 两个环境内各自对照原实现 | 历史 PNG 比较 |
|---|---|---|
| 历史 PDB | 150 张帧图及横图均 0 差异像素，半幅 87.79371156793682 Å | 两环境 150 张单图均逐字节一致。原环境横图 SHA-256 一致，项目环境横图 8,928 个像素有差异，最大通道差 255，与 Step 8 一致 |
| 02 新 PDB | 150 张帧图及横图均 0 差异像素，半幅 87.79383809464338 Å | 使用新轨迹独立签名，与历史轨迹不做像素相等断言 |

两轮的帧号、结构域标签、投影坐标、显示范围、来源元数据及选帧顺序均通过，原函数与新函数的比较包括图例和帧号。

### Step 12 — 独立环境与 01–03 联调

- [x] 记录依赖、字体、后端、数据来源和运行命令，独立环境验证无界面导出。
- [x] 使用完整流程配置从原图、掩膜和结构库开始运行，直接传递本次生成的 CryoSTAR 轨迹。
- [x] 从空输出目录和已有历史结果的目录分别运行，核实不会误选旧轨迹或混用旧帧。

**验收**　完整流程交付 150 帧数据、重建轨迹、投影审计、逐帧图和最终组合图。开发日志附实测命令、路径、哈希与可核对结果。

#### Step 12 检查结果（2026-12-14）

- 在 `.venv/step15`（Python 3.10.22、CPU、Agg）设置 `DYNACHRON_FIGURES_REFERENCE_DIR=D:/Data-DynaChron/results`，执行 `python -m pytest tests/test_figures_end_to_end.py -q -s`，1 项通过，耗时 89.36 秒。该变量也启用 Step 11 的两项回归。另跑常规测试（排除三个阶段的回归文件和本端到端文件），322 项通过，耗时 31.51 秒，仅 AnyIO 插件弃用警告。
- 隔离目录仅放入代码、配置、NP5 原图及掩膜各 150 张和结构库，原始输入摘要 `6ad5ad5ad0210d52b91f1522d602b530a08f8d891f91b28bfa562bb3c0a5b5c3`。执行 `python main.py --config configs/pipeline.yaml`，空输出冷启动 58.48 秒。01 生成 (150, 64, 64) 数组，02 匹配 384 个方向、25 组各训练 20 步，CC 中位数 0.479633，PDB 回读 CC 中位数 0.481466，最大绝对 CC 误差 2.76063e-06。
- 独立执行 `python main.py --config configs/figures.yaml`，150 张单帧及组合图哈希均与冷启动一致。随后在隔离目录放入另一条历史轨迹、替换第 0 帧并加入过期第 999 帧。重跑完整命令复用匹配与 25 组训练缓存，03 直接收到本次 02 返回的路径。旧轨迹未改，过期帧已清除，151 个哈希全部恢复，逐帧 FrameID 和 RenderID 正确。
- 在实际项目根目录复跑完整命令，退出码 0，末行 `[Figures] Completed successfully.`。核对 `data/processed/np5.npz` SHA-256 为 `45e59ca78c0378a381194310582bd6a9d23be2e196e012f4b4c96642c2327add`。轨迹目录 `outputs/analysis/trajectories/cryostar_55605d10a475/` 含 `projection_check.npz` 和 `cryostar_trajectory.pdb`，PDB SHA-256 为 `09141a02facc583e069e753be6cb107ead1e3c1696745bcc4892bc948f0c1ac8`。
- `outputs/frames/` 共 150 帧，RenderID 为 `644c65577da8ceeb4eaafdb3641146662a57c0c72b4eca2dec030d0bca8f893e`。`outputs/figures/trajectory.png` 为 2166 × 564，选帧 0、37、75、112、149，SHA-256 为 `07e5aa778878ddedf747a432f0aff705a036cdeeb58b0c4f09d8c914196245a2`。跨环境历史组合图差异见 Step 11。

## 5. 回归策略与最终验收

- [x] **固定输入**　通过 `DYNACHRON_FIGURES_REFERENCE_DIR` 指定只读基准。固定同一 PDB、字体、后端和依赖，逐像素比较解码后的 RGB 数组，要求差异像素数为 0。文件哈希与元数据另行核对。
- [x] **环境差异**　若历史环境与当前环境不同，在当前环境用原 Notebook 重新渲染对照。报告历史图差异像素数及最大通道差，不因 PNG 压缩或字体差异掩盖绘制逻辑变化。
- [x] **新轨迹**　检查原始帧号、残基、投影坐标、共用坐标范围、帧文件和图例。不同输入 PDB 各自生成 RenderID，不要求与另一条轨迹的图像相同。
- [x] **异常路径**　损坏或缺失的 PNG、错误来源、重复帧、歧义轨迹和写入中断均有可复现测试。
- [x] **最终交付**　独立和完整命令均可运行，核对 150 张单帧图、默认五帧组合图及其元数据。

建议按 Step 分批提交，顺序为 `test: freeze trajectory rendering baseline`、`refactor: extract domain and camera geometry`、`refactor: extract trajectory rendering`、`feat: connect figure pipeline`、`test: verify end-to-end figures`。提交前分别检查差异，不自动提交。

## 6. 统一入口与交付约定

以下入口均已接通。现有 `demo.yaml` 继续只运行 01。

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
