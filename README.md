# DynaChron

## 快速开始

### 安装

```bash
git clone https://github.com/NiuYiHao/TF-03-DynaChron-DrawIt.git
cd TF-03-DynaChron-DrawIt
conda env create -f environment.yml
conda activate dynachron
```

### 运行示例

- 请通过以下链接下载demo数据：<占位链接>

- 首次运行前需要完成的准备工作：<占位操作>

在项目根目录执行以下命令。

```bash
conda activate dynachron
python main.py --config configs/demo.yaml
```

成功后，终端会显示以下信息。

```text
[Preprocessing] Processing 150 frames
[Preprocessing] Target shape: (150, 64, 64)
[Preprocessing] Saved: data/processed/np5.npz
[Preprocessing] Saved: outputs/preprocessing_preview.png
[Preprocessing] Completed successfully.
```

打开 `outputs/preprocessing_preview.png`，可以看到原图、裁剪后的图、去噪后的图。
