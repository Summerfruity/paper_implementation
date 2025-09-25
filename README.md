# 融合事件相机与3DGS的鲁棒场景去模糊重建

本项目是论文《融合事件相机与 3DGS 的鲁棒场景去模糊重建》的非官方实现。论文提出了一种新方法，将事件相机的高时间分辨率优势与 3D 高斯泼溅（3D Gaussian Splatting）的高效渲染能力相结合，并引入MLP,从运动模糊的图像中重建出清晰、高保真的三维场景。


## ✨ 核心贡献

- **事件数据增强去模糊**: 利用事件流捕捉动态场景中的高速运动和亮度变化，有效监督模型恢复在运动模糊中丢失的精细纹理细节。
- **高斯属性变换网络 ($F_\theta$)**: 引入一个轻量级 MLP 网络，根据观察视角动态预测和调整每个高斯椭球的缩放（scale）和旋转（rotation）属性。这极大地缓解了过拟合，显著提升了在新视角下的渲染质量和泛化能力。
- **高效训练与实时渲染**: 相比基于 NeRF 的方法，本方法将训练时间从数十小时缩短至 **1 小时以内**（在 RTX 4090 上），并实现了 **140 FPS** 以上的实时渲染速度。

## ⚙️ 环境配置

本项目基于 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 构建。请参考其环境要求进行设置，或直接使用提供的环境文件快速配置：

```bash
# 创建并激活 Conda 环境
conda env create -f environment.yml
conda activate gaussian_splatting
```

## 📂 数据准备

我们同时支持合成数据集和真实世界数据集。

### 数据集结构

请将您的数据集按以下结构组织：

```
|--data
  |--<scene_name>
    |--images          # (可选) 包含去模糊后的图像，用于COLMAP
    |--train           # 包含模糊的训练图像 (e.g., r_0.png, r_2.png)
    |--test            # 包含清晰的测试/验证图像 (e.g., r_0.png, r_1.png)
    |--sparse
      |--0             # COLMAP 输出
        |--points3D.bin
        |--cameras.bin
        |--images.bin
    |--events.pt       # 预处理好的事件数据
    |--transform_test.json
    |--transform_train.json
```

### 数据集下载与预处理

- **合成数据**: 我们使用了 [E2NeRF](https://github.com/iCVTEAM/E2NeRF) 提供的合成数据集。

- **真实数据**:
  1.  对于真实场景的模糊图像，需要先使用 [EDI](https://github.com/panpanfei/Bringing-a-Blurry-Frame-Alive-at-High-Frame-Rate-with-an-Event-Camera) 等方法进行初步去模糊。
  2.  将去模糊后的清晰图像输入 [COLMAP](https://github.com/colmap/colmap) 以估计相机位姿和生成稀疏点云。
  3.  根据 COLMAP 的输出和事件流准备 `sparse/` 目录和 `events.pt` 文件。

## 🚀 开始使用

### 训练

使用以下命令开始训练。脚本会自动加载事件数据并应用论文中提出的损失函数。

```bash
python train_BlurAndEvent.py -s <path_to_dataset> -m <output_model_path>
```

- `-s`: 数据集根目录 (e.g., `./data/lego`)。
- `-m`: 训练模型的输出路径 (e.g., `./output/lego`)。

### 渲染与评估

训练完成后，您可以使用 `render_novel.py` 和 `metrics.py` 来渲染新视角图像并评估其质量。

1.  **渲染新视角图像**

   该脚本会加载训练好的模型，并根据 `transform_test.json` 中的奇数帧位姿渲染新视角图像。

   ```bash
   # --skip_train 仅渲染测试集对应的新视角
   python render_novel.py -m <output_model_path> -s <path_to_dataset> --iteration 30000 --skip_train
   ```

   渲染结果将保存在 `<output_model_path>/test/ours_30000/renders_novel/` 目录中。

2.  **评估指标**

   我们的评估脚本会自动匹配渲染结果和数据集中对应的清晰真值（Ground Truth）图像，并计算 **PSNR, SSIM, LPIPS** 指标。

   ```bash
   python metrics.py -m <output_model_path>
   ```

   评估结果将以 JSON 格式保存在模型输出路径下。



## 致谢

本项目的代码实现大量借鉴了 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) 和 [E2GS](https://github.com/deguchihiroyuki/E2GS) 的优秀工作，在此表示诚挚的感谢。
