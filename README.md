# ComparingCNNS: CNN 架构对比分析平台

本项目是一个基于 PyTorch 的深度学习实验平台，旨在对比分析不同卷积神经网络（CNN）架构在图像分类（CIFAR-10）和语义分割（PASCAL VOC 2012）任务中的性能差异。

## 1. 项目结构

```text
FinalCNN/
├── datasets/             # 数据集存放目录 (Git 忽略)
├── models/               # 模型定义 (VGG, ResNet, FCN, UNet) 及权重
├── utils/                # 数据加载与预处理工具
└── experiments/          # 实验脚本与报告
    ├── classification/   # 分类实验 (CIFAR-10)
    └── segmentation/     # 分割实验 (VOC 2012)
```

## 2. 数据准备

### 语义分割 (PASCAL VOC 2012)
数据应存放在 `datasets/` 目录下，结构如下：
- `datasets/VOCdevkit/VOC2012/`
    - `JPEGImages/`: 原始图像
    - `SegmentationClass/`: 语义分割掩码 (PNG)
    - `ImageSets/Segmentation/`: 训练/验证集划分文件

### 图像分类 (CIFAR-10)
训练时会自动下载并缓存至 `datasets/cifar-10/`。

## 3. 运行实验

在运行任何脚本前，请确保将项目根目录添加到 `PYTHONPATH`：
```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
```

### 3.1 语义分割实验 (Segmentation)

运行 FCN 实验（使用子集快速验证）：
```bash
python3 experiments/segmentation/train_segmentation.py --model fcn --subset 0.2 --epochs 5 --batch_size 8
```

运行 U-Net 实验（全量数据集训练）：
```bash
python3 experiments/segmentation/train_segmentation.py --model unet --subset 1.0 --epochs 20 --batch_size 12
```

结果可视化与量化分析：
```bash
python3 experiments/segmentation/visualize_results.py
```

### 3.2 图像分类实验 (Classification)
*(注：分类脚本位于相应目录下，使用类似参数运行)*

## 4. 实验报告

详细的实验对比分析请参阅：
- [语义分割实验报告](experiments/segmentation/Report_Segmentation.md): 包含 FCN 与 U-Net 的参数对齐对比、特征图可视化及混淆矩阵量化分析。

## 5. 主要特性
- **参数对齐分析**：在相近参数规模下对比不同架构的优劣。
- **细节保留分析**：通过跳跃连接（U-Net）与粗略上采样（FCN）对比细节还原能力。
- **可视化工具**：支持特征图热力图生成、预测掩码对比及归一化混淆矩阵。
