# Image Classification Report

## Task Overview
We implemented an image classification pipeline using CIFAR-10 dataset. The goal was to compare a classic CNN (LeNet-5) with a lightweight modern CNN (MobileNetV2-like) on a constrained environment (6GB GPU).

## Methodology
- **Dataset**: CIFAR-10 (subset used for development/testing).
- **Models**:
  - **LeNet-5**: Classic architecture with 2 convolutional layers and 3 fully connected layers.
  - **MobileNetV2-like**: A simplified version of MobileNetV2 using Inverted Residual Blocks and Depthwise Separable Convolutions, optimized for efficiency.
- **Training**:
  - Optimizer: Adam (lr=0.001)
  - Loss: CrossEntropyLoss
  - Batch Size: 32 (adjustable)
  - Early Stopping: Patience of 3 epochs based on validation accuracy.
  - Device: CUDA (NVIDIA GPU)

## Observations
- **LeNet-5**: 
  - Simple structure, very fast to train.
  - Limited capacity, accuracy plateaus quickly on complex datasets.
  - Good for establishing a baseline.
- **MobileNetV2-like**:
  - Deeper but efficient due to depthwise convolutions.
  - Higher parameter efficiency compared to standard deep CNNs.
  - Better potential accuracy on CIFAR-10 than LeNet-5.

## Conclusion
The experiments demonstrate the trade-off between model complexity and performance. MobileNetV2 architectures offer a superior balance for modern applications, providing high accuracy with reduced computational cost compared to traditional deep networks like VGG or ResNet, while LeNet serves as a historical baseline.
