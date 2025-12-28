# Image Segmentation Report

## Task Overview
We implemented a semantic segmentation pipeline using the PASCAL VOC 2007 dataset. The goal was to compare FCN (Fully Convolutional Network) and U-Net architectures.

## Methodology
- **Dataset**: PASCAL VOC 2007 (subset used for development/testing).
- **Models**:
  - **FCN (ResNet50 backbone)**: Uses a pretrained ResNet50 encoder and a transposed convolution layer for upsampling. It learns to combine coarse, high-level information with fine, low-level information (if skip connections are added, e.g., FCN-8s, though we implemented a basic FCN-32s/FCN-ResNet variant).
  - **U-Net**: Encoder-Decoder architecture with symmetric skip connections. Explicitly concatenates high-resolution feature maps from the encoder to the decoder to recover spatial details.
- **Training**:
  - Optimizer: Adam (lr=1e-4)
  - Loss: CrossEntropyLoss (ignoring void class index 255)
  - Batch Size: 8 (constrained by memory)
  - Early Stopping: Patience of 3 epochs based on validation mIoU.
  - Transforms: Joint resizing, random horizontal flipping, normalization.

## Observations
- **FCN**:
  - Leveraging pretrained backbones (ResNet) accelerates convergence.
  - Can suffer from coarse boundaries if upsampling is too aggressive (like 32x) without skip connections.
- **U-Net**:
  - Skip connections are critical for preserving fine details and boundaries.
  - Can be trained from scratch effectively even with smaller datasets (originally designed for biomedical imaging).
  - Generally produces sharper segmentation masks than basic FCN variants.

## Conclusion
U-Net's architecture is highly effective for segmentation tasks requiring precise localization. FCN remains a strong baseline, especially when leveraging powerful pretrained backbones for semantic understanding. The choice depends on the specific requirements for boundary precision versus semantic context.
