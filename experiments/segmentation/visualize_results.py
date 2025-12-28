import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from PIL import Image
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.voc_loader import VOCSegmentationDataset
from models.segmentation_models import FCN, UNet

class JointTransform:
    def __init__(self, size=(256, 256)):
        self.size = size

    def __call__(self, image, target):
        image = TF.resize(image, self.size)
        target = TF.resize(target, self.size, interpolation=transforms.InterpolationMode.NEAREST)
        image = TF.to_tensor(image)
        target = torch.as_tensor(np.array(target), dtype=torch.int64)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        return image, target

class JointDataset(VOCSegmentationDataset):
    def __init__(self, *args, **kwargs):
        self.joint_transform = kwargs.pop('joint_transform', None)
        super().__init__(*args, **kwargs)
        
    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert('RGB')
        target = Image.open(self.masks[index])
        if self.joint_transform:
            img, target = self.joint_transform(img, target)
        return img, target

def get_feature_map(model, x, model_type='fcn'):
    model.eval()
    with torch.no_grad():
        if model_type == 'fcn':
            # For FCN (ResNet50), we take output of layer4
            features = model.features(x)
            return features
        else:
            # For UNet, we can take the output of the first DoubleConv or last Up
            x1 = model.inc(x)
            return x1

def plot_segmentation_comparison(img, target, pred_fcn, pred_unet, save_path):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Denormalize image
    img_np = img.cpu().permute(1, 2, 0).numpy()
    img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img_np = np.clip(img_np, 0, 1)
    
    axes[0].imshow(img_np)
    axes[0].set_title("Original Image")
    axes[1].imshow(target.cpu().numpy(), cmap='tab20')
    axes[1].set_title("Ground Truth")
    axes[2].imshow(pred_fcn.cpu().numpy(), cmap='tab20')
    axes[2].set_title("FCN Prediction")
    axes[3].imshow(pred_unet.cpu().numpy(), cmap='tab20')
    axes[3].set_title("UNet Prediction")
    
    for ax in axes:
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_feature_maps(feature_map, save_path, title):
    # Take mean over channels to visualize
    am = torch.mean(feature_map, dim=1).squeeze().cpu().numpy()
    plt.figure(figsize=(6, 6))
    plt.imshow(am, cmap='viridis')
    plt.title(title)
    plt.colorbar()
    plt.axis('off')
    plt.savefig(save_path)
    plt.close()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_path = '/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/datasets'
    output_dir = '/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/experiments/segmentation/visualizations'
    os.makedirs(output_dir, exist_ok=True)
    
    # Load Models
    fcn_model = FCN(num_classes=21).to(device)
    fcn_model.load_state_dict(torch.load('/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/models/best_fcn.pth'))
    
    unet_model = UNet(n_channels=3, n_classes=21).to(device)
    unet_model.load_state_dict(torch.load('/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/models/best_unet.pth'))
    
    # Dataset
    transform = JointTransform()
    val_dataset = JointDataset(root=dataset_path, year='2012', image_set='val', joint_transform=transform, subset_fraction=0.1)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=True)
    
    all_targets = []
    all_preds_fcn = []
    all_preds_unet = []
    
    print("Generating visualizations...")
    for i, (img, target) in enumerate(val_loader):
        if i >= 5: break # Only visualize first 5 images
        
        img, target = img.to(device), target.to(device)
        
        # Inference
        with torch.no_grad():
            out_fcn = fcn_model(img)
            pred_fcn = torch.argmax(out_fcn, dim=1).squeeze()
            
            out_unet = unet_model(img)
            pred_unet = torch.argmax(out_unet, dim=1).squeeze()
        
        # Plot Comparison
        plot_segmentation_comparison(img.squeeze(), target.squeeze(), pred_fcn, pred_unet, 
                                     os.path.join(output_dir, f'comparison_{i}.png'))
        
        # Feature Maps
        feat_fcn = get_feature_map(fcn_model, img, 'fcn')
        feat_unet = get_feature_map(unet_model, img, 'unet')
        
        plot_feature_maps(feat_fcn, os.path.join(output_dir, f'feat_fcn_{i}.png'), f"FCN Feature Map {i}")
        plot_feature_maps(feat_unet, os.path.join(output_dir, f'feat_unet_{i}.png'), f"UNet Feature Map {i}")
        
        # Collect for Confusion Matrix (flatten)
        t_flat = target.view(-1).cpu().numpy()
        p_f_flat = pred_fcn.view(-1).cpu().numpy()
        p_u_flat = pred_unet.view(-1).cpu().numpy()
        
        # Filter out ignore index 255
        mask = t_flat != 255
        all_targets.extend(t_flat[mask])
        all_preds_fcn.extend(p_f_flat[mask])
        all_preds_unet.extend(p_u_flat[mask])

    # Confusion Matrix
    print("Calculating confusion matrices...")
    cm_fcn = confusion_matrix(all_targets, all_preds_fcn, labels=list(range(21)))
    cm_unet = confusion_matrix(all_targets, all_preds_unet, labels=list(range(21)))
    
    # Normalize
    cm_fcn_norm = cm_fcn.astype('float') / cm_fcn.sum(axis=1)[:, np.newaxis]
    cm_fcn_norm = np.nan_to_num(cm_fcn_norm)
    cm_unet_norm = cm_unet.astype('float') / cm_unet.sum(axis=1)[:, np.newaxis]
    cm_unet_norm = np.nan_to_num(cm_unet_norm)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_fcn_norm, annot=False, cmap='Blues')
    plt.title("FCN Confusion Matrix (Normalized)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(os.path.join(output_dir, 'cm_fcn.png'))
    plt.close()

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_unet_norm, annot=False, cmap='Greens')
    plt.title("UNet Confusion Matrix (Normalized)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig(os.path.join(output_dir, 'cm_unet.png'))
    plt.close()
    
    print(f"Visualizations saved to {output_dir}")

if __name__ == '__main__':
    main()
