import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import argparse
import os
import sys
import numpy as np
import time
import json
from PIL import Image

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.voc_loader import VOCSegmentationDataset
from models.segmentation_models import FCN, UNet

# Custom transform for segmentation (apply same transform to image and mask)
class JointTransform:
    def __init__(self, size=(256, 256), is_train=True):
        self.size = size
        self.is_train = is_train

    def __call__(self, image, target):
        # Resize
        image = TF.resize(image, self.size)
        target = TF.resize(target, self.size, interpolation=transforms.InterpolationMode.NEAREST)
        
        if self.is_train:
            # Random horizontal flip
            if np.random.random() > 0.5:
                image = TF.hflip(image)
                target = TF.hflip(target)
                
        # ToTensor
        image = TF.to_tensor(image)
        # Target to tensor (long) and scale 0-255
        target = torch.as_tensor(np.array(target), dtype=torch.int64)
        
        # Normalize image
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        return image, target

def collate_fn(batch):
    images = []
    targets = []
    for img, tgt in batch:
        images.append(img)
        targets.append(tgt)
    return torch.stack(images, 0), torch.stack(targets, 0)

def get_n_params(model):
    pp=0
    for p in list(model.parameters()):
        nn=1
        for s in list(p.size()):
            nn = nn*s
        pp += nn
    return pp

def train_segmentation(model, train_loader, val_loader, device, epochs=10, patience=3, save_path='best_seg_model.pth'):
    # VOC has 21 classes (including background), and use 255 for void
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    best_iou = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'val_miou': [], 'epoch_time': []}
    
    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        for i, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            # Outputs: (N, C, H, W), Targets: (N, H, W)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        epoch_time = time.time() - start_time
            
        # Validation (Simple mIoU approximation)
        model.eval()
        total_iou = 0.0
        num_batches = 0
        
        inference_start = time.time()
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                preds = torch.argmax(outputs, dim=1)
                
                # Calculate IoU per class and average
                # Simplified for monitoring: overall accuracy or just mean IoU over batch
                # Here we implement a simple mean IoU calculation
                
                iou_list = []
                for cls in range(21):
                    pred_inds = preds == cls
                    target_inds = targets == cls
                    intersection = (pred_inds & target_inds).sum().float()
                    union = (pred_inds | target_inds).sum().float()
                    
                    if union == 0:
                        continue # Skip absent classes
                    else:
                        iou_list.append(intersection / union)
                
                if iou_list:
                    total_iou += torch.tensor(iou_list).mean().item()
                    num_batches += 1
        
        inference_time = time.time() - inference_start
        mIoU = total_iou / num_batches if num_batches > 0 else 0
        avg_loss = running_loss/len(train_loader)
        
        print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val mIoU: {mIoU:.4f}, Time: {epoch_time:.2f}s')
        
        history['train_loss'].append(avg_loss)
        history['val_miou'].append(mIoU)
        history['epoch_time'].append(epoch_time)
        
        if mIoU > best_iou:
            best_iou = mIoU
            torch.save(model.state_dict(), save_path)
            patience_counter = 0
            print(f"New best model saved with mIoU: {best_iou:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break
                
    return best_iou, history

def main():
    parser = argparse.ArgumentParser(description='VOC Segmentation')
    parser.add_argument('--model', type=str, default='fcn', choices=['fcn', 'unet'], help='Model type')
    parser.add_argument('--subset', type=float, default=0.1, help='Fraction of dataset to use')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size (keep small for 6GB VRAM)')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=3, help='Early stopping patience')
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Dataset path
    dataset_path = '/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/datasets'
    
    # We need to wrap dataset to apply joint transforms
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

    train_transform = JointTransform(is_train=True)
    val_transform = JointTransform(is_train=False)
    
    # Use 2012 year since we switched to VOC2012 dataset
    # We use 'val' set for validation, and 'train' for training
    train_dataset = JointDataset(root=dataset_path, year='2012', image_set='train', joint_transform=train_transform, subset_fraction=args.subset)
    val_dataset = JointDataset(root=dataset_path, year='2012', image_set='val', joint_transform=val_transform, subset_fraction=args.subset)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
    
    if args.model == 'fcn':
        model = FCN(num_classes=21).to(device)
    else:
        model = UNet(n_channels=3, n_classes=21).to(device)
        
    num_params = get_n_params(model)
    print(f"Model: {args.model}")
    print(f"Number of parameters: {num_params}")
        
    save_path = f'/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/models/best_{args.model}.pth'
    best_iou, history = train_segmentation(model, train_loader, val_loader, device, epochs=args.epochs, patience=args.patience, save_path=save_path)
    
    # Save metrics
    metrics = {
        'model': args.model,
        'params': num_params,
        'best_iou': best_iou,
        'history': history
    }
    
    with open(f'/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/experiments/segmentation/metrics_{args.model}.json', 'w') as f:
        json.dump(metrics, f, indent=4)

if __name__ == '__main__':
    main()
