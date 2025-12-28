import torch
from torchvision import transforms
from torch.utils.data import Dataset
import os
from PIL import Image
import numpy as np

class VOCSegmentationDataset(Dataset):
    def __init__(self, root, year='2012', image_set='train', transform=None, target_transform=None, subset_fraction=1.0):
        self.root = root
        self.year = year
        self.image_set = image_set
        self.transform = transform
        self.target_transform = target_transform
        
        # Adjust path to match the new structure: datasets/VOCdevkit/VOC2012
        # The root passed from train script is usually .../datasets
        voc_root = os.path.join(self.root, 'VOCdevkit', f'VOC{year}')
        
        if not os.path.isdir(voc_root):
            # Fallback to check if year is just 2012 inside VOCdevkit
            voc_root = os.path.join(self.root, 'VOCdevkit', 'VOC2012')
            if not os.path.isdir(voc_root):
                 raise RuntimeError(f'Dataset not found or corrupted at {voc_root}')
            
        image_dir = os.path.join(voc_root, 'JPEGImages')
        mask_dir = os.path.join(voc_root, 'SegmentationClass')
        splits_dir = os.path.join(voc_root, 'ImageSets/Segmentation')
        split_f = os.path.join(splits_dir, f'{image_set}.txt')
        
        if not os.path.exists(split_f):
             print(f"Warning: Split file {split_f} not found. Using all available segmentation masks.")
             file_names = [os.path.splitext(f)[0] for f in os.listdir(mask_dir) if f.endswith('.png')]
        else:
            with open(split_f, "r") as f:
                file_names = [x.strip() for x in f.readlines()]
        
        self.images = [os.path.join(image_dir, x + ".jpg") for x in file_names]
        self.masks = [os.path.join(mask_dir, x + ".png") for x in file_names]
        
        # Filter out missing files
        valid_indices = []
        for i in range(len(self.images)):
            if os.path.exists(self.images[i]) and os.path.exists(self.masks[i]):
                valid_indices.append(i)
        
        self.images = [self.images[i] for i in valid_indices]
        self.masks = [self.masks[i] for i in valid_indices]

        # Subset logic
        if subset_fraction < 1.0:
            num_samples = int(len(self.images) * subset_fraction)
            if num_samples > 0:
                indices = np.random.choice(len(self.images), num_samples, replace=False)
                self.images = [self.images[i] for i in indices]
                self.masks = [self.masks[i] for i in indices]
            
    def __len__(self):
        return len(self.images)
        
    def __getitem__(self, index):
        img = Image.open(self.images[index]).convert('RGB')
        target = Image.open(self.masks[index])
        
        if self.transform is not None:
            img = self.transform(img)
            
        if self.target_transform is not None:
            target = self.target_transform(target)
            
        return img, target
