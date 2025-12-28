import torch
import numpy as np
import os

class CIFAR10BinDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, train=True, transform=None, subset_fraction=1.0):
        self.root_dir = root_dir
        self.transform = transform
        self.data = []
        self.targets = []
        
        if train:
            file_list = [f'data_batch_{i}.bin' for i in range(1, 6)]
        else:
            file_list = ['test_batch.bin']
            
        for file_name in file_list:
            file_path = os.path.join(root_dir, file_name)
            with open(file_path, 'rb') as f:
                # Each image is 3073 bytes: 1 byte label + 3072 bytes image (3*32*32)
                # There are 10000 images per batch file
                buffer = f.read()
                data_np = np.frombuffer(buffer, dtype=np.uint8)
                data_np = data_np.reshape(-1, 3073)
                
                self.targets.extend(data_np[:, 0].tolist())
                # Reshape to (N, 3, 32, 32) -> (N, 32, 32, 3) for PIL-like compatibility if needed
                # But PyTorch usually wants (C, H, W). 
                # However, transforms usually expect PIL Image or HWC numpy array.
                # Let's keep it as HWC for transforms like ToTensor to work properly (which expects HWC)
                images = data_np[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                self.data.append(images)
                
        self.data = np.concatenate(self.data)
        self.targets = np.array(self.targets)

        # Subset logic
        if subset_fraction < 1.0:
            num_samples = int(len(self.data) * subset_fraction)
            indices = np.random.choice(len(self.data), num_samples, replace=False)
            self.data = self.data[indices]
            self.targets = self.targets[indices]
            
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        img, target = self.data[idx], self.targets[idx]
        
        # Convert to PIL Image or leave as numpy for transforms
        # standard transforms expect PIL Image or Tensor. 
        # ToTensor converts HWC numpy -> CHW Tensor
        
        if self.transform:
            img = self.transform(img)
            
        return img, target
