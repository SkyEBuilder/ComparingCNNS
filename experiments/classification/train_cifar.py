import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse
import os
import sys
import time
import json

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.cifar_loader import CIFAR10BinDataset
from models.classification_models import LeNet5, MobileNetV2Like, ViT, AlexNet

def get_n_params(model):
    pp=0
    for p in list(model.parameters()):
        nn=1
        for s in list(p.size()):
            nn = nn*s
        pp += nn
    return pp

def train_model(model, train_loader, val_loader, device, epochs=10, patience=3, save_path='best_model.pth'):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_acc = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'val_acc': [], 'epoch_time': []}
    
    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device).long()
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        epoch_time = time.time() - start_time
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        inference_start = time.time()
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device).long()
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        inference_time = time.time() - inference_start
        
        acc = 100 * correct / total
        avg_loss = running_loss/len(train_loader)
        
        print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val Acc: {acc:.2f}%, Time: {epoch_time:.2f}s')
        
        history['train_loss'].append(avg_loss)
        history['val_acc'].append(acc)
        history['epoch_time'].append(epoch_time)
        
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), save_path)
            patience_counter = 0
            print(f"New best model saved with accuracy: {best_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break
    
    return best_acc, history

def main():
    parser = argparse.ArgumentParser(description='CIFAR-10 Classification')
    parser.add_argument('--model', type=str, default='lenet', choices=['lenet', 'alexnet', 'mobilenet', 'vit'], help='Model type')
    parser.add_argument('--subset', type=float, default=0.1, help='Fraction of dataset to use')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=3, help='Early stopping patience')
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Use different transforms for ViT if needed (usually needs larger size, but we adapted ViT for 32x32)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    dataset_path = '/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/datasets/cifar-10/cifar-10-batches-bin'
    
    train_dataset = CIFAR10BinDataset(root_dir=dataset_path, train=True, transform=transform, subset_fraction=args.subset)
    test_dataset = CIFAR10BinDataset(root_dir=dataset_path, train=False, transform=transform, subset_fraction=args.subset)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    
    if args.model == 'lenet':
        model = LeNet5(num_classes=10).to(device)
    elif args.model == 'alexnet':
        model = AlexNet(num_classes=10).to(device)
    elif args.model == 'mobilenet':
        model = MobileNetV2Like(num_classes=10).to(device)
    elif args.model == 'vit':
        model = ViT(num_classes=10).to(device)
        
    num_params = get_n_params(model)
    print(f"Model: {args.model}")
    print(f"Number of parameters: {num_params}")
    
    save_path = f'/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/models/best_{args.model}.pth'
    best_acc, history = train_model(model, train_loader, test_loader, device, epochs=args.epochs, patience=args.patience, save_path=save_path)
    
    # Save metrics
    metrics = {
        'model': args.model,
        'params': num_params,
        'best_acc': best_acc,
        'history': history
    }
    
    with open(f'/home/skinkebravia/code/Python/PlayGround/ML-platform/FinalCNN/experiments/classification/metrics_{args.model}.json', 'w') as f:
        json.dump(metrics, f, indent=4)

if __name__ == '__main__':
    main()
