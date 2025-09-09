import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision import models
import pandas as pd
from PIL import Image
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

class TrashDataset(Dataset):
    """
    自定义数据集类，处理图片和重量数据
    """
    def __init__(self, csv_file, transform=None):
        """
        Args:
            csv_file (str): CSV文件路径
            transform (callable, optional): 图片变换
        """
        self.data = pd.read_csv(csv_file)
        self.transform = transform
        
        # 创建标签编码器
        self.trash_encoder = LabelEncoder()
        self.bin_encoder = LabelEncoder()
        
        # 拟合标签编码器
        self.trash_labels = self.trash_encoder.fit_transform(self.data['trash_type'])
        self.bin_labels = self.bin_encoder.fit_transform(self.data['bin_capacity'])
        
        # 标准化重量数据
        self.weights = self.data['weight'].values
        self.weight_mean = np.mean(self.weights)
        self.weight_std = np.std(self.weights)
        self.weights_normalized = (self.weights - self.weight_mean) / self.weight_std
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # 加载图片
        img_path = self.data.iloc[idx]['image_path']
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # 获取重量
        weight = torch.tensor(self.weights_normalized[idx], dtype=torch.float32)
        
        # 获取标签
        trash_label = torch.tensor(self.trash_labels[idx], dtype=torch.long)
        bin_label = torch.tensor(self.bin_labels[idx], dtype=torch.long)
        
        return {
            'image': image,
            'weight': weight,
            'trash_label': trash_label,
            'bin_label': bin_label
        }

class TrashClassifier(nn.Module):
    """
    垃圾分类模型：融合图片特征和重量特征
    """
    def __init__(self, num_trash_classes=4, num_bin_classes=3, pretrained=True):
        super(TrashClassifier, self).__init__()
        
        # 使用预训练的ResNet作为图片特征提取器
        self.image_backbone = models.resnet50(pretrained=pretrained)
        # 移除最后的分类层
        self.image_backbone = nn.Sequential(*list(self.image_backbone.children())[:-1])
        
        # 图片特征维度
        image_feature_dim = 2048
        
        # 重量特征处理
        self.weight_fc = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 特征融合
        self.fusion_fc = nn.Sequential(
            nn.Linear(image_feature_dim + 128, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # 分类头
        self.trash_classifier = nn.Linear(256, num_trash_classes)
        self.bin_classifier = nn.Linear(256, num_bin_classes)
        
    def forward(self, image, weight):
        # 提取图片特征
        image_features = self.image_backbone(image)
        image_features = image_features.view(image_features.size(0), -1)
        
        # 处理重量特征
        weight_features = self.weight_fc(weight.unsqueeze(1))
        
        # 特征融合
        combined_features = torch.cat([image_features, weight_features], dim=1)
        fused_features = self.fusion_fc(combined_features)
        
        # 分类
        trash_output = self.trash_classifier(fused_features)
        bin_output = self.bin_classifier(fused_features)
        
        return trash_output, bin_output

def get_transforms():
    """
    获取数据变换
    """
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    训练一个epoch
    """
    model.train()
    total_loss = 0
    trash_correct = 0
    bin_correct = 0
    total_samples = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        images = batch['image'].to(device)
        weights = batch['weight'].to(device)
        trash_labels = batch['trash_label'].to(device)
        bin_labels = batch['bin_label'].to(device)
        
        optimizer.zero_grad()
        
        trash_output, bin_output = model(images, weights)
        
        # 计算损失
        trash_loss = criterion(trash_output, trash_labels)
        bin_loss = criterion(bin_output, bin_labels)
        total_batch_loss = trash_loss + bin_loss
        
        total_batch_loss.backward()
        optimizer.step()
        
        total_loss += total_batch_loss.item()
        
        # 计算准确率
        _, trash_pred = torch.max(trash_output, 1)
        _, bin_pred = torch.max(bin_output, 1)
        
        trash_correct += (trash_pred == trash_labels).sum().item()
        bin_correct += (bin_pred == bin_labels).sum().item()
        total_samples += trash_labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    trash_acc = trash_correct / total_samples
    bin_acc = bin_correct / total_samples
    
    return avg_loss, trash_acc, bin_acc

def validate_epoch(model, dataloader, criterion, device):
    """
    验证一个epoch
    """
    model.eval()
    total_loss = 0
    trash_correct = 0
    bin_correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            images = batch['image'].to(device)
            weights = batch['weight'].to(device)
            trash_labels = batch['trash_label'].to(device)
            bin_labels = batch['bin_label'].to(device)
            
            trash_output, bin_output = model(images, weights)
            
            # 计算损失
            trash_loss = criterion(trash_output, trash_labels)
            bin_loss = criterion(bin_output, bin_labels)
            total_batch_loss = trash_loss + bin_loss
            
            total_loss += total_batch_loss.item()
            
            # 计算准确率
            _, trash_pred = torch.max(trash_output, 1)
            _, bin_pred = torch.max(bin_output, 1)
            
            trash_correct += (trash_pred == trash_labels).sum().item()
            bin_correct += (bin_pred == bin_labels).sum().item()
            total_samples += trash_labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    trash_acc = trash_correct / total_samples
    bin_acc = bin_correct / total_samples
    
    return avg_loss, trash_acc, bin_acc

def train_model():
    """
    训练模型的主函数
    """
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据变换
    train_transform, val_transform = get_transforms()
    
    # 创建数据集
    train_dataset = TrashDataset('train_labels.csv', transform=train_transform)
    val_dataset = TrashDataset('val_labels.csv', transform=val_transform)
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)
    
    # 创建模型
    model = TrashClassifier(num_trash_classes=4, num_bin_classes=3)
    model = model.to(device)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    # 训练参数
    num_epochs = 50
    best_val_acc = 0
    
    # 记录训练历史
    train_losses = []
    val_losses = []
    train_trash_accs = []
    val_trash_accs = []
    train_bin_accs = []
    val_bin_accs = []
    
    print("开始训练...")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # 训练
        train_loss, train_trash_acc, train_bin_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # 验证
        val_loss, val_trash_acc, val_bin_acc = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # 更新学习率
        scheduler.step()
        
        # 记录历史
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_trash_accs.append(train_trash_acc)
        val_trash_accs.append(val_trash_acc)
        train_bin_accs.append(train_bin_acc)
        val_bin_accs.append(val_bin_acc)
        
        # 打印结果
        print(f"训练损失: {train_loss:.4f}, 垃圾分类准确率: {train_trash_acc:.4f}, 垃圾桶分类准确率: {train_bin_acc:.4f}")
        print(f"验证损失: {val_loss:.4f}, 垃圾分类准确率: {val_trash_acc:.4f}, 垃圾桶分类准确率: {val_bin_acc:.4f}")
        
        # 保存最佳模型
        current_val_acc = (val_trash_acc + val_bin_acc) / 2
        if current_val_acc > best_val_acc:
            best_val_acc = current_val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': current_val_acc,
                'trash_encoder': train_dataset.trash_encoder,
                'bin_encoder': train_dataset.bin_encoder,
                'weight_mean': train_dataset.weight_mean,
                'weight_std': train_dataset.weight_std
            }, 'best_trash_classifier.pth')
            print(f"保存最佳模型，验证准确率: {current_val_acc:.4f}")
    
    print(f"\n训练完成！最佳验证准确率: {best_val_acc:.4f}")
    
    # 绘制训练曲线
    plot_training_curves(train_losses, val_losses, train_trash_accs, val_trash_accs, 
                        train_bin_accs, val_bin_accs)
    
    return model

def plot_training_curves(train_losses, val_losses, train_trash_accs, val_trash_accs, 
                        train_bin_accs, val_bin_accs):
    """
    绘制训练曲线
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 损失曲线
    axes[0, 0].plot(train_losses, label='训练损失')
    axes[0, 0].plot(val_losses, label='验证损失')
    axes[0, 0].set_title('损失曲线')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('损失')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 垃圾分类准确率
    axes[0, 1].plot(train_trash_accs, label='训练准确率')
    axes[0, 1].plot(val_trash_accs, label='验证准确率')
    axes[0, 1].set_title('垃圾分类准确率')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('准确率')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 垃圾桶分类准确率
    axes[1, 0].plot(train_bin_accs, label='训练准确率')
    axes[1, 0].plot(val_bin_accs, label='验证准确率')
    axes[1, 0].set_title('垃圾桶分类准确率')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('准确率')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 总体准确率
    train_total_accs = [(t + b) / 2 for t, b in zip(train_trash_accs, train_bin_accs)]
    val_total_accs = [(t + b) / 2 for t, b in zip(val_trash_accs, val_bin_accs)]
    
    axes[1, 1].plot(train_total_accs, label='训练准确率')
    axes[1, 1].plot(val_total_accs, label='验证准确率')
    axes[1, 1].set_title('总体准确率')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('准确率')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # 首先运行数据处理脚本生成标签文件
    print("请先运行 dataset_process.py 生成标签文件...")
    
    # 检查标签文件是否存在
    if not os.path.exists('train_labels.csv'):
        print("错误: 未找到 train_labels.csv 文件")
        print("请先运行 dataset_process.py 生成标签文件")
    else:
        # 开始训练
        model = train_model()