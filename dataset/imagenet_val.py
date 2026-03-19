"""
ImageNet验证集处理 - 处理扁平的验证集结构
"""
import os
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFile

# 允许加载截断的图像，防止 ImageNet 中的某些损坏图像导致崩溃
ImageFile.LOAD_TRUNCATED_IMAGES = True

from dataset.datasets_base import DATA_ROOT

class ImageNetValDataset(Dataset):
    """处理ImageNet验证集的自定义数据集类"""
    
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        
        # 获取所有JPEG文件
        self.image_files = []
        self.labels = []
        
        if os.path.exists(root):
            for file in os.listdir(root):
                if file.endswith('.JPEG'):
                    self.image_files.append(os.path.join(root, file))
                    # 临时使用0作为标签，实际应用中需要真实的标签
                    self.labels.append(0)
        
        self.image_files.sort()  # 确保顺序一致
        self.labels.sort()
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label = self.labels[idx]
        
        try:
            # 加载图片
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"\n⚠️ 警告: 无法加载图像 {img_path}: {e}。使用虚拟全零图像代替。", flush=True)
            # 返回一个全零的 224x224 图像（或者根据 transform 调整）
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_imagenet_val_loader(transform, batch_size=64, num_workers=4):
    """获取ImageNet验证集数据加载器"""
    val_root = os.path.join(DATA_ROOT, "imagenet", "val_flat")
    if not os.path.exists(val_root):
        # 如果没有组织好的验证集，使用原始验证集
        val_root = os.path.join(os.path.dirname(DATA_ROOT), "dataset", "ILSVRC-2012", "val")
    
    dataset = ImageNetValDataset(val_root, transform=transform)
    loader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    return loader
