import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import argparse
import os
import sys
import time

# 设置项目根目录，确保可以导入 models 和 dataset
PROJECT_ROOT = os.getcwd()
sys.path.insert(0, PROJECT_ROOT)

from models.get_models import get_model
from dataset.cifar import Cifar100

class TwoCropTransform:
    """标准 SupCon 数据增强包装器，返回同一张图的两个增强版本"""
    def __init__(self, transform):
        self.transform = transform
    def __call__(self, x):
        return [self.transform(x), self.transform(x)]

class SupConLoss(nn.Module):
    """Supervised Contrastive Learning Loss"""
    def __init__(self, temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        
    def forward(self, features, labels=None):
        device = features.device
        batch_size = features.shape[0]
        if labels is not None:
            labels = labels.view(-1, 1)
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = torch.eye(batch_size).to(device)
        
        # features 形状: (batch_size, 2, dim) -> 展开为 (2*batch_size, dim)
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        
        anchor_feature = contrast_feature
        anchor_count = contrast_count
        
        # 计算点积相似度
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        
        # 数值稳定性
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        # 掩码处理：排除自身对比
        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        
        # 计算对数概率
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        
        # 计算正样本的平均对数概率
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
        
        # 损失函数
        loss = - mean_log_prob_pos.view(anchor_count, batch_size).mean()
        return loss

def test(net, test_loader, device):
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs, _ = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

def main():
    parser = argparse.ArgumentParser(description='CIFAR-100 ResNet18 SupCon Training')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=500, help='Total epochs')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size')
    parser.add_argument('--temp', type=float, default=0.1, help='Temperature for contrastive loss')
    parser.add_argument('--gpu', type=int, default=1, help='GPU ID to use')
    parser.add_argument('--resume', type=str, default='checkpoints/CIFAR-100-ResNet18/resnet18-supcon/checkpoint_100.pth.tar', 
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # 模拟 get_model 需要的参数
    args.num_classes = 100
    args.id_dset = 'CIFAR-100'
    args.ngpu = 1
    
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"🚀 使用设备: {device}")
    
    # 1. 构建模型 (ResNet18 + Scheme A 投影头)
    print(f"🏗️  构建架构: ResNet18_schemeA...")
    net = get_model('ResNet18_schemeA', args)
    net = net.to(device)
    
    # 2. 准备数据
    norm = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size=32, scale=(0.2, 1.)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(*norm),
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize(32),
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(*norm),
    ])
    
    print(f"📦 加载数据集: CIFAR-100 (位置: OOD-detection/cifar100)...")
    train_dataset = Cifar100(root='OOD-detection/cifar100', train=True, download=False,
                            transform=TwoCropTransform(train_transform))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                             num_workers=4, pin_memory=True)
    
    test_dataset = Cifar100(root='OOD-detection/cifar100', train=False, download=False,
                           transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)
    
    # 3. 损失函数和优化器
    criterion_supcon = SupConLoss(temperature=args.temp)
    criterion_ce = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    start_epoch = 0
    best_acc = 0
    
    # 加载权重
    if args.resume and os.path.isfile(args.resume):
        print(f"📂 正在加载检查点: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        state_dict = checkpoint['state_dict']
        
        # 兼容处理 module. 前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
            
        net.load_state_dict(new_state_dict)
        # optimizer.load_state_dict(checkpoint['optimizer']) # 重新从当前学习率开始可能更好
        start_epoch = checkpoint['epoch']
        print(f"✅ 加载成功，从第 {start_epoch} 轮继续训练")
    
    # 4. 训练循环
    os.makedirs('AI/logs/train', exist_ok=True)
    log_path = 'AI/logs/train/cifar100_resnet18_supcon_continue.log'
    log_file = open(log_path, 'a', encoding='utf-8')
    
    print(f"🔥 开始训练 ({start_epoch} -> {args.epochs} 轮)... 日志将保存至 {log_path}")
    
    for epoch in range(start_epoch, args.epochs):
        net.train()
        running_loss_supcon = 0.0
        running_loss_ce = 0.0
        
        start_time = time.time()
        for i, (images, labels) in enumerate(train_loader):
            # images: [view1, view2], labels: [batch]
            img1, img2 = images[0].to(device), images[1].to(device)
            labels = labels.to(device)
            bsz = labels.shape[0]
            
            optimizer.zero_grad()
            
            # 联合训练：分类损失 + 对比损失
            # 分类损失只用一个 view 即可，或者两个都用取平均
            logits1, feat1 = net(img1)
            logits2, feat2 = net(img2)
            
            # CE Loss
            loss_ce = (criterion_ce(logits1, labels) + criterion_ce(logits2, labels)) / 2
            
            # SupCon Loss
            # features 为投影后的特征
            f1 = torch.nn.functional.normalize(feat1, dim=1)
            f2 = torch.nn.functional.normalize(feat2, dim=1)
            features = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1) # (bsz, 2, 128)
            loss_supcon = criterion_supcon(features, labels)
            
            # 总损失
            loss = loss_supcon + loss_ce
            
            loss.backward()
            optimizer.step()
            
            running_loss_supcon += loss_supcon.item()
            running_loss_ce += loss_ce.item()
            
        avg_loss_supcon = running_loss_supcon / len(train_loader)
        avg_loss_ce = running_loss_ce / len(train_loader)
        curr_lr = optimizer.param_groups[0]['lr']
        
        # 每个 epoch 结束后进行测试
        test_acc = test(net, test_loader, device)
        
        if test_acc > best_acc:
            best_acc = test_acc
            save_dir = 'checkpoints/CIFAR-100-ResNet18/resnet18-supcon'
            os.makedirs(save_dir, exist_ok=True)
            save_path = f"{save_dir}/checkpoint_best.pth.tar"
            torch.save({
                'epoch': epoch + 1,
                'arch': 'resnet18-supcon',
                'state_dict': net.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_acc': best_acc,
            }, save_path)
            best_tag = " [BEST!]"
        else:
            best_tag = ""
            
        epoch_time = time.time() - start_time
        status = f"Epoch [{epoch+1:3d}/{args.epochs}] Loss_Sup: {avg_loss_supcon:.4f} Loss_CE: {avg_loss_ce:.4f} Acc: {test_acc:.2f}% (Best: {best_acc:.2f}%) LR: {curr_lr:.6f} Time: {epoch_time:.1f}s{best_tag}"
        print(status)
        log_file.write(status + '\n')
        log_file.flush()
        
        scheduler.step()
        
        # 定期保存
        if (epoch + 1) % 50 == 0:
            save_dir = 'checkpoints/CIFAR-100-ResNet18/resnet18-supcon'
            os.makedirs(save_dir, exist_ok=True)
            save_path = f"{save_dir}/checkpoint_{epoch+1}.pth.tar"
            torch.save({
                'epoch': epoch + 1,
                'arch': 'resnet18-supcon',
                'state_dict': net.state_dict(),
                'optimizer': optimizer.state_dict(),
                'acc': test_acc,
            }, save_path)
            print(f"💾 已保存周期性模型: {save_path}")

    log_file.close()
    print(f"✅ 训练任务已成功完成！最高分类准确率: {best_acc:.2f}%")

if __name__ == "__main__":
    main()
