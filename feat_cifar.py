# -*- coding: utf-8 -*-
"""
特征提取脚本 - 用于从预训练模型中提取CIFAR数据集的特征和logits
主要用于OOD（Out-of-Distribution）检测任务的特征提取

代码架构：
├── 数据加载模块 (Data Loading)
├── 模型配置模块 (Model Configuration)
├── 特征提取模块 (Feature Extraction)
└── 主函数模块 (Main Function)
"""

import torch
import os
from torch.autograd import Variable
import torch.nn.functional as F
import torch.utils
import torch.utils.data
import torch.backends.cudnn as cudnn
import torch.utils.data.dataloader
import torchvision
import torchvision.transforms as transforms
import utils.SVHN_loader as svhn
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset
from PIL import Image
import glob

from dataset.dataloaders import get_loaders_for_ood
from dataset.cifar import Cifar10, Cifar100
from models.get_models import get_model
from utils.argparser import FeatExtractArgs
from utils.utils import get_feat_dims

# =============================================================================
# 数据预处理和变换配置
# =============================================================================

# CIFAR数据集的标准预处理变换
# 使用CIFAR-10的均值和标准差进行归一化
CIFAR_TRANSFORM = transforms.Compose([
    transforms.Resize(32),                                    # 调整图像大小为32x32
    transforms.CenterCrop(32),                               # 从中心裁剪32x32区域
    transforms.ToTensor(),                                   # 转换为张量，范围[0,1]
    transforms.Normalize((0.4914, 0.4822, 0.4465),          # 使用CIFAR-10数据集的均值
                        (0.2023, 0.1994, 0.2010)),          # 使用CIFAR-10数据集的标准差
])

# =============================================================================
# 数据加载模块 - Data Loading Module
# 功能：负责加载ID数据集和各种OOD数据集
# =============================================================================

class TinyImageNetVal(Dataset):
    """Tiny ImageNet验证集自定义加载器"""

    def __init__(self, root_dir, transform=None):
        """初始化TinyImageNet验证集

        Args:
            root_dir: 数据集根目录路径
            transform: 数据预处理变换
        """
        # 获取所有JPEG图片路径并排序
        self.image_paths = sorted(glob.glob(os.path.join(root_dir, '*.JPEG')))
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')  # 确保RGB格式
        if self.transform:
            img = self.transform(img)
        return img, 0  # 返回虚拟标签0（因为是OOD数据，标签不重要）


def get_cifar_ood_loaders(args):
    """
    获取OOD（Out-of-Distribution）数据集的DataLoader

    Args:
        args: 参数对象，包含ood_dsets等配置

    Returns:
        tuple: (ood_test_loaders, ood_test_dsets) - OOD数据加载器和数据集列表
    """
    root = 'OOD-detection/'                                    # OOD数据集根目录
    ood_test_loaders = []                                      # 存储OOD数据加载器
    ood_test_dsets = []                                        # 存储OOD数据集

    for ood_name in args.ood_dsets:
        print(ood_name)
        name = ood_name.lower()                                # 转换为小写以便匹配
        tr = CIFAR_TRANSFORM                                   # 默认使用标准变换

        # 注释掉的条件分支：为不同数据集使用不同变换
        # if name == 'places365':
        #     tr = transform_test_largescale                   # 大尺度变换用于Places365
        # else:
        #     tr = transform

        if name == 'svhn':
            root_ = os.path.join(root, name)
            print(root_)
            ood_set = svhn.SVHN(root_, split='test', transform=tr, download=False)

        # 修复错误：dld变量未定义，应该在这里检查数据集是否存在
        elif name == "cifar-10":
            dld = not os.path.exists('OOD-detection/cifar10/cifar-10-python')  # 检查是否已下载
            ood_set = Cifar10(root='OOD-detection/cifar10', train=False, download=dld,
                          transform=tr)
        elif name == "cifar-100":
            dld = not os.path.exists('OOD-detection/cifar100/cifar-100-python')  # 检查是否已下载
            ood_set = Cifar100(root='OOD-detection/cifar100', train=False, download=dld,
                              transform=tr)
        elif name == 'tiny':
            # Tiny ImageNet验证集：扁平目录结构，10000张验证图片，需要自定义Dataset类加载

            class TinyImageNetVal(Dataset):
                """Tiny ImageNet验证集自定义加载器"""
                def __init__(self, root_dir, transform=None):
                    # 获取所有JPEG图片路径并排序
                    self.image_paths = sorted(glob.glob(os.path.join(root_dir, '*.JPEG')))
                    self.transform = transform

                def __len__(self):
                    return len(self.image_paths)

                def __getitem__(self, idx):
                    img = Image.open(self.image_paths[idx]).convert('RGB')  # 确保RGB格式
                    if self.transform:
                        img = self.transform(img)
                    return img, 0  # 返回虚拟标签0（因为是OOD数据，标签不重要）

            ood_set = TinyImageNetVal('OOD-detection/tiny-imagenet-200/val/images', transform=tr)
            ood_loader = torch.utils.data.DataLoader(ood_set, batch_size=args.test_bs, shuffle=True,
                                                     num_workers=args.prefetch, pin_memory=True)
            ood_test_loaders.append(ood_loader)
            ood_test_dsets.append(ood_set)
            continue  # 提前结束循环，因为已经处理完毕

        elif name == 'mnist':
            # MNIST数据集需要特殊处理：将灰度图转换为RGB（复制通道）
            from torchvision.datasets import MNIST

            transform_mnist = transforms.Compose([
                transforms.Resize(32),                                          # 调整到32x32
                transforms.Lambda(lambda x: x.convert('RGB')),                  # 灰度转RGB（复制3通道）
                transforms.ToTensor(),                                          # 转换为张量
                transforms.Normalize((0.4914, 0.4822, 0.4465),                 # 使用CIFAR的归一化参数
                                    (0.2023, 0.1994, 0.2010)),
            ])
            ood_set = MNIST(root='OOD-detection/mnist', train=False, download=False, transform=transform_mnist)
            ood_loader = torch.utils.data.DataLoader(ood_set, batch_size=args.test_bs, shuffle=True,
                                                     num_workers=args.prefetch, pin_memory=True)
            ood_test_loaders.append(ood_loader)
            ood_test_dsets.append(ood_set)
            continue  # 提前结束循环，因为已经处理完毕
        
        elif name == 'fashionmnist':
            # FashionMNIST数据集需要特殊处理：将灰度图转换为RGB（复制通道）
            from torchvision.datasets import FashionMNIST

            transform_fashionmnist = transforms.Compose([
                transforms.Resize(32),                                          # 调整到32x32
                transforms.Lambda(lambda x: x.convert('RGB')),                  # 灰度转RGB（复制3通道）
                transforms.ToTensor(),                                          # 转换为张量
                transforms.Normalize((0.4914, 0.4822, 0.4465),                 # 使用CIFAR的归一化参数
                                    (0.2023, 0.1994, 0.2010)),
            ])
            ood_set = FashionMNIST(root='OOD-detection/fashionmnist', train=False, download=False, transform=transform_fashionmnist)
            ood_loader = torch.utils.data.DataLoader(ood_set, batch_size=args.test_bs, shuffle=True,
                                                     num_workers=args.prefetch, pin_memory=True)
            ood_test_loaders.append(ood_loader)
            ood_test_dsets.append(ood_set)
            continue  # 提前结束循环，因为已经处理完毕
        
        elif name == 'kmnist':
            # KMNIST数据集需要特殊处理：将灰度图转换为RGB（复制通道）
            from torchvision.datasets import KMNIST

            transform_kmnist = transforms.Compose([
                transforms.Resize(32),                                          # 调整到32x32
                transforms.Lambda(lambda x: x.convert('RGB')),                  # 灰度转RGB（复制3通道）
                transforms.ToTensor(),                                          # 转换为张量
                transforms.Normalize((0.4914, 0.4822, 0.4465),                 # 使用CIFAR的归一化参数
                                    (0.2023, 0.1994, 0.2010)),
            ])
            ood_set = KMNIST(root='OOD-detection/kmnist', train=False, download=False, transform=transform_kmnist)
            ood_loader = torch.utils.data.DataLoader(ood_set, batch_size=args.test_bs, shuffle=True,
                                                     num_workers=args.prefetch, pin_memory=True)
            ood_test_loaders.append(ood_loader)
            ood_test_dsets.append(ood_set)
            continue  # 提前结束循环，因为已经处理完毕
        
        elif name == 'emnist':
            # EMNIST数据集需要特殊处理：将灰度图转换为RGB（复制通道）
            from torchvision.datasets import EMNIST

            transform_emnist = transforms.Compose([
                transforms.Resize(32),                                          # 调整到32x32
                transforms.Lambda(lambda x: x.convert('RGB')),                  # 灰度转RGB（复制3通道）
                transforms.ToTensor(),                                          # 转换为张量
                transforms.Normalize((0.4914, 0.4822, 0.4465),                 # 使用CIFAR的归一化参数
                                    (0.2023, 0.1994, 0.2010)),
            ])
            ood_set = EMNIST(root='OOD-detection/emnist', split='letters', train=False, download=True, transform=transform_emnist)
            ood_loader = torch.utils.data.DataLoader(ood_set, batch_size=args.test_bs, shuffle=True,
                                                     num_workers=args.prefetch, pin_memory=True)
            ood_test_loaders.append(ood_loader)
            ood_test_dsets.append(ood_set)
            continue  # 提前结束循环，因为已经处理完毕
        else:
            # 处理其他OOD数据集：使用ImageFolder自动加载图片文件夹
            root_ = os.path.join(root, ood_name)
            if name == 'texture':
                # 纹理数据集DTD的特殊路径处理
                root_ = os.path.join(root, 'dtd/images')
            ood_set = torchvision.datasets.ImageFolder(root=root_, transform=tr)

        # 为所有数据集创建DataLoader（除了已提前处理的Tiny和MNIST）
        ood_loader = torch.utils.data.DataLoader(ood_set, batch_size=args.test_bs, shuffle=True,
                                                 num_workers=args.prefetch, pin_memory=True)
        ood_test_loaders.append(ood_loader)
        ood_test_dsets.append(ood_set)

    return ood_test_loaders, ood_test_dsets


def get_id_loaders(args):
    """
    获取ID（In-Distribution）数据集的DataLoader

    Args:
        args: 参数对象，包含id_dset等配置

    Returns:
        tuple: (train_loader, test_loader, num_classes) - 训练和测试加载器及类别数
    """
    if args.id_dset == "CIFAR-10":
        dld = not os.path.exists('OOD-detection/cifar10/cifar-10-python')  # 检查是否需要下载
        id_train_set = Cifar10(root='OOD-detection/cifar10', train=True, download=dld,
                           transform=CIFAR_TRANSFORM, sample_num=200000)    # 训练集，带采样
        id_test_set = Cifar10(root='OOD-detection/cifar10', train=False, download=dld,
                          transform=CIFAR_TRANSFORM)                       # 测试集
        num_classes = 10

    elif args.id_dset == "CIFAR-100":
        dld = not os.path.exists('OOD-detection/cifar100/cifar-100-python')  # 检查是否需要下载
        id_train_set = Cifar100(root='OOD-detection/cifar100', train=True, download=dld,
                            transform=CIFAR_TRANSFORM, sample_num=2000000)   # 训练集，带采样
        id_test_set = Cifar100(root='OOD-detection/cifar100', train=False, download=dld,
                           transform=CIFAR_TRANSFORM)                       # 测试集
        num_classes = 100

    # 创建DataLoader
    id_train_loader = torch.utils.data.DataLoader(id_train_set, batch_size=args.test_bs, shuffle=True,
                                                  num_workers=args.prefetch, pin_memory=True)
    id_test_loader = torch.utils.data.DataLoader(id_test_set, batch_size=args.test_bs, shuffle=False,
                                                 num_workers=args.prefetch, pin_memory=True)

    return id_train_loader, id_test_loader, num_classes

# =============================================================================
# 模型配置模块 - Model Configuration Module
# 功能：负责模型加载、GPU配置和参数设置
# =============================================================================

def setup_model(args):
    """
    配置和加载模型

    Args:
        args: 参数对象，包含arch, load_file等配置

    Returns:
        tuple: (net, device, embed_mode, proj_dim, featdims) - 模型和相关配置
    """
    # 加载模型
    # embed_mode = "supcon" in args.arch or "clip" in args.arch  # 注释掉的嵌入模式判断
    net = get_model(arch=args.arch, args=args, load_file=args.load_file, strict=True)
    net.eval()  # 设置为评估模式

    # 配置多GPU支持
    if args.ngpu > 1:
        net = torch.nn.DataParallel(net, device_ids=list(range(args.ngpu)))
    elif args.ngpu > 0:
        net.cuda()
        # torch.cuda.manual_seed(1)  # 注释掉的随机种子设置

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_mode = False  # 强制设置为False（不使用嵌入模式）
    cudnn.benchmark = True  # 启用cuDNN自动调优以提高性能
    proj_dim, featdims = get_feat_dims(args, net, embed_mode=False)  # 获取投影维度和特征维度信息

    return net, device, embed_mode, proj_dim, featdims


# =============================================================================
# 特征提取模块 - Feature Extraction Module
# 功能：负责从模型中提取特征和logits
# =============================================================================

def extract_features(net, data_loader, device, args, featdims, proj_dim, embed_mode, num_classes):
    """
    从数据加载器中提取特征

    Args:
        net: 神经网络模型
        data_loader: 数据加载器
        device: 计算设备
        args: 参数对象
        featdims: 特征维度列表
        proj_dim: 投影维度
        embed_mode: 是否使用嵌入模式
        num_classes: 类别数量

    Returns:
        tuple: (feat_log, logit_log, label_log) - 特征、logits和标签数组
    """
    data_num = len(data_loader.dataset)

    # ============ 内存分配 ============
    if args.large_scale:
        # 大规模模式：使用内存映射文件（只保存最后一层特征）
        feat_log = np.zeros((data_num, featdims[-1]))
        logit_log = np.zeros((data_num, num_classes))
        label_log = np.zeros(data_num)
    else:
        # 小规模模式：使用普通numpy数组（保存所有层特征）
        feat_log = np.zeros((data_num, sum(featdims)))
        logit_log = np.zeros((data_num, num_classes))
        label_log = np.zeros(data_num)

    # ============ 特征提取过程 ============
    net.eval()
    with torch.no_grad():
        with tqdm(total=data_num) as pbar:
            for batch_idx, (inputs, targets) in enumerate(data_loader):
                inputs, targets = inputs.to(device), targets.to(device)
                start_ind = batch_idx * args.test_bs
                end_ind = min((batch_idx + 1) * args.test_bs, len(data_loader.dataset))

                # 从模型中提取特征和logits
                logit_or_projFeat, feature_list = net.feature_list(inputs)

                # 处理特征：获取最后一层并确保维度正确
                feat = feature_list[-1]
                if "resnet50" in args.arch:
                    feat = F.adaptive_avg_pool2d(feature_list[-1], 1).squeeze()

                # 确保特征是2D: (batch, featdim)
                if len(feat.shape) == 4:  # (batch, C, H, W)
                    feat = F.adaptive_avg_pool2d(feat, 1)  # -> (batch, C, 1, 1)
                    feat = feat.squeeze(-1).squeeze(-1)     # -> (batch, C)

                # 保持原始特征 (由 dual_knn.py 处理归一化)
                feat_np = feat.data.cpu().numpy()
                feat_norm = feat_np # 不在这里归一化

                # 保存结果
                feat_log[start_ind:end_ind, :] = feat_norm
                logit_log[start_ind:end_ind] = logit_or_projFeat.data.cpu().numpy()
                label_log[start_ind:end_ind] = targets.data.cpu().numpy()

                pbar.update(args.test_bs)

    return feat_log, logit_log, label_log


def save_features(save_folder, split, feat_log, logit_log, label_log, args, embed_mode, num_classes):
    """
    保存提取的特征到文件

    Args:
        save_folder: 保存目录
        split: 数据集分割（'train' 或 'test'）
        feat_log: 特征数组
        logit_log: logits数组
        label_log: 标签数组
        args: 参数对象
        embed_mode: 嵌入模式标志
        num_classes: 类别数量
    """
    if args.large_scale:
        # 大规模模式：保存为内存映射文件
        feat_file = f"{save_folder}/id_{split}_feat.mmap"
        logit_file = f"{save_folder}/id_{split}_logit.mmap" if not embed_mode else f"{save_folder}/id_{split}_proj.mmap"
        label_file = f"{save_folder}/id_{split}_label.mmap"

        # 为训练集添加样本数量后缀
        if split == "train":
            feat_file = f"{feat_file.split('.')[0]}_{args.id_train_num}.mmap"
            logit_file = f"{logit_file.split('.')[0]}_{args.id_train_num}.mmap"
            label_file = f"{label_file.split('.')[0]}_{args.id_train_num}.mmap"

        # 保存为内存映射文件
        np.save(feat_file.replace('.mmap', '.npy'), feat_log)
        np.save(logit_file.replace('.mmap', '.npy'), logit_log)
        np.save(label_file.replace('.mmap', '.npy'), label_log)
    else:
        # 小规模模式：保存为.npy文件
        save_name = f"{save_folder}/id_{split}_alllayers.npy"
        np.save(save_name, (feat_log.T, logit_log.T, label_log))


# =============================================================================
# 主函数模块 - Main Function Module
# 功能：协调各个模块，执行完整的特征提取流程
# =============================================================================

def main():
    """
    主函数：执行完整的特征提取流程
    """
    # ============ 参数解析 ============
    argparser = FeatExtractArgs()
    args = argparser.get_args()

    # ============ 数据加载 ============
    print("Loading datasets...")
    id_train_loader, id_test_loader, num_classes = get_id_loaders(args)
    ood_loaders, _ = get_cifar_ood_loaders(args)

    # ============ 模型配置 ============
    print(f"Setting up model: {args.arch}")
    net, device, embed_mode, proj_dim, featdims = setup_model(args)

    # ============ 创建保存目录 ============
    save_folder = os.path.join(args.save_folder, args.id_dset)     # 数据集目录
    save_folder = os.path.join(save_folder, f"{args.arch}")       # 模型架构目录
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # ============ 提取ID数据集特征 ============
    print("Extracting features from ID datasets...")
    for split, in_loader in [('train', id_train_loader), ('test', id_test_loader)]:
        print(f"Processing {args.id_dset}-{split}...")

        # 提取特征
        feat_log, logit_log, label_log = extract_features(
            net, in_loader, device, args, featdims, proj_dim, embed_mode, num_classes
        )

        # 保存特征
        save_features(save_folder, split, feat_log, logit_log, label_log,
                     args, embed_mode, num_classes)

    # ============ 提取OOD数据集特征 ============
    print("Extracting features from OOD datasets...")
    for dset_name, out_loader in zip(args.ood_dsets, ood_loaders):
        print(f"Processing OOD dataset: {dset_name}...")

        # 检查是否已存在
        feat_file = f"{save_folder}/ood_{dset_name}_feat.npy"
        if os.path.exists(feat_file) and not args.rerun:
            print(f"Features of {dset_name} already exist. Skipping...")
            continue

        # 提取特征（OOD数据集没有标签，所以只返回特征和logits）
        feat_log, logit_log, _ = extract_features(
            net, out_loader, device, args, featdims, proj_dim, embed_mode, num_classes
        )

        # 保存OOD特征
        np.save(feat_file, feat_log)
        np.save(f"{save_folder}/ood_{dset_name}_logits.npy", logit_log)

    print("Feature extraction completed!")


if __name__ == "__main__":
    main()

