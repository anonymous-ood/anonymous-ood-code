import argparse
import numpy as np
import os
import torch
import torch.nn as nn

from models.resnet import resnet18, resnet50
from models.densenet import DenseNet3
from models.WideResnet import WideResNet
from models.vit import ViT
from models.swin import swin_v2_b
from models.deit import deit_base_patch16_224

torch.hub.set_dir("./.cache")

def get_model(arch, args:argparse.Namespace, load_file=None, strict=True):
    arch_lower = arch.lower()
    
    # 1. 基础网络构建
    if 'densenet' in arch_lower:
        net = DenseNet3(100, args.num_classes, 12, reduction=0.5, bottleneck=True, dropRate=0.0, normalizer=None)
        in_dim = net.in_planes
    elif 'wrn' in arch_lower:
        net = WideResNet(40, args.num_classes, 2, 0.5)
        in_dim = net.nChannels
    elif 'resnet18' in arch_lower:
        is_cifar = getattr(args, "id_dset", "").lower() in ["cifar10", "cifar-10", "cifar100", "cifar-100"]
        net = resnet18(pretrained=False, num_classes=args.num_classes, cifar=is_cifar)
        in_dim = 512
    elif 'resnet50' in arch_lower:
        is_cifar = getattr(args, "id_dset", "").lower() in ["cifar10", "cifar-10", "cifar100", "cifar-100"]
        net = resnet50(pretrained=False, num_classes=args.num_classes, cifar=is_cifar)
        in_dim = 2048
    elif 'vit' in arch_lower:
        net = ViT('B_16_imagenet1k', pretrained=False, num_classes=args.num_classes)
        in_dim = 768
    elif 'swin' in arch_lower:
        net = swin_v2_b(num_classes=args.num_classes)
        in_dim = 1024
    elif 'deit' in arch_lower:
        net = deit_base_patch16_224(pretrained=False, num_classes=args.num_classes)
        in_dim = 768
    else:
        raise NotImplementedError(f"The architecture {arch} is not implemented.")

    # 2. 加载权重并自动检测 Scheme A/B
    if load_file is not None:
        map_loc = None if (torch.cuda.is_available() and getattr(args, 'ngpu', 1) > 0) else torch.device("cpu")
        ckpt = torch.load(load_file, map_location=map_loc)
        state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
        
        # 自动识别结构
        has_bottleneck = any("bottleneck" in k for k in state_dict.keys())
        has_scheme_b = any("bottleneck.2" in k for k in state_dict.keys())
        has_head = any("head." in k for k in state_dict.keys())
        
        if has_bottleneck or has_head or 'schemea' in arch_lower or 'schemeb' in arch_lower or 'supcon' in arch_lower:
            print(f"🛠️ 正在构建 {arch} 的 Bottleneck/Head 结构...")
            if 'schemeb' in arch_lower or has_scheme_b or has_head:
                # SupCon or Scheme B
                net.bottleneck = nn.Sequential(
                    nn.Linear(in_dim, in_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(in_dim, 128)
                )
            else: # Scheme A
                net.bottleneck = nn.Sequential(
                    nn.Linear(in_dim, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(inplace=True)
                )
                # Scheme A 通常在 bottleneck 后接分类头
                net.fc = nn.Linear(128, args.num_classes)
            
            if hasattr(net, 'classifier'): net.classifier = net.fc

        # 3. 键名清洗
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = k.replace("module.", "").replace("encoder.", "").replace("backbone.", "")
            if "head." in new_key: new_key = new_key.replace("head.", "bottleneck.")
            if "classifier" in new_key: new_key = new_key.replace("classifier", "fc")
            if ".shortcut." in new_key: new_key = new_key.replace(".shortcut.", ".downsample.")
            new_state_dict[new_key] = v
        
        try:
            net.load_state_dict(new_state_dict, strict=True)
            print(f"✅ 权重对齐并加载成功: {load_file}")
        except Exception as e:
            print(f"⚠️ Non-strict 加载: {e}")
            net.load_state_dict(new_state_dict, strict=False)
    
    return net
