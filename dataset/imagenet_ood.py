"""Datasets for ImageNet-1k"""
import os, sys
import torchvision.datasets as dset
import torchvision.transforms as transforms

if __package__ == None:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.datasets_base import Base, DATA_ROOT, DATASET_ROOT, ImageFilelist
from dataset.transforms import get_cifar_transforms, get_imgNet_transforms, get_transforms

class Textures(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__()
        self.name = "Textures"

        self.data_dir = os.path.join(DATA_ROOT, "dtd/images")
        assert os.path.exists(self.data_dir), "Please download the Textures dataset.{}".format(self.data_dir)

        if split == "test":
            if trf is None:
                self.transform = get_transforms(trf_idSet, trf_type, resize_and_crop=True, model=model)
            else:
                self.transform = trf
        else:
            raise NotImplementedError

        self.dataset = dset.ImageFolder(
            root = self.data_dir,
            transform=self.transform
        )

class iNaturalist(Base):
    def __init__(self, split="train", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "iNaturalist"

        # transform
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)

        # dataset
        root_path = os.path.join(DATA_ROOT, "iNaturalist")
        self.dataset = dset.ImageFolder(
            root=root_path,
            transform=trf
        )


class SUN(Base):
    def __init__(self, split="train", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "SUN"

        # transform
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)

        # dataset
        root_path = os.path.join(DATA_ROOT, "SUN")
        self.dataset = dset.ImageFolder(
            root=root_path,
            transform=trf
        )


class Places(Base):
    def __init__(self, split="train", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "Places"

        # transform
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)

        # dataset
        root_path = os.path.join(DATA_ROOT, "Places")
        self.dataset = dset.ImageFolder(
            root=root_path,
            transform=trf
        )




class ImageNetO(Base):
    def __init__(self, split="train", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "ImageNet-O"

        # transform
        if trf is None:
            trf = get_transforms(dataset="imagenet", mode=trf_type, model=model)

        # dataset
        # 兼容性修复：ImageNet-O 下载解压后通常包含一个同名子目录
        root_path = os.path.join(DATA_ROOT, "imagenet-o/imagenet-o")
        if not os.path.exists(root_path):
            root_path = os.path.join(DATA_ROOT, "imagenet-o")
            
        self.dataset = dset.ImageFolder(
            root=root_path,
            transform=trf
        )


class OpenImageO(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "OpenImage-O"

        # transform
        if trf is None:
            trf = get_transforms(dataset="imagenet", mode=trf_type, model=model)

        # dataset - Need to read from the list
        datalist = os.path.join(DATASET_ROOT, "datalists/openimage_o.txt")
        root_path = os.path.join(DATA_ROOT, f"openimage_o/{split}")
        self.dataset = ImageFilelist(root=root_path, flist=datalist, transform=trf)


class NINCO(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "NINCO"

        # transform
        if trf is None:
            trf = get_transforms(dataset="imagenet", mode=trf_type, model=model)

        # dataset
        root_path = os.path.join(DATA_ROOT, "NINCO")
        if not os.path.exists(root_path):
            root_path = os.path.join(DATA_ROOT, "ninco")
            
        self.dataset = dset.ImageFolder(
            root=root_path,
            transform=trf
        )


class SSB_Hard(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "SSB-Hard"

        # transform
        if trf is None:
            trf = get_transforms(dataset="imagenet", mode=trf_type, model=model)

        # dataset
        # 兼容性修复：SSB-Hard 可能在单独目录，也可能在 ninco 的子目录下
        possible_paths = [
            os.path.join(DATA_ROOT, "ssb_hard"),
            os.path.join(DATA_ROOT, "SSB-Hard"),
            os.path.join(DATA_ROOT, "ninco/SSB_hard")
        ]
        root_path = possible_paths[0]
        for p in possible_paths:
            if os.path.exists(p):
                root_path = p
                break
            
        self.dataset = dset.ImageFolder(
            root=root_path,
            transform=trf
        )
    

class MNIST(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "MNIST"

        # transform
        if trf is None:
            trf = get_transforms(dataset="imagenet", mode=trf_type, model=model)

        # dataset
        root_path = os.path.join(DATA_ROOT, "mnist")
        self.dataset = dset.MNIST(
            root=root_path,
            train=(split == "train"),
            download=True,
            transform=transforms.Compose([
                transforms.Lambda(lambda x: x.convert("RGB")),
                trf
            ])
        )


if __name__ == "__main__":
    dataset = OpenImageO(split="test", trf_type="test", trf_idSet="imagenet")
    import pdb; pdb.set_trace()


class SVHN(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "SVHN"
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)
        root_path = os.path.join(DATA_ROOT, "svhn")
        self.dataset = dset.SVHN(
            root=root_path,
            split=split,
            download=True,
            transform=trf
        )

class LSUN(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "LSUN"
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)
        root_path = os.path.join(DATA_ROOT, "LSUN")
        self.dataset = dset.ImageFolder(root=root_path, transform=trf)

class LSUN_Resize(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "LSUN-R"
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)
        root_path = os.path.join(DATA_ROOT, "LSUN_resize")
        # 如果内层还有 LSUN_resize 目录且里面直接是图片，我们应该使用外层目录作为 ImageFolder 的 root
        # 这样 ImageFolder 会把内层目录识别为一个类
        self.dataset = dset.ImageFolder(root=root_path, transform=trf)

class iSUN(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "iSUN"
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)
        root_path = os.path.join(DATA_ROOT, "iSUN")
        self.dataset = dset.ImageFolder(root=root_path, transform=trf)

class EMNIST(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "EMNIST"
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)
        root_path = os.path.join(DATA_ROOT, "emnist")
        self.dataset = dset.EMNIST(
            root=root_path,
            split="letters",
            train=(split == "train"),
            download=True,
            transform=transforms.Compose([
                transforms.Lambda(lambda x: x.convert("RGB")),
                trf
            ])
        )

class KMNIST(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "KMNIST"
        if trf is None:
            trf = get_transforms(dataset="imagenet", mode=trf_type, model=model)
        root_path = os.path.join(DATA_ROOT, "kmnist")
        self.dataset = dset.KMNIST(
            root=root_path,
            train=(split == "train"),
            download=True,
            transform=transforms.Compose([
                transforms.Lambda(lambda x: x.convert("RGB")),
                trf
            ])
        )

class CIFAR10(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "CIFAR-10"
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)
        root_path = os.path.join(DATA_ROOT, "cifar10")
        self.dataset = dset.CIFAR10(root=root_path, train=(split=="train"), transform=trf, download=True)

class CIFAR100(Base):
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="imagenet", model="resnet"):
        super().__init__(split, trf_type, trf_idSet)
        self.name = "CIFAR-100"
        if trf is None:
            trf = get_transforms(dataset=trf_idSet, mode=trf_type, model=model)
        root_path = os.path.join(DATA_ROOT, "cifar100")
        self.dataset = dset.CIFAR100(root=root_path, train=(split=="train"), transform=trf, download=True)
