import os, sys

if __package__ == None:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.imagenet import ImageNet
from dataset.imagenet_ood import iNaturalist, ImageNetO, OpenImageO, Places, SUN, Textures, NINCO, SSB_Hard, MNIST, SVHN, LSUN, LSUN_Resize, iSUN, EMNIST, KMNIST
from dataset.cifar import Cifar10, Cifar100

# 这里需要包装一下 CIFAR，因为它的接口和 ImageNetO 等略有不同
class CIFAR10Wrapper(Cifar10):
    def __init__(self, split, trf=None, trf_type="test", trf_idSet="imagenet", model="resnet", sample_num=None):
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/cifar10")
        train = (split == "train")
        # 如果没有提供 trf，需要根据 trf_type 和 trf_idSet 来推断 (这里简化处理，假设已经提供了 trf 或者使用默认)
        super().__init__(root=root, train=train, transform=trf, download=True, sample_num=sample_num)
        self.name = "cifar10"

class CIFAR100Wrapper(Cifar100):
    def __init__(self, split, trf=None, trf_type="test", trf_idSet="imagenet", model="resnet", sample_num=None):
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/cifar100")
        train = (split == "train")
        super().__init__(root=root, train=train, transform=trf, download=True, sample_num=sample_num)
        self.name = "cifar100"

DATASETS = {
    "textures": Textures,
    "texture": Textures,
    "imagenet": ImageNet,
    "inat": iNaturalist,
    "inaturalist": iNaturalist,
    "places": Places,
    "sun": SUN,
    "imagenet_o": ImageNetO,
    "openimage_o": OpenImageO,
    "ninco": NINCO,
    "ssb_hard": SSB_Hard,
    "mnist": MNIST,
    "svhn": SVHN,
    "lsun": LSUN,
    "lsun_resize": LSUN_Resize,
    "lsun-r": LSUN_Resize,
    "isun": iSUN,
    "emnist": EMNIST,
    "kmnist": KMNIST,
    "cifar10": CIFAR10Wrapper,
    "cifar-10": CIFAR10Wrapper,
    "cifar100": CIFAR100Wrapper,
    "cifar-100": CIFAR100Wrapper,
    "places365": Places,
    "tiny": Textures # Temporary alias or placeholder if tiny is not found
}
NAMES = {
    "textures": "Textures",
    "imagenet": "ImageNet",
    "inat": "iNaturalist",
    "places": "Places",
    "sun": "SUN",
    "imagenet_o": "ImageNet-O",
    "openimage_o": "OpenImage-O",
    "ninco": "NINCO",
    "ssb_hard": "SSB-Hard",
    "mnist": "MNIST",
    "svhn": "SVHN",
    "lsun": "LSUN",
    "lsun_resize": "LSUN-R",
    "isun": "iSUN",
    "emnist": "EMNIST",
    "kmnist": "KMNIST",
    "cifar10": "CIFAR-10",
    "cifar100": "CIFAR-100",
    "places365": "Places365",
    "tiny": "Tiny-ImageNet"
}

def get_dataset(name:str, split:str, \
    trf=None, trf_type:str="test", trf_idSet:str="imagenet", \
    data_sample_num=None, model="resnet"):
    """
    Get the dataset

    Args:
        name(str):      The dataset name
        split(str):     The split. "train" or "test"
        trf (torchvision.Transforms):       The transform to apply on the dataset. Will overwrite "trf_type" and "try_idSet"
        trf_type(str):  The transform mode. "train" or "test". For inferring the transform if "trf" is absent
        trf_idSet(str):    The in distribution dataset name. For inferring the transform if "trf" is absent
        model (str):    Model could impact the data transform used. Currently it is true for ViT v.s resnet on imagenet
    """ 
    name = name.lower()

    # parse the cifar name
    if name == "cifar" and split == "test":
        if trf_idSet == "cifar10":
            name = "cifar100"
        elif trf_idSet == 'cifar100':
            name = "cifar10"
        else:
            raise NotImplementedError

    assert name in DATASETS.keys(), \
        "The required dataset {} is not supported. Allowed datasets: \n {}".format(name, DATASETS.keys())
    # import pdb;pdb.set_trace()
    if data_sample_num is None:
        return DATASETS[name](split=split, trf=trf, trf_type=trf_type, trf_idSet = trf_idSet, model=model)
    else:
        return DATASETS[name](split=split, trf=trf, trf_type=trf_type, trf_idSet = trf_idSet, model=model, sample_num=data_sample_num)
if __name__ == "__main__":
    import torchvision.transforms as transforms
    import torch
    dset = get_dataset("textures", split="test", trf_type="test", trf_idSet="imagenet")
    trf = torch.nn.Sequential(
        transforms.CenterCrop(10),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    )
    dset_trf = get_dataset("textures", split="test",trf = trf, trf_type="test", trf_idSet="imagenet")
    import pdb;pdb.set_trace()

