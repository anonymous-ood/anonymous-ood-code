import os, sys
import torch.utils.data as data
import torchvision.datasets as dset
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Prefer configurable DATA_ROOT; fall back to repo-local OOD-detection
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(ROOT_DIR, "OOD-detection"))
DATASET_ROOT = os.path.dirname(os.path.abspath(__file__))


def default_loader(path):
	from PIL import Image, ImageFile
	ImageFile.LOAD_TRUNCATED_IMAGES = True
	try:
		return Image.open(path).convert('RGB')
	except Exception as e:
		print(f"\n⚠️ 警告: 无法加载图像 {path}: {e}。使用虚拟全零图像代替。", flush=True)
		return Image.new('RGB', (224, 224), (0, 0, 0))

def default_flist_reader(flist):
	"""
	flist format: impath label\nimpath label\n
	"""
	imlist = []
	with open(flist, 'r') as rf:
		for line in rf.readlines():
			data = line.strip().rsplit(maxsplit=1)
			if len(data) == 2:
				impath, imlabel = data
			else:
				impath, imlabel = data[0], 0
			imlist.append( (impath, int(imlabel)) )

	return imlist

class ImageFilelist(data.Dataset):
	def __init__(self, root, flist, transform=None, target_transform=None,
			flist_reader=default_flist_reader, loader=default_loader):
		self.root   = root
		self.imlist = flist_reader(flist)
		self.transform = transform
		self.target_transform = target_transform
		self.loader = loader

	def __getitem__(self, index):
		impath, target = self.imlist[index]
		img_path = os.path.join(self.root,impath)
		if not os.path.exists(img_path):
			# Return a dummy image if file doesn't exist
			import torch
			img = torch.zeros(3, 224, 224)  # dummy image
		else:
			img = self.loader(img_path)
			if self.transform is not None:
				img = self.transform(img)
		if self.target_transform is not None:
			target = self.target_transform(target)

		return img, target

	def __len__(self):
		return len(self.imlist)


class Base(data.Dataset):
    """A wrapper of datasets"""
    def __init__(self, split="test", trf=None, trf_type="test", trf_idSet="cifar100", model="resnet"):
        super().__init__()
        self.dataset = None
        self.name = None

    def __getitem__(self, index):
        return self.dataset.__getitem__(index)
    
    def __len__(self):
        return len(self.dataset)

