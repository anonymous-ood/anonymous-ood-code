"""
The KNN-ood score: https://arxiv.org/abs/2204.06507
Code adopted from original implementation: https://github.com/deeplearning-wisc/knn-ood
"""
import os, sys
import pdb
import numpy as np
import torch
from torch.autograd import Variable

from .scorer_base import ScorerBaseFeature 
from utils.utils import _to_np, _to_tensor


class KNN(ScorerBaseFeature):
    def __init__(self, args):
        super().__init__(args)
        self.normalizer = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-10)
        # top-k number. The K_full is the value used when the entire training set is used for fitting.
        if self.args.id_dset == "imagenet":
            self.K_full = 1000       
        elif self.args.id_dset == "CIFAR-100":
            self.K_full = 200
        elif self.args.id_dset == "CIFAR-10":
            self.K_full = 50
        else:
            raise NotImplementedError

        # total train data number
        self.id_train_size_total = self.args.id_train_size_total
        self.K_scale = 1
        self.K = round(self.K_full * self.K_scale)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = getattr(self.args, "knn_batch_size", 2048)
        self.gallery = None
    
    def fit(self):
        feats = self.normalizer(self.id_feats.astype(np.float32))
        self.gallery = torch.from_numpy(feats).to(self.device)
        # fit K_scale
        self.K_scale = float(self.id_feats.shape[0]) / float(self.id_train_size_total)
        self.K = round(self.K_full * self.K_scale)
    
    def cal_score(self, feat):
        squeeze_output = False 
        if len(feat.shape) == 1:
            feat = feat[None, :]
            squeeze_output = True
        feat = self.normalizer(feat.astype(np.float32))

        scores_chunks = []
        k = min(self.K, self.gallery.shape[0])
        with torch.no_grad():
            for start in range(0, feat.shape[0], self.batch_size):
                end = min(start + self.batch_size, feat.shape[0])
                q = torch.from_numpy(feat[start:end]).to(self.device)
                sim = torch.matmul(q, self.gallery.T)
                topk = torch.topk(sim, k=k, dim=1).values  # k个最大相似度
                kth_sim = topk[:, -1]
                kth_dist = 2.0 - 2.0 * kth_sim  # 归一化向量的L2^2距离
                scores_chunks.append((-kth_dist).cpu().numpy())
        scores = np.concatenate(scores_chunks, axis=0)
        if squeeze_output:
            return scores[0]
        else:
            return scores




