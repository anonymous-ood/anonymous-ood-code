import os
import sys
import numpy as np
import torch
from .scorer_base import ScorerBaseFeature
from utils.utils import _to_np, _to_tensor

class MahaPlusPlus(ScorerBaseFeature):
    def __init__(self, args):
        super().__init__(args)
        self.normalizer = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-10)
        self.mean = None
        self.precision = None

    def fit(self):
        # 1. L2 Normalize ID features
        print("Maha++: Normalizing training features...")
        normalized_feats = self.normalizer(self.id_feats.astype(np.float32))
        
        # 2. Calculate class means
        self.num_class = int(self.id_labels.max() + 1)
        self.mean = []
        for i in range(self.num_class):
            self.mean.append(np.mean(normalized_feats[self.id_labels == i], axis=0))
        self.mean = np.array(self.mean)
        
        # 3. Calculate precision (inverse covariance)
        print("Maha++: Calculating precision matrix...")
        centered_feats = normalized_feats - self.mean[self.id_labels]
        # Use a small regularization term for stability
        cov = np.cov(centered_feats.T) + 1e-6 * np.eye(centered_feats.shape[1])
        self.precision = np.linalg.pinv(cov)
        
        self.mean = _to_tensor(self.mean, device=self.device)
        self.precision = _to_tensor(self.precision, device=self.device)

    def cal_score(self, feats):
        if len(feats.shape) == 1:
            feats = feats[None, :]
        
        # 1. L2 Normalize test features
        feats = self.normalizer(feats.astype(np.float32))
        feats = _to_tensor(feats, device=self.device)
        
        # 2. Calculate Mahalanobis distance
        # We process in batches if feats is large to avoid OOM
        batch_size = 5000
        final_scores = []
        
        for start in range(0, feats.shape[0], batch_size):
            end = min(start + batch_size, feats.shape[0])
            batch_feats = feats[start:end]
            
            batch_scores = []
            for i in range(self.num_class):
                diff = batch_feats - self.mean[i]
                # dist = diff @ precision @ diff.T
                dist = torch.mm(torch.mm(diff, self.precision), diff.t()).diag()
                batch_scores.append(-dist)
            
            batch_scores = torch.stack(batch_scores, dim=0)
            final_scores.append(torch.max(batch_scores, dim=0).values)
            
        final_scores = torch.cat(final_scores, dim=0)
        return _to_np(final_scores)
