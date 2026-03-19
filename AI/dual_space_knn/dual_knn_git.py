import sys
import os
import numpy as np
import torch
from sklearn.decomposition import PCA

class DualSpaceKNN:
    def __init__(self, n_components=9, K=1000, id_train_size_total=1281167, loo_sample=None, use_gpu=True, batch_size=256):
        self.n_components = n_components
        self.K = K # 🎯 强制锁定 K，不再进行比例缩放
        self.loo_sample = loo_sample
        self.batch_size = batch_size
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        self.train_mean = None
        self.P_matrix = None
        self.gallery_original = None
        self.gallery_principal = None
        self.gallery_residual = None
        self.stats = {}

    def _normalize(self, x):
        if isinstance(x, torch.Tensor):
            return x / (torch.norm(x, p=2, dim=1, keepdim=True) + 1e-10)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)

    def fit(self, train_feat, train_labels=None, pca_base=None):
        # 1. 原始特征归一化
        train_norm = self._normalize(train_feat)
        N, D = train_norm.shape
        print(f"📡 拟合双空间KNN: {N}样本, {D}维特征, 强制 K={self.K}")

        rng = np.random.RandomState(42)
        
        # 2. 均值计算：标杆 μ_orig=0.768 说明均值必须基于全局随机采样
        self.train_mean = np.mean(train_norm[rng.choice(N, min(N, 100000), replace=False)], axis=0)

        # 3. PCA 拟合：外部传入的是顺序拟合的结果 (以对齐 255 维)
        if pca_base is not None:
            self.pca = pca_base
        else:
            print(f"⚙️ 正在进行 PCA 拟合 (顺序采样 50,000)...")
            self.pca = PCA(n_components=self.n_components if self.n_components else 0.95, svd_solver='auto')
            self.pca.fit(train_norm[:50000])

        # 4. 投影矩阵
        V = self.pca.components_[:self.n_components] if self.n_components else self.pca.components_
        self.P_matrix = V.T @ V

        print(f"⌛ 构建 Gallery (对齐标杆混合逻辑)...")
        self.gallery_original = train_norm.astype(np.float32)
        
        # 主空间：直接投影
        self.gallery_principal = self._normalize(train_norm @ self.P_matrix.T).astype(np.float32)
        
        # 残差空间：中心化计算 (以对齐 μ_res=0.33)
        centered = train_norm - self.train_mean
        res_vec = centered - (centered @ self.P_matrix.T)
        self.gallery_residual = self._normalize(res_vec).astype(np.float32)

        self._compute_all_stats_fast()

    def _compute_all_stats_fast(self):
        N = len(self.gallery_original)
        rng = np.random.RandomState(42)
        # ⚠️ 还原逻辑：统计量采样必须是全局随机采样
        num_samples = self.loo_sample if self.loo_sample else min(N, 20000)
        indices = rng.choice(N, num_samples, replace=False)

        for name in ['original', 'principal', 'residual']:
            gallery_data = getattr(self, f'gallery_{name}')
            gallery_t = torch.from_numpy(gallery_data).to(self.device)
            queries = gallery_t[indices]
            
            # 使用更高效的矩阵乘法
            raw_sim = self._batched_knn(queries, gallery_t, k=self.K + 1, is_loo=True)
            self.stats[name] = {'mean': np.mean(raw_sim), 'std': np.std(raw_sim)}
            print(f"📊 {name}空间统计: μ={self.stats[name]['mean']:.4f}, σ={self.stats[name]['std']:.4f}")
            del gallery_t, queries
            torch.cuda.empty_cache()

    def _batched_knn(self, queries, gallery, k, is_loo=False):
        results = []
        if not isinstance(queries, torch.Tensor):
            queries = torch.from_numpy(queries.astype(np.float32)).to(self.device)
        
        N_q = len(queries)
        print(f"      [KNN] 计算 {N_q} 个查询 against {len(gallery)} Gallery...")
        
        with torch.no_grad():
            for i in range(0, N_q, self.batch_size):
                if i % (self.batch_size * 10) == 0:
                    print(f"      [KNN] 进度: {i}/{N_q}...")
                batch = queries[i:i+self.batch_size]
                sim = torch.matmul(batch, gallery.T)
                vals = torch.topk(sim, k=k, dim=1).values
                score = vals[:, -1] if is_loo else vals[:, k-1]
                results.append(score.cpu().numpy())
        return np.concatenate(results)

    def predict(self, test_feat, space='original', use_zscore=True):
        test_norm = self._normalize(test_feat)
        if space == 'original':
            feat = test_norm
            gallery_data = self.gallery_original
        elif space == 'principal':
            feat = self._normalize(test_norm @ self.P_matrix.T)
            gallery_data = self.gallery_principal
        else: # residual
            res_vec = test_norm - (test_norm @ self.P_matrix.T)
            feat = self._normalize(res_vec)
            gallery_data = self.gallery_residual

        gallery_t = torch.from_numpy(gallery_data).to(self.device)
        raw_sim = self._batched_knn(feat, gallery_t, self.K)
        del gallery_t
        torch.cuda.empty_cache()
        if not use_zscore: return raw_sim
        return (raw_sim - self.stats[space]['mean']) / (self.stats[space]['std'] + 1e-10)

def find_optimal_n_components(pca, variance_threshold=0.95):
    cumulative_variance_ratio = np.cumsum(pca.explained_variance_ratio_)
    optimal_n = np.where(cumulative_variance_ratio >= variance_threshold)[0][0] + 1
    return optimal_n, cumulative_variance_ratio[optimal_n-1]
