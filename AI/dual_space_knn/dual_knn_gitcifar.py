import numpy as np
import torch
from sklearn.decomposition import PCA

def find_optimal_n_components(pca, variance_threshold=0.95):
    """根据方差阈值自动寻找最优主成分数量"""
    cumulative_variance_ratio = np.cumsum(pca.explained_variance_ratio_)
    optimal_n = np.where(cumulative_variance_ratio >= variance_threshold)[0][0] + 1
    return optimal_n, cumulative_variance_ratio[optimal_n-1]

class DualSpaceKNN:
    def __init__(self, n_components=9, K=50, loo_sample=None, use_gpu=True, batch_size=256):
        self.n_components = n_components
        self.K = K
        self.loo_sample = loo_sample
        self.batch_size = batch_size
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        
        self.train_mean = None
        self.P_matrix = None 
        self.residual_projection = None
        
        self.gallery_original = None
        self.gallery_principal = None
        self.gallery_residual = None
        self.stats = {}

    def _normalize(self, x):
        """强制L2归一化"""
        if isinstance(x, torch.Tensor):
            return x / (torch.norm(x, p=2, dim=1, keepdim=True) + 1e-10)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)

    def fit(self, train_feat, train_labels=None, pca_base=None):
        # 1. 首先进行全局归一化
        print("归一化训练特征...")
        train_feat = self._normalize(train_feat)
        N, D = train_feat.shape
        print(f"📡 拟合双空间KNN (CIFAR 精准复现版): {N}样本, {D}维特征, K={self.K}")

        # 2. PCA 拟合 (在归一化空间进行)
        if pca_base is not None:
            self.pca = pca_base
            self.train_mean = self.pca.mean_
        else:
            print(f"⚙️ 正在进行 PCA 拟合 (基于归一化特征)...")
            # 采样拟合以加速
            self.pca = PCA(n_components=min(D, 512), svd_solver='randomized')
            self.pca.fit(train_feat[:100000] if N > 100000 else train_feat)
            self.train_mean = self.pca.mean_

        if self.n_components is None:
            self.n_components, var_ratio = find_optimal_n_components(self.pca, 0.95)
            print(f"✨ 自动选择主成分维度: {self.n_components} (方差解释率: {var_ratio:.2%})")

        # 3. 投影矩阵 (基于 PCA 主成分)
        V = self.pca.components_[:self.n_components]
        self.P_matrix = V.T @ V

        # 4. 构建 Gallery (精准还原历史标杆 Logic: Uncentered Projection/Residual)
        print(f"⌛ 正在构建 GPU Gallery (Uncentered Logic)...")
        self.gallery_original = torch.from_numpy(train_feat.astype(np.float32)).to(self.device)
        
        # 主空间 Gallery: 直接投影 (不使用 mean)
        train_prin = train_feat @ self.P_matrix.T
        self.gallery_principal = self._normalize(torch.from_numpy(train_prin.astype(np.float32)).to(self.device))
        
        # 残差空间 Gallery: 直接相减 (不使用 mean)
        train_res = train_feat - train_prin
        self.gallery_residual = self._normalize(torch.from_numpy(train_res.astype(np.float32)).to(self.device))

        print(f"✅ Gallery 构建完成")
        self._compute_all_stats_fast()

    def _compute_all_stats_fast(self):
        N = len(self.gallery_original)
        num_samples = self.loo_sample if (self.loo_sample and self.loo_sample < N) else min(N, 50000)
        indices = np.random.choice(N, num_samples, replace=False)

        for name in ['original', 'principal', 'residual']:
            gallery = getattr(self, f'gallery_{name}')
            queries = gallery[indices].cpu().numpy()
            # 严格 LOO
            scores = self._batched_knn(queries, gallery, k=self.K + 1, is_loo=True)
            self.stats[name] = {'mean': np.mean(scores), 'std': np.std(scores)}
            print(f"📊 {name}空间统计: μ={self.stats[name]['mean']:.4f}, σ={self.stats[name]['std']:.4f}")

    def _batched_knn(self, queries, gallery, k, is_loo=False):
        results = []
        if isinstance(queries, np.ndarray):
            queries = torch.from_numpy(queries.astype(np.float32)).to(self.device)
            
        with torch.no_grad():
            for i in range(0, len(queries), self.batch_size):
                batch = queries[i:i+self.batch_size]
                sim = torch.matmul(batch, gallery.T)
                vals = torch.topk(sim, k=k, dim=1).values
                score = vals[:, -1] if is_loo else vals[:, k-1]
                results.append(score.cpu().numpy())
        return np.concatenate(results)

    def predict(self, test_feat, space='original', use_zscore=True):
        # 1. 预归一化
        test_norm = self._normalize(test_feat)
        
        if space == 'original':
            feat = test_norm
            gallery = self.gallery_original
        elif space == 'principal':
            # 与 fit 保持一致: Uncentered Projection
            feat_p = test_norm @ self.P_matrix.T
            feat = self._normalize(feat_p)
            gallery = self.gallery_principal
        else: # residual
            # 与 fit 保持一致: Uncentered Residual
            feat_r = test_norm - (test_norm @ self.P_matrix.T)
            feat = self._normalize(feat_r)
            gallery = self.gallery_residual
        
        raw_sim = self._batched_knn(feat, gallery, self.K)
        
        if not use_zscore:
            return raw_sim
             
        return (raw_sim - self.stats[space]['mean']) / (self.stats[space]['std'] + 1e-10)
