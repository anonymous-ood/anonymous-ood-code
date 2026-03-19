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
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = torch.device("cuda" if self.use_gpu else "cpu")
        
        self.train_mean = None
        self.P_matrix = None 
        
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
        train_norm = self._normalize(train_feat)
        N, D = train_norm.shape
        print(f"📡 拟合双空间KNN: {N}样本, {D}维特征, K={self.K}")

        # 2. PCA 拟合
        if pca_base is not None:
            self.pca = pca_base
            self.train_mean = self.pca.mean_
        else:
            print(f"⚙️ 正在进行 PCA 拟合...")
            self.pca = PCA(n_components=min(D, 512), svd_solver='randomized')
            self.pca.fit(train_norm[:100000] if N > 100000 else train_norm)
            self.train_mean = self.pca.mean_.astype(np.float32)

        if self.n_components is None:
            self.n_components, var_ratio = find_optimal_n_components(self.pca, 0.95)
            print(f"✨ 自动选择主成分维度: {self.n_components} (方差解释率: {var_ratio:.2%})")

        # 3. 投影矩阵
        V = self.pca.components_[:self.n_components]
        self.P_matrix = (V.T @ V).astype(np.float32)

        # 4. 构建 Gallery 并计算统计量 (节省内存：逐个计算)
        print(f"⌛ 正在分空间计算统计量 (为了节省显存)...")
        
        # 核心改进：所有子空间都在中心化后的空间进行
        centered = (train_norm - self.train_mean).astype(np.float32)
        
        # Principal: (N, D) -> (N, K) -> (N, D) 投影回原空间
        V = self.pca.components_[:self.n_components]  # (K, D)
        prin_proj_centered = centered @ V.T @ V  # 先投影到K维，再投影回D维
        train_feat_principal = prin_proj_centered.astype(np.float32)
        
        # Residual: x_res = x_centered - x_principal
        train_feat_residual = (centered - prin_proj_centered).astype(np.float32)
        
        # Original: 使用中心化后的特征（与标准实现一致）
        train_feat_orig_norm = self._normalize(centered).astype(np.float32)
        train_feat_prin_norm = self._normalize(train_feat_principal).astype(np.float32)
        train_feat_res_norm = self._normalize(train_feat_residual).astype(np.float32)
        
        self.gallery_original = train_feat_orig_norm
        self.gallery_principal = train_feat_prin_norm
        self.gallery_residual = train_feat_res_norm
        
        self._compute_single_stat('original')
        self._compute_single_stat('principal')
        self._compute_single_stat('residual')

        print(f"✅ 拟合完成")

    def _compute_single_stat(self, name):
        gallery_np = getattr(self, f'gallery_{name}')
        N = len(gallery_np)
        num_samples = self.loo_sample if (self.loo_sample and self.loo_sample < N) else min(N, 50000)
        indices = np.random.choice(N, num_samples, replace=False)
        
        queries = gallery_np[indices]
        # 在计算时将 gallery 搬运到 GPU
        gallery_gpu = torch.from_numpy(gallery_np).to(self.device)
        
        raw_sim = self._batched_knn(queries, gallery_gpu, k=self.K + 1, is_loo=True)
        self.stats[name] = {'mean': np.mean(raw_sim), 'std': np.std(raw_sim)}
        print(f"📊 {name}空间统计: μ={self.stats[name]['mean']:.4f}, σ={self.stats[name]['std']:.4f}")
        
        # 释放显存
        del gallery_gpu
        if self.use_gpu:
            torch.cuda.empty_cache()

    def _batched_knn(self, queries, gallery_gpu, k, is_loo=False):
        results = []
        if isinstance(queries, np.ndarray):
            queries_torch = torch.from_numpy(queries.astype(np.float32)).to(self.device)
        else:
            queries_torch = queries.to(self.device)
            
        with torch.no_grad():
            for i in range(0, len(queries_torch), self.batch_size):
                batch = queries_torch[i:i+self.batch_size]
                sim = torch.matmul(batch, gallery_gpu.T)
                vals = torch.topk(sim, k=k, dim=1).values
                score = vals[:, -1] if is_loo else vals[:, k-1]
                results.append(score.cpu().numpy())
        return np.concatenate(results)

    def predict(self, test_feat, space='original', use_zscore=True):
        test_norm = self._normalize(test_feat)
        
        # 所有空间都在中心化后的空间进行计算
        centered = (test_norm - self.train_mean).astype(np.float32)
        
        if space == 'original':
            feat_np = self._normalize(centered).astype(np.float32)
        else:
            # Principal: (N, D) -> (N, K) -> (N, D) 投影回原空间
            V = self.pca.components_[:self.n_components]  # (K, D)
            prin_proj_centered = centered @ V.T @ V  # 先投影到K维，再投影回D维
            
            if space == 'principal':
                feat_np = self._normalize(prin_proj_centered).astype(np.float32)
            else: # residual
                # Residual: x_res = x_centered - x_principal
                feat_np = self._normalize(centered - prin_proj_centered).astype(np.float32)
        
        # 搬运 gallery 到 GPU
        gallery_np = getattr(self, f'gallery_{space}')
        gallery_gpu = torch.from_numpy(gallery_np).to(self.device)
        
        raw_sim = self._batched_knn(feat_np, gallery_gpu, self.K)
        
        # 释放显存
        del gallery_gpu
        if self.use_gpu:
            torch.cuda.empty_cache()
            
        if not use_zscore:
            return raw_sim
             
        return (raw_sim - self.stats[space]['mean']) / (self.stats[space]['std'] + 1e-10)
