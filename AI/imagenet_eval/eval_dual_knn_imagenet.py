import sys
import os
import numpy as np
import torch
import argparse
import time
from sklearn.decomposition import PCA

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from AI.dual_space_knn.dual_knn_git import DualSpaceKNN, find_optimal_n_components
from utils.metrics import get_measures

def evaluate_ood(id_scores, ood_scores):
    # 直接传递相似度分数，让 get_measures 内部处理极性
    auroc, _, fpr = get_measures(id_scores, ood_scores)
    return auroc * 100, fpr * 100

def run_imagenet_eval(model_name):
    # 配置路径
    base_dir = f"featCache/imagenet/{model_name}"
    if not os.path.exists(base_dir):
        base_dir = f"AI/imagenet_eval/{model_name}" # Fallback
    
    log_dir = "AI/logs/imagenet_eval"
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"dual_knn_{model_name}_{timestamp}.log")
    
    # 重定向输出到日志文件和终端
    class Logger(object):
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, "w")
        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()
        def flush(self):
            pass
    
    sys.stdout = Logger(log_file)
    
    print("="*100)
    print(f"🚀 ImageNet DualSpaceKNN 评估: {model_name}")
    print(f"📅 时间: {time.ctime()}")
    print("="*100)

    # 1. 加载 ID 数据
    print("📦 正在加载 ID 特征 (ImageNet-1k Full Train)...")
    id_train_feat_path = os.path.join(base_dir, "id_train_feat_full.mmap")
    if not os.path.exists(id_train_feat_path):
        id_train_feat_path = os.path.join(base_dir, "id_train_feat_1281167.mmap")
    if not os.path.exists(id_train_feat_path):
        id_train_feat_path = os.path.join(base_dir, "id_train_feat_200000.mmap")
    
    id_test_feat_path = os.path.join(base_dir, "id_test_feat.mmap")
    
    if not os.path.exists(id_train_feat_path):
        print(f"❌ 找不到训练集特征: {id_train_feat_path}")
        return
    
    # 自动检测维度
    from AI.benchmark_scorers import get_feat_dim
    feat_dim = get_feat_dim(model_name, True)
    
    print(f"Detected feat_dim: {feat_dim}")
    
    total_train_num = os.path.getsize(id_train_feat_path) // (feat_dim * 4)
    # ✨ 核心策略：加载全量样本作为 Gallery 以获得最佳 OOD 区分度
    print(f"  (加载全量 {total_train_num} 样本作为 Gallery)")
    
    full_train_mmap = np.memmap(id_train_feat_path, dtype='float32', mode='r', shape=(total_train_num, feat_dim))
    # ✨ 内存优化：不再使用 np.array(full_train_mmap) 全量载入，直接操作 memmap
    id_train_feat = full_train_mmap 
    id_train_num = total_train_num
    
    id_test_num = os.path.getsize(id_test_feat_path) // (feat_dim * 4)
    id_test_feat = np.memmap(id_test_feat_path, dtype='float32', mode='r', shape=(id_test_num, feat_dim))
    
    id_train_labels = np.zeros(id_train_num) 

    # 2. 维度选择
    print(f"🔍 正在执行 PCA 维度选择 (还原标杆混合逻辑: 顺序拟合 + 随机统计)...")
    # ⚠️ 还原偏差：顺序采取前 50,000 样本用于 PCA 拟合 (以复现 ~255 维)
    train_sample_pca = id_train_feat[:50000] 
    train_sample_pca = train_sample_pca / (np.linalg.norm(train_sample_pca, axis=1, keepdims=True) + 1e-10)
    pca = PCA().fit(train_sample_pca)
    n_opt, var_covered = find_optimal_n_components(pca, 0.95)
    print(f"✅ 自动选择主成分数: {n_opt} (方差占比: {var_covered:.2%})")

    # 3. 拟合模型
    # ImageNet 建议 K=1000
    K = 1000
    print(f"⚙️ 拟合 DualSpaceKNN 模型 (K={K}, n_components={n_opt})...")
    # 全量训练样本测试：使用全部训练样本计算统计量
    # 注意：这会显著增加计算时间，但在大型数据集上可以提高准确性
    model = DualSpaceKNN(n_components=n_opt, K=K, use_gpu=True, loo_sample=None)
    
    print(f"📊 开始拟合 (Gallery 保持 1.28M)...")
    # 传入预计算好的 pca 以跳过全量 PCA 拟合
    model.fit(id_train_feat, id_train_labels, pca_base=pca)

    # 4. 准备 OOD 数据集
    ood_datasets = ["iNaturalist", "ImageNet-O", "OpenImage-O", "Places", "SUN", "Textures", "NINCO", "MNIST"]
    
    # 5. 执行评估
    alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    results = {alpha: [] for alpha in alphas}  # 存储 (auroc, fpr) 元组
    single_results = {'original': [], 'principal': [], 'residual': []}  # 存储 (auroc, fpr) 元组
    valid_ood_names = []

    print("\n⌛ 正在计算 ID Test 得分...")
    id_score_orig = model.predict(id_test_feat, 'original', use_zscore=True)
    id_score_prin = model.predict(id_test_feat, 'principal', use_zscore=True)
    id_score_res = model.predict(id_test_feat, 'residual', use_zscore=True)

    for ood_name in ood_datasets:
        ood_feat_file = os.path.join(base_dir, f"ood_{ood_name}_feat.mmap")
        
        if not os.path.exists(ood_feat_file):
            print(f"⚠️ 跳过 {ood_name}: 特征文件不存在")
            continue
            
        n_samples = os.path.getsize(ood_feat_file) // (feat_dim * 4)
        if n_samples == 0:
            print(f"⚠️ 跳过 {ood_name}: 特征文件为空")
            continue
            
        ood_feat = np.memmap(ood_feat_file, dtype='float32', mode='r', shape=(n_samples, feat_dim))
        
        # 检查是否为全零特征 (可能是因为数据集加载失败导致的)
        if np.all(ood_feat[0] == 0):
            print(f"❌ 警告: {ood_name} 特征全为零！这通常是因为数据集路径错误或文件缺失导致的加载失败。")
            if ood_name == "OpenImage-O":
                print("   (OpenImage-O 数据集问题已确认: OOD-detection/openimage_o/test 目录为空)")
            continue

        valid_ood_names.append(ood_name)
        print(f"\n🔍 评估 {ood_name} ({n_samples} 样本):")
        
        # 原始空间
        ood_score_orig = model.predict(ood_feat, 'original', use_zscore=True)
        auroc_o, fpr_o = evaluate_ood(id_score_orig, ood_score_orig)
        single_results['original'].append((auroc_o, fpr_o))
        
        # 主空间
        ood_score_prin = model.predict(ood_feat, 'principal', use_zscore=True)
        auroc_p, fpr_p = evaluate_ood(id_score_prin, ood_score_prin)
        single_results['principal'].append((auroc_p, fpr_p))

        # 残差空间
        ood_score_res = model.predict(ood_feat, 'residual', use_zscore=True)
        auroc_r, fpr_r = evaluate_ood(id_score_res, ood_score_res)
        single_results['residual'].append((auroc_r, fpr_r))
        
        print(f"  - 原始空间: AUROC={auroc_o:.2f}, FPR95={fpr_o:.2f}")
        print(f"  - 主空间  : AUROC={auroc_p:.2f}, FPR95={fpr_p:.2f}")
        print(f"  - 残差空间: AUROC={auroc_r:.2f}, FPR95={fpr_r:.2f}")

        for alpha in alphas:
            f_score_id = (alpha * id_score_orig) + ((1 - alpha) * id_score_res)
            f_score_ood = (alpha * ood_score_orig) + ((1 - alpha) * ood_score_res)
            auroc_f, fpr_f = evaluate_ood(f_score_id, f_score_ood)
            results[alpha].append((auroc_f, fpr_f))

    # 6. 汇总表格
    if not valid_ood_names:
        print("❌ 没有有效的 OOD 评估结果。")
        return

    print("\n" + "="*140)
    header = f"{'配置':<30} " + " ".join([f"{d[:11]:>12}" for d in valid_ood_names]) + f"{'平均':>12}"
    print(header)
    print("-" * 140)
    
    for name in ['original', 'principal', 'residual']:
        # AUROC 行
        auroc_values = [v[0] for v in single_results[name]]
        avg_auroc = np.mean(auroc_values)
        row_auroc = f"{name+'_only (AUROC)':<30} " + " ".join([f"{v:>12.2f}" for v in auroc_values]) + f"{avg_auroc:>12.2f}"
        print(row_auroc)

        # FPR95 行
        fpr_values = [v[1] for v in single_results[name]]
        avg_fpr = np.mean(fpr_values)
        row_fpr = f"{name+'_only (FPR95)':<30} " + " ".join([f"{v:>12.2f}" for v in fpr_values]) + f"{avg_fpr:>12.2f}"
        print(row_fpr)
        print()
    
    print("-" * 140)
    for alpha in alphas:
        # AUROC 行
        auroc_values = [v[0] for v in results[alpha]]
        avg_auroc = np.mean(auroc_values)
        row_auroc = f"α={alpha:.1f} (融合, AUROC) {'':<12} " + " ".join([f"{v:>12.2f}" for v in auroc_values]) + f"{avg_auroc:>12.2f}"
        print(row_auroc)

        # FPR95 行
        fpr_values = [v[1] for v in results[alpha]]
        avg_fpr = np.mean(fpr_values)
        row_fpr = f"α={alpha:.1f} (融合, FPR95) {'':<12} " + " ".join([f"{v:>12.2f}" for v in fpr_values]) + f"{avg_fpr:>12.2f}"
        print(row_fpr)
        print()
    print("="*140)
    
    print(f"\n✅ 评估完成! 日志保存至: {log_file}")
    # 恢复 stdout
    sys.stdout = sys.stdout.terminal

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_imagenet_eval(sys.argv[1])
    else:
        for model in ["resnet50_ce", "resnet50_supcon"]:
            if os.path.exists(f"AI/imagenet_eval/{model}"):
                run_imagenet_eval(model)

