import os
import sys
import numpy as np
import torch
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
from scipy.special import softmax

# Add current and parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ood_scores.get_scorers import get_scorer

def cal_metrics(id_scores, ood_scores):
    """Calculate AUROC and FPR95."""
    scores = np.concatenate([id_scores, ood_scores])
    labels = np.concatenate([np.ones_like(id_scores), np.zeros_like(ood_scores)])
    auroc = roc_auc_score(labels, scores)
    
    # FPR95
    id_scores = np.sort(id_scores)
    threshold = id_scores[int(0.05 * len(id_scores))]
    fpr95 = np.sum(ood_scores >= threshold) / len(ood_scores)
    
    return auroc, fpr95

def estimate_weights_bias(features, logits):
    """Estimate linear layer weights and bias from features and logits."""
    print(f"Estimating weights/bias from {features.shape} matrix...")
    try:
        from sklearn.linear_model import LinearRegression
        reg = LinearRegression(fit_intercept=True)
        reg.fit(features, logits)
        return reg.coef_, reg.intercept_
    except Exception as e:
        print(f"Error estimating weights: {e}")
        return None, None

class Args:
    def __init__(self, id_dset, arch, num_classes):
        self.id_dset = id_dset
        self.arch = arch
        self.num_classes = num_classes
        self.save_folder = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "featCache"))
        self.large_scale = (id_dset.lower() == "imagenet")
        self.id_train_num = 1281167 if self.large_scale else 50000
        self.id_train_size_total = self.id_train_num
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ngpu = 1 if torch.cuda.is_available() else 0
        self.test_bs = 200
        self.feat_norm = False
        self.whiten_data = True
        self.alpha = 1e-5
        self.mode = "disc"
        self.feat_space = 0
        self.topk_principal = 1000
        self.center_style = "CENTER"
        self.score_g = "ClsEucl"
        self.score_h = "CenterEucl"
        self.sample_ratio = 1.0
        self.residual_dim = None
        self.neco_dim = 512
        self.num_disc = None
        self.num_disc_res = None
        self.res_dist_weight = None
        self.proj_error_th = 0
        self.ablation_num = None

def get_feat_dim(arch, large_scale):
    arch = arch.lower()
    if 'resnet50' in arch: return 2048
    if 'resnet18' in arch: return 512
    if 'wrn' in arch: return 128
    if 'densenet' in arch: return 342 if not large_scale else 1024 # DenseNet-121 on ImageNet is usually 1024
    if 'vit' in arch or 'deit' in arch: return 768
    if 'swin' in arch: return 1024
    return 512 # Default

def load_custom_features(args, id=False, ood_name=None, split="test"):
    save_folder = os.path.join(args.save_folder, args.id_dset, args.arch)
    feat_dim = get_feat_dim(args.arch, args.large_scale)
    
    # Check alternative path for resnet50_ce features
    alt_save_folder = None
    if args.arch == "resnet50_ce":
        alt_save_folder = os.path.join(os.path.dirname(args.save_folder), "AI", "imagenet_eval", "resnet50_ce")

    if id:
        if args.large_scale:
            if split == "train":
                feat_file = os.path.join(save_folder, "id_train_feat_1281167.mmap")
                if not os.path.exists(feat_file):
                    feat_file = os.path.join(save_folder, "id_train_feat_full.mmap")
                if not os.path.exists(feat_file):
                    feat_file = os.path.join(save_folder, "id_train_feat_200000.mmap")
            else:
                feat_file = os.path.join(save_folder, "id_test_feat.mmap")
            
            logit_file = feat_file.replace("_feat", "_logit")
            label_file = feat_file.replace("_feat", "_label")
            
            if not os.path.exists(feat_file) and alt_save_folder:
                if split == "train":
                    alt_feat_file = os.path.join(alt_save_folder, "id_train_feat_200000.mmap")
                    if not os.path.exists(alt_feat_file):
                        alt_feat_file = os.path.join(alt_save_folder, "id_train_feat_full.mmap")
                else:
                    alt_feat_file = os.path.join(alt_save_folder, "id_test_feat.mmap")

                if os.path.exists(alt_feat_file):
                    feat_file = alt_feat_file
                    logit_file = feat_file.replace("_feat", "_score")
            label_file = feat_file.replace("_feat", "_label")
            
            if not os.path.exists(feat_file):
                raise FileNotFoundError(f"Feature file not found: {feat_file}")
            
            if not os.path.exists(logit_file) and "full" in logit_file:
                alt_logit = logit_file.replace("_full", "_200000")
                if os.path.exists(alt_logit):
                    feat_file = feat_file.replace("_full", "_200000")
                    logit_file = alt_logit
                    label_file = label_file.replace("_full", "_200000")

            file_size = os.path.getsize(feat_file)
            num_samples = file_size // (feat_dim * 4)
            feat = np.memmap(feat_file, dtype='float32', mode='r', shape=(num_samples, feat_dim))
            logit = np.memmap(logit_file, dtype='float32', mode='r', shape=(num_samples, args.num_classes))
            
            if os.path.exists(label_file):
                label = np.memmap(label_file, dtype='float32', mode='r', shape=(num_samples,))
            else:
                label = np.argmax(logit, axis=1).astype('float32')
            
            return np.array(feat), np.array(logit), np.array(label)
        else:
            feat = np.load(os.path.join(save_folder, f"id_{split}_feat.npy"))
            logit = np.load(os.path.join(save_folder, f"id_{split}_logit.npy"))
            label = np.load(os.path.join(save_folder, f"id_{split}_label.npy"))
            return feat, logit, label
    else:
        if args.large_scale:
            feat_file = os.path.join(save_folder, f"ood_{ood_name}_feat.mmap")
            logit_file = os.path.join(save_folder, f"ood_{ood_name}_score.mmap")
            
            if not os.path.exists(feat_file) and alt_save_folder:
                alt_feat_file = os.path.join(alt_save_folder, f"ood_{ood_name}_feat.mmap")
                alt_logit_file = os.path.join(alt_save_folder, f"ood_{ood_name}_score.mmap")
                if os.path.exists(alt_feat_file):
                    feat_file = alt_feat_file
                    logit_file = alt_logit_file
            
            if not os.path.exists(feat_file):
                feat_file_npy = feat_file.replace(".mmap", ".npy")
                if os.path.exists(feat_file_npy):
                    feat = np.load(feat_file_npy)
                    logit_file_npy = logit_file.replace(".mmap", ".npy")
                    logit = np.load(logit_file_npy) if os.path.exists(logit_file_npy) else None
                    return feat, logit
                raise FileNotFoundError(f"OOD feature file not found: {feat_file}")

            file_size = os.path.getsize(feat_file)
            num_samples = file_size // (feat_dim * 4)
            feat = np.memmap(feat_file, dtype='float32', mode='r', shape=(num_samples, feat_dim))
            logit = np.memmap(logit_file, dtype='float32', mode='r', shape=(num_samples, args.num_classes)) if os.path.exists(logit_file) else None
            return np.array(feat), np.array(logit) if logit is not None else None
        else:
            feat = np.load(os.path.join(save_folder, f"ood_{ood_name}_feat.npy"))
            logit_path = os.path.join(save_folder, f"ood_{ood_name}_logit.npy")
            logit = np.load(logit_path) if os.path.exists(logit_path) else None
            return feat, logit

def eval_scorer(scorer_name, args, id_train_data, id_test_data, ood_names, W, b):
    id_train_feat, id_train_logit, id_train_label = id_train_data
    id_test_feat, id_test_logit, _ = id_test_data
    results = []
    
    print(f"  --> Scorer: {scorer_name}")
    try:
        scorer = get_scorer(scorer_name, args)
        
        # Fit scorer
        if hasattr(scorer, "append_features") and scorer_name != "klmatch":
            fit_idx = np.random.choice(len(id_train_feat), min(len(id_train_feat), 200000), replace=False)
            try:
                scorer.append_features(id_train_feat[fit_idx], id_train_logit[fit_idx], id_train_label[fit_idx], ID=True)
            except:
                scorer.append_features(id_train_feat[fit_idx], id_train_label[fit_idx], ID=True)
        
        if scorer_name in ["vim", "react", "diceood", "residual", "line", "fdb"]:
            if W is not None and b is not None:
                scorer.fit(W, b)
            else:
                print(f"    Skipping {scorer_name}: requires weights/bias")
                return []
        else:
            scorer.fit()
        
        # Calculate ID scores
        print(f"    Calculating ID scores...")
        if scorer_name in ["msp", "energy", "maxlogit"]:
            id_test_scores = []
            for i in range(0, len(id_test_logit), 5000):
                batch = id_test_logit[i:i+5000]
                if scorer_name == "msp": id_test_scores.extend([scorer.cal_score(softmax(l)) for l in batch])
                else: id_test_scores.extend([scorer.cal_score(l) for l in batch])
        elif scorer_name in ["mahavanilla", "mahaplusplus"]:
            id_test_scores = [scorer.cal_score(f) for f in id_test_feat]
        else:
            try: id_test_scores = scorer.cal_score(id_test_feat, id_test_logit)
            except: id_test_scores = scorer.cal_score(id_test_feat)
        
        id_test_scores = np.array(id_test_scores).flatten()

        # Evaluate OOD datasets
        for ood_name in ood_names:
            print(f"    Evaluating OOD: {ood_name}")
            ood_feat, ood_logit = load_custom_features(args, id=False, ood_name=ood_name)
            if ood_logit is None and W is not None: ood_logit = ood_feat @ W.T + b
            
            if scorer_name in ["msp", "energy", "maxlogit"]:
                ood_scores = []
                for i in range(0, len(ood_logit), 5000):
                    batch = ood_logit[i:i+5000]
                    if scorer_name == "msp": ood_scores.extend([scorer.cal_score(softmax(l)) for l in batch])
                    else: ood_scores.extend([scorer.cal_score(l) for l in batch])
            elif scorer_name in ["mahavanilla", "mahaplusplus"]:
                ood_scores = [scorer.cal_score(f) for f in ood_feat]
            else:
                try: ood_scores = scorer.cal_score(ood_feat, ood_logit)
                except: ood_scores = scorer.cal_score(ood_feat)
            
            auroc, fpr95 = cal_metrics(id_test_scores, np.array(ood_scores).flatten())
            results.append({"Architecture": args.arch, "Scorer": scorer_name, "OOD": ood_name, "AUROC": auroc, "FPR95": fpr95})
            print(f"      {ood_name} AUROC: {auroc:.4f}")
            
    except Exception as e:
        print(f"    Failed {scorer_name}: {e}")
        import traceback
        traceback.print_exc()
    
    return results

def run_benchmark(target_dsets=None, target_archs=None):
    if target_dsets is None: target_dsets = ["CIFAR-10", "CIFAR-100", "imagenet"]
    
    scorers_to_test = ["msp", "energy", "mahavanilla", "knn", "vim", "maxlogit", "klmatch", "react", "odin", "fdb", "neco", "wdiscood"]

    for id_dset in target_dsets:
        is_imagenet = (id_dset.lower() == "imagenet")
        num_classes = 1000 if is_imagenet else (10 if id_dset == "CIFAR-10" else 100)
        
        if is_imagenet:
            archs = target_archs if target_archs else ["resnet50_ce", "vit", "swin", "deit"]
            output_file_template = "AI/benchmark_results/imagenet_{arch}_benchmarks.csv"
        else:
            archs = target_archs if target_archs else ["WRN", "DenseNet", "ResNet18"]
            output_file_template = f"AI/benchmark_results/{id_dset.lower()}_benchmarks_full.csv"

        for arch in archs:
            output_file = output_file_template.format(arch=arch)
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            
            print(f"\n{'='*20} Evaluating {arch} on {id_dset} {'='*20}")
            args = Args(id_dset, arch, num_classes)
            
            try:
                id_train_data = load_custom_features(args, id=True, split="train")
                id_test_data = load_custom_features(args, id=True, split="test")
                print(f"Loaded ID train: {id_train_data[0].shape}, ID test: {id_test_data[0].shape}")
                
                # Estimate weights/bias
                subset_size = min(10000, len(id_train_data[0]))
                subset_indices = np.random.choice(len(id_train_data[0]), subset_size, replace=False)
                W, b = estimate_weights_bias(id_train_data[0][subset_indices], id_train_data[1][subset_indices])
                if W is None:
                    W = np.random.randn(args.num_classes, id_train_data[0].shape[1]) * 0.01
                    b = np.zeros(args.num_classes)
            except Exception as e:
                print(f"Error loading features for {id_dset} {arch}: {e}")
                continue

            arch_path = os.path.join(args.save_folder, id_dset, arch)
            if not os.path.exists(arch_path) and arch == "resnet50_ce":
                arch_path = os.path.join(os.path.dirname(args.save_folder), "AI", "imagenet_eval", "resnet50_ce")

            if not os.path.exists(arch_path):
                print(f"Arch path not found: {arch_path}")
                continue
            
            ext = ".mmap" if is_imagenet else ".npy"
            ood_names = sorted(list(set([f[4:-(len(ext)+5)] for f in os.listdir(arch_path) if f.startswith("ood_") and (f.endswith(f"_feat{ext}") or f.endswith("_feat.npy"))])))
            if is_imagenet:
                priority_ood = ["Textures", "SUN", "Places", "iNaturalist", "ImageNet-O", "OpenImage-O", "NINCO", "MNIST"]
                ood_names = [o for o in ood_names if any(p.lower() in o.lower() for p in priority_ood)]

            all_results = []
            for scorer_name in scorers_to_test:
                all_results.extend(eval_scorer(scorer_name, args, id_train_data, id_test_data, ood_names, W, b))

        if all_results:
            df = pd.DataFrame(all_results)
            df["ID Dataset"] = id_dset
            df = df.rename(columns={"OOD": "OOD Dataset"})
            df.to_csv(output_file, index=False)
            print(f"Results saved to {output_file}")

if __name__ == "__main__":
    import argparse as ap
    parser = ap.ArgumentParser()
    parser.add_argument("--dsets", nargs="+", default=["imagenet"])
    parser.add_argument("--archs", nargs="+", default=None)
    args_p = parser.parse_args()
    run_benchmark(args_p.dsets, args_p.archs)
