"""
DualSpaceKNN OOD检测评估脚本

此脚本使用DualSpaceKNN算法评估模型在OOD（Out-of-Distribution）检测任务上的性能。
算法通过结合原始特征空间和残差空间来提高OOD检测的准确性。

支持的模型架构: WRN, ResNet18, DenseNet, ResNet18_SupCon
支持的数据集: CIFAR-10, CIFAR-100

主要功能:
1. 加载预提取的特征数据
2. 使用DualSpaceKNN模型进行训练和预测
3. 在多个OOD数据集上评估性能
4. 通过不同alpha值融合原始空间和残差空间的得分
5. 生成详细的评估报告和日志

run_dual_knn_final.py --id_dset CIFAR-10 --arch WRN --k 50
"""

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 条件导入，避免测试模式下的依赖问题
if len(sys.argv) > 1 and sys.argv[1] == "--test-format":
    # 测试模式，不导入复杂依赖
    pass
else:
    import numpy as np
    import torch
    import argparse
    import datetime

    # 条件导入DualSpaceKNN，根据选择的版本
    if len(sys.argv) > 1:
        # 解析命令行参数来确定使用哪个版本
        import re
        version_match = re.search(r'--dual_knn_version\s+(\w+)', ' '.join(sys.argv))
        dual_knn_version = version_match.group(1) if version_match else 'current'
    else:
        dual_knn_version = 'current'

    if dual_knn_version == 'git':
        from AI.dual_space_knn.dual_knn_git import DualSpaceKNN, find_optimal_n_components
        print("🔄 使用 Git 版本的 DualSpaceKNN")
    elif dual_knn_version == 'gitcifar':
        from AI.dual_space_knn.dual_knn_gitcifar import DualSpaceKNN, find_optimal_n_components
        print("🔄 使用 Git-CIFAR 版本的 DualSpaceKNN")
    else:
        from AI.dual_space_knn.dual_knn import DualSpaceKNN, find_optimal_n_components
        print("🔄 使用当前版本的 DualSpaceKNN")

    from utils.metrics import get_measures
    from sklearn.decomposition import PCA

def evaluate_ood(id_scores, ood_scores):
    """
    评估OOD检测性能

    Args:
        id_scores: 训练集（ID数据）的异常分数，越低表示越正常
        ood_scores: 测试OOD数据的异常分数

    Returns:
        tuple: (AUROC百分比, FPR95百分比)
            - AUROC: 曲线下面积，值越高表示性能越好
            - FPR95: 假正率95%，值越低表示性能越好
    """
    auroc, _, fpr = get_measures(id_scores, ood_scores)
    return auroc * 100, fpr * 100

OOD_NAME_MAP = {
    "textures": "texture",
    "lsun-r": "lsun_resize",
    "places": "places365",
    "cifar100": "cifar-100",
    "cifar10": "cifar-10",
}

def load_feat_flexible(base_path, prefix):
    """
    灵活加载特征文件，支持单文件、别名映射和 alllayers 模式
    """
    npy_file = os.path.join(base_path, f"{prefix}.npy")
    if os.path.exists(npy_file):
        return np.load(npy_file)

    if "ood_" in prefix:
        parts = prefix.split("_")
        suffix = parts[-1]
        raw_name = "_".join(parts[1:-1])
        mapped = OOD_NAME_MAP.get(raw_name.lower(), None)
        if mapped:
            alt_file = os.path.join(base_path, f"ood_{mapped}_{suffix}.npy")
            if os.path.exists(alt_file):
                return np.load(alt_file)

    if "id_" in prefix:
        split = "train" if "train" in prefix else "test"
        alllayers_file = os.path.join(base_path, f"id_{split}_alllayers.npy")
        if os.path.exists(alllayers_file):
            print(f"📦 从 {alllayers_file} 加载数据...")
            data = np.load(alllayers_file, allow_pickle=True)
            if "feat" in prefix: return data[0].T
            elif "label" in prefix: return data[2]
            elif "logit" in prefix or "proj" in prefix: return data[1].T

    if "ood_" in prefix:
        dataset_name = prefix.replace("ood_", "").replace("_feat", "").replace("_logit", "").replace("_proj", "").lower()
        if os.path.exists(base_path):
            files = os.listdir(base_path)
            aliases = {
                "lsun_resize": ["lsun-r", "lsun_r", "lsun_resize"],
                "textures": ["texture", "textures"],
                "mnist": ["mnist"],
                "emnist": ["emnist"],
                "lsun": ["lsun"],
                "places": ["places365", "places"],
            }
            target_names = aliases.get(dataset_name, [dataset_name])
            for f in files:
                if f.startswith("ood_") and f.endswith("_alllayers.npy"):
                    f_name = f.replace("ood_", "").replace("_alllayers.npy", "").lower()
                    if f_name in target_names:
                        print(f"📦 精确匹配到文件 {f}，正在加载...")
                        alllayers_file = os.path.join(base_path, f)
                        data = np.load(alllayers_file, allow_pickle=True)
                        if "_feat" in prefix: return data[0].T
                        else: return data[1].T

    return None

def save_results_to_file(args, valid_ood_names, single_results, results, alphas, avg_orig_fpr, avg_orig_auroc, best_alpha, best_avg_fpr, best_avg_auroc):
    """
    将评估结果保存到格式化的日志文件

    Args:
        args: 命令行参数对象
        valid_ood_names: 有效的OOD数据集名称列表
        single_results: 单个空间的结果 {'original': {'auroc': [...], 'fpr95': [...]}, 'residual': {...}}
        results: 融合空间的结果 {alpha: {'auroc': [...], 'fpr95': [...]}, ...}
        alphas: alpha值列表 [0.1, 0.2, ..., 0.9]
        avg_orig_fpr: 原始空间的平均FPR95
        avg_orig_auroc: 原始空间的平均AUROC
        best_alpha: 最佳alpha值
        best_avg_fpr: 最佳融合结果的平均FPR95
        best_avg_auroc: 最佳融合结果的平均AUROC
    """
    log_dir = "AI/logs/cifar"
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"cifar_{args.id_dset.lower()}_{args.arch.lower()}_{args.dual_knn_version}_{timestamp}.log"
    filepath = os.path.join(log_dir, filename)

    display_names = [n.upper()[:6] for n in valid_ood_names]

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("="*100 + "\n")
        f.write(f"🚀 DualSpaceKNN 评估结果: {args.id_dset} ({args.arch})\n")
        f.write(f"📅 时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*100 + "\n")
        f.write(f"🔧 配置: K={args.k}, n_components={args.n_components}\n\n")

        # 输出FPR95/AUROC指标表格 (同一行显示)
        table_width = 20 + len(display_names) * 12 + 10  # 调整表格宽度
        f.write("="*table_width + "\n")
        f.write(f"📊 性能指标 (格式: FPR95/AUROC)\n")
        f.write("="*table_width + "\n")
        f.write(f"{'配置':<20} " + " ".join([f"{d:>11}" for d in display_names]) + f"{'平均':>10}\n")
        f.write("-" * table_width + "\n")

        # 原始空间：FPR95/AUROC格式
        orig_combined = [f"{f:.1f}/{a:.1f}" for f, a in zip(single_results['original']['fpr95'], single_results['original']['auroc'])]
        f.write(f"{'原始空间':<20} " + " ".join([f"{v:>11}" for v in orig_combined]) + f"{avg_orig_fpr:.1f}/{avg_orig_auroc:.1f}".rjust(10) + "\n")

        # 残差空间：FPR95/AUROC格式
        res_combined = [f"{f:.1f}/{a:.1f}" for f, a in zip(single_results['residual']['fpr95'], single_results['residual']['auroc'])]
        res_avg_fpr = np.mean(single_results['residual']['fpr95'])
        res_avg_auroc = np.mean(single_results['residual']['auroc'])
        f.write(f"{'残差空间':<20} " + " ".join([f"{v:>11}" for v in res_combined]) + f"{res_avg_fpr:.1f}/{res_avg_auroc:.1f}".rjust(10) + "\n")

        # 融合空间：FPR95/AUROC格式
        for alpha in alphas:
            avg_fpr = np.mean(results[alpha]['fpr95'])
            avg_auroc = np.mean(results[alpha]['auroc'])
            combined = [f"{f:.1f}/{a:.1f}" for f, a in zip(results[alpha]['fpr95'], results[alpha]['auroc'])]
            f.write(f"融合 (α={alpha:.1f}) {'':<8} " + " ".join([f"{v:>11}" for v in combined]) + f"{avg_fpr:.1f}/{avg_auroc:.1f}".rjust(10) + "\n")

        f.write("="*table_width + "\n")
        f.write(f"\n🏆 最佳配置 (α={best_alpha}): FPR95 = {best_avg_fpr:.2f}%, AUROC = {best_avg_auroc:.2f}%\n")
        f.write(f"✅ FPR95相比基准改善: {avg_orig_fpr - best_avg_fpr:.2f} 个百分点\n")
        f.write(f"✅ AUROC相比基准改善: {best_avg_auroc - avg_orig_auroc:.2f} 个百分点\n")
        f.write(f"\n📁 日志保存至: {filepath}\n")

    print(f"\n📝 结果已保存至: {filepath}")

def run_standard_test():
    """
    主测试函数：执行DualSpaceKNN OOD检测评估

    该函数执行完整的评估流程：
    1. 解析命令行参数
    2. 自动配置默认参数
    3. 加载特征数据
    4. 训练DualSpaceKNN模型
    5. 在多个OOD数据集上评估性能
    6. 生成并保存结果报告
    """
    # 命令行参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument('--arch', required=True, help='WRN, ResNet18, DenseNet, ResNet18_SupCon')
    parser.add_argument('--id_dset', required=True, help='CIFAR-10, CIFAR-100')
    parser.add_argument('--k', type=int, default=None, help='KNN的K值，默认根据数据集自动选择')
    parser.add_argument('--n_components', type=int, default=None, help='PCA降维维度，默认自动选择')
    parser.add_argument('--var_threshold', type=float, default=0.95, help='方差阈值，用于自动选择PCA维度')
    parser.add_argument('--dual_knn_version', choices=['current', 'git', 'gitcifar'], default='current',
                        help='选择DualSpaceKNN算法版本: current(当前版本), git(git提交版本), 或 gitcifar(git-cifar备份版本)')
    parser.add_argument('--save_folder', default=os.path.join(PROJECT_ROOT, 'featCache'), help='特征文件存储路径')
    args = parser.parse_args()

    # 自动配置默认参数
    id_name = args.id_dset.upper()
    arch_name = args.arch.upper()

    # 根据数据集大小自动选择K值
    # CIFAR-100类数更多，使用更大的K值以获得更好的统计可靠性
    if args.k is None:
        args.k = 200 if id_name == "CIFAR-100" else 50

    # 根据数据集和模型自动选择PCA降维维度
    # CIFAR-100使用自动模式（基于95%方差阈值自动选择最优维度）
    # CIFAR-10使用预定义的固定维度（基于实验调优的经验值）
    if args.n_components is None:
        if id_name == "CIFAR-100":
            args.n_components = None  # 自动模式：算法基于var_threshold(默认0.95)自动寻找最优维度
        else:  # CIFAR-10
            if "SUPCON" in arch_name:
                args.n_components = 142  # ResNet18_SupCon的经验最优维度（基于实验验证）
            else:
                args.n_components = 9    # 其他模型(DenseNet, ResNet18, WRN)的经验最优维度

    # 构建特征文件路径并加载数据
    base_dir = os.path.join(args.save_folder, args.id_dset, args.arch)

    # 加载训练集特征和标签（用于训练KNN模型）
    id_train_feat = load_feat_flexible(base_dir, "id_train_feat")
    id_train_labels = load_feat_flexible(base_dir, "id_train_label")

    # 加载测试集特征和标签（用于计算ID数据的异常分数基准）
    id_test_feat = load_feat_flexible(base_dir, "id_test_feat")
    id_test_labels = load_feat_flexible(base_dir, "id_test_label")

    # 检查必要文件是否存在
    if id_train_feat is None:
        print(f"❌ 错误: 找不到 {id_name} {args.arch} 的特征文件于 {base_dir}")
        return

    print("="*80)
    print(f"🚀 开始评估: {id_name} | 架构: {args.arch}")
    print(f"🔧 配置: K={args.k}, n_components={'AUTO' if args.n_components is None else args.n_components}")
    print(f"📚 DualSpaceKNN版本: {args.dual_knn_version}")
    print("="*80)

    # 初始化并训练DualSpaceKNN模型
    # DualSpaceKNN结合原始特征空间和残差空间进行OOD检测
    model = DualSpaceKNN(n_components=args.n_components, K=args.k, use_gpu=True)
    model.fit(id_train_feat, id_train_labels)

    # 如果使用自动模式，更新实际选择的PCA维度
    args.n_components = model.n_components

    # 定义OOD数据集列表
    # 基础OOD数据集：各种不同分布的数据集
    # 🎯 对齐 feat_extraction.py 生成的文件名
    base_ood_list = ['KMNIST', 'EMNIST', 'MNIST', 'SVHN', 'Textures', 'LSUN-R', 'LSUN', 'iSUN', 'Places']

    # 根据ID数据集添加对应的OOD数据集
    # CIFAR-10的ID数据集使用CIFAR-100作为OOD，CIFAR-100的ID数据集使用CIFAR-10作为OOD
    ood_list = base_ood_list + (['cifar100'] if id_name == "CIFAR-10" else ['cifar10'])

    # 融合权重参数：用于平衡原始空间和残差空间的重要性
    alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    # 结果存储结构 - 保存AUROC和FPR95两个指标
    results = {alpha: {'auroc': [], 'fpr95': []} for alpha in alphas}  # 各alpha值下的AUROC和FPR95结果
    single_results = {
        'original': {'auroc': [], 'fpr95': []},
        'residual': {'auroc': [], 'fpr95': []}
    }  # 原始和残差空间的单独结果
    valid_ood_names = []  # 成功加载的OOD数据集名称

    # 计算ID测试数据的异常分数（作为基准）
    # original: 原始特征空间的分数
    # residual: 残差空间的分数
    id_score_orig = model.predict(id_test_feat, 'original')
    id_score_res = model.predict(id_test_feat, 'residual')

    # 对每个OOD数据集进行评估
    for ood_name in ood_list:
        # 尝试加载OOD特征文件（优先小写命名）
        ood_feat = load_feat_flexible(base_dir, f"ood_{ood_name.lower()}_feat")
        if ood_feat is None:
            # 兼容处理：尝试大写命名
            ood_feat = load_feat_flexible(base_dir, f"ood_{ood_name.upper()}_feat")
            if ood_feat is None:
                continue  # 跳过不存在的OOD数据集

        # 将成功加载的OOD数据集加入有效列表
        valid_ood_names.append(ood_name)
        print(f"🔍 评估 {ood_name} ({len(valid_ood_names)}/{len(ood_list)})")

        # 计算该OOD数据集在原始空间的异常分数并评估性能
        o_score = model.predict(ood_feat, 'original')
        auroc_o, fpr_o = evaluate_ood(id_score_orig, o_score)
        single_results['original']['auroc'].append(auroc_o)
        single_results['original']['fpr95'].append(fpr_o)
        print(f"   └─ 原始空间: FPR95={fpr_o:.2f}%, AUROC={auroc_o:.2f}%")

        # 计算该OOD数据集在残差空间的异常分数并评估性能
        r_score = model.predict(ood_feat, 'residual')
        auroc_r, fpr_r = evaluate_ood(id_score_res, r_score)
        single_results['residual']['auroc'].append(auroc_r)
        single_results['residual']['fpr95'].append(fpr_r)
        print(f"   └─ 残差空间: FPR95={fpr_r:.2f}%, AUROC={auroc_r:.2f}%")

        # 对每个alpha值，融合原始空间和残差空间的分数并评估性能
        # 融合公式: score = alpha * original_score + (1-alpha) * residual_score
        for alpha in alphas:
            f_id = (alpha * id_score_orig) + ((1 - alpha) * id_score_res)
            f_ood = (alpha * o_score) + ((1 - alpha) * r_score)
            auroc_f, fpr_f = evaluate_ood(f_id, f_ood)
            results[alpha]['auroc'].append(auroc_f)
            results[alpha]['fpr95'].append(fpr_f)

    # 汇总所有评估结果
    # 计算原始空间的平均FPR95作为基准
    avg_orig_fpr = np.mean(single_results['original']['fpr95'])
    avg_orig_auroc = np.mean(single_results['original']['auroc'])

    # 找到所有alpha值中性能最佳的配置（基于FPR95）
    best_avg_fpr, best_avg_auroc, best_alpha = 100, 0, 0
    for alpha in alphas:
        avg_fpr = np.mean(results[alpha]['fpr95'])
        avg_auroc = np.mean(results[alpha]['auroc'])
        if avg_fpr < best_avg_fpr:
            best_avg_fpr, best_avg_auroc, best_alpha = avg_fpr, avg_auroc, alpha

    # 输出最终汇总结果
    print(f"\n📊 评估完成！共评估 {len(valid_ood_names)} 个OOD数据集")
    print(f"🏆 最佳配置 (α={best_alpha}):")
    print(f"   └─ FPR95: {best_avg_fpr:.2f}% (改善: {avg_orig_fpr - best_avg_fpr:+.2f}%)")
    print(f"   └─ AUROC: {best_avg_auroc:.2f}% (改善: {best_avg_auroc - avg_orig_auroc:+.2f}%)")

    # 保存详细结果到日志文件
    save_results_to_file(args, valid_ood_names, single_results, results, alphas, avg_orig_fpr, avg_orig_auroc, best_alpha, best_avg_fpr, best_avg_auroc)

    print(f"\n✅ 评估完成！使用 DualSpaceKNN {args.dual_knn_version} 版本")

# 主程序入口

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test-format":
        # 简单测试输出格式，不依赖其他模块
        print("🧪 测试新的日志输出格式...")

        # 模拟测试数据
        valid_ood_names = ['kmnist', 'emnist', 'mnist']
        display_names = [n.upper()[:6] for n in valid_ood_names]

        single_results = {
            'original': {'auroc': [92.4, 92.87, 97.62], 'fpr95': [7.6, 7.13, 2.38]},
            'residual': {'auroc': [90.1, 90.45, 96.12], 'fpr95': [8.2, 8.45, 3.12]}
        }

        results = {
            0.5: {'auroc': [93.1, 93.45, 98.12], 'fpr95': [6.8, 6.45, 1.88]},
            0.8: {'auroc': [94.2, 94.67, 98.89], 'fpr95': [5.6, 5.23, 1.45]}
        }

        alphas = [0.5, 0.8]
        avg_orig_fpr, avg_orig_auroc = 5.7, 94.3
        best_alpha, best_avg_fpr, best_avg_auroc = 0.8, 4.1, 95.9

        # 创建测试日志
        import datetime
        import os
        log_dir = "AI/logs/test"
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"test_format_{timestamp}.log"
        filepath = os.path.join(log_dir, filename)

        # 模拟参数对象
        class Args:
            def __init__(self):
                self.id_dset = "CIFAR-10"
                self.arch = "DenseNet"
                self.k = 50
                self.n_components = 9

        args = Args()

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("="*100 + "\n")
            f.write(f"🚀 DualSpaceKNN 评估结果: {args.id_dset} ({args.arch})\n")
            f.write(f"📅 时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*100 + "\n")
            f.write(f"🔧 配置: K={args.k}, n_components={args.n_components}\n\n")

            # 输出FPR95/AUROC指标表格 (同一行显示)
            table_width = 20 + len(display_names) * 12 + 10  # 调整表格宽度
            f.write("="*table_width + "\n")
            f.write(f"📊 性能指标 (格式: FPR95/AUROC)\n")
            f.write("="*table_width + "\n")
            f.write(f"{'配置':<20} " + " ".join([f"{d:>11}" for d in display_names]) + f"{'平均':>10}\n")
            f.write("-" * table_width + "\n")

            # 原始空间：FPR95/AUROC格式
            orig_combined = [f"{f:.1f}/{a:.1f}" for f, a in zip(single_results['original']['fpr95'], single_results['original']['auroc'])]
            f.write(f"{'原始空间':<20} " + " ".join([f"{v:>11}" for v in orig_combined]) + f"{avg_orig_fpr:.1f}/{avg_orig_auroc:.1f}".rjust(10) + "\n")

            # 残差空间：FPR95/AUROC格式
            res_combined = [f"{f:.1f}/{a:.1f}" for f, a in zip(single_results['residual']['fpr95'], single_results['residual']['auroc'])]
            res_avg_fpr = sum(single_results['residual']['fpr95']) / len(single_results['residual']['fpr95'])
            res_avg_auroc = sum(single_results['residual']['auroc']) / len(single_results['residual']['auroc'])
            f.write(f"{'残差空间':<20} " + " ".join([f"{v:>11}" for v in res_combined]) + f"{res_avg_fpr:.1f}/{res_avg_auroc:.1f}".rjust(10) + "\n")

            # 融合空间：FPR95/AUROC格式
            for alpha in alphas:
                avg_fpr = sum(results[alpha]['fpr95']) / len(results[alpha]['fpr95'])
                avg_auroc = sum(results[alpha]['auroc']) / len(results[alpha]['auroc'])
                combined = [f"{f:.1f}/{a:.1f}" for f, a in zip(results[alpha]['fpr95'], results[alpha]['auroc'])]
                f.write(f"融合 (α={alpha:.1f}) {'':<8} " + " ".join([f"{v:>11}" for v in combined]) + f"{avg_fpr:.1f}/{avg_auroc:.1f}".rjust(10) + "\n")

            f.write("="*table_width + "\n")
            f.write(f"\n🏆 最佳配置 (α={best_alpha}): FPR95 = {best_avg_fpr:.2f}%, AUROC = {best_avg_auroc:.2f}%\n")
            f.write(f"✅ FPR95相比基准改善: {avg_orig_fpr - best_avg_fpr:.2f} 个百分点\n")
            f.write(f"✅ AUROC相比基准改善: {best_avg_auroc - avg_orig_auroc:.2f} 个百分点\n")
            f.write(f"\n📁 日志保存至: {filepath}\n")

        print(f"✅ 测试日志已保存至: {filepath}")

        # 显示部分结果
        print("\n📄 日志内容预览:")
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                if i < 20:  # 显示前20行
                    print(line.rstrip())
                elif i == 20:
                    print("... (省略)")
                    break

    else:
        run_standard_test()
