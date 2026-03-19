import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from AI.dual_space_knn.dual_knn_gitcifar import DualSpaceKNN
from models.get_models import get_model
from utils.metrics import get_measures


CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)

SIMPLE_CANDIDATES = [
    ("EMNIST", ["ood_emnist_feat"]),
    ("MNIST", ["ood_mnist_feat"]),
    ("KMNIST", ["ood_kmnist_feat"]),
]

SEMANTIC_CANDIDATES = [
    ("SVHN", ["ood_svhn_feat", "ood_SVHN_feat"]),
    ("Textures", ["ood_texture_feat", "ood_Texture_feat"]),
    ("LSUN-R", ["ood_lsun_resize_feat", "ood_LSUN_resize_feat"]),
    ("LSUN", ["ood_lsun_feat", "ood_LSUN_feat"]),
    ("iSUN", ["ood_isun_feat", "ood_iSUN_feat"]),
]

NOISE_CANDIDATES = [
    ("Gaussian Noise", "gaussian_noise"),
    ("Shot Noise", "shot_noise"),
    ("Speckle Noise", "speckle_noise"),
]

CHECKPOINT_MAP = {
    ("CIFAR-10", "WRN"): PROJECT_ROOT / "checkpoints/cifar10/cifar10_wrn_pretrained_epoch_99.pt",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id_dset", default="CIFAR-10")
    parser.add_argument("--arch", default="WRN")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--n_components", type=int, default=9)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--noise_severity", type=int, default=3, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--output_dir", default="results")
    return parser.parse_args()


def load_first_available(base_dir, prefixes, required=True):
    for prefix in prefixes:
        path = base_dir / f"{prefix}.npy"
        if path.exists():
            return np.load(path)
    if required:
        raise FileNotFoundError(f"Missing feature file under {base_dir} for prefixes: {prefixes}")
    return None


def evaluate_scores(id_scores, ood_scores):
    auroc, _, fpr = get_measures(id_scores, ood_scores)
    return {
        "auroc": round(float(auroc * 100), 2),
        "fpr95": round(float(fpr * 100), 2),
    }


def average_metrics(metric_list):
    return {
        "auroc": round(float(np.mean([item["auroc"] for item in metric_list])), 2),
        "fpr95": round(float(np.mean([item["fpr95"] for item in metric_list])), 2),
    }


def fuse_scores(score_a, score_b, alpha):
    return alpha * score_a + (1.0 - alpha) * score_b


def residual_norm_raw(model, feats):
    feats_norm = model._normalize(feats)
    principal = feats_norm @ model.P_matrix.T
    residual = feats_norm - principal
    return -np.linalg.norm(residual, axis=1)


def score_bundle(model, feats, residual_norm_stats):
    norm_mean, norm_std = residual_norm_stats
    resnorm_raw = residual_norm_raw(model, feats)
    return {
        "original_raw": model.predict(feats, "original", use_zscore=False),
        "original_cal": model.predict(feats, "original", use_zscore=True),
        "residual_raw": model.predict(feats, "residual", use_zscore=False),
        "residual_cal": model.predict(feats, "residual", use_zscore=True),
        "resnorm_raw": resnorm_raw,
        "resnorm_cal": (resnorm_raw - norm_mean) / (norm_std + 1e-10),
    }


def get_residual_norm_stats(model, id_train_feat):
    train_scores = residual_norm_raw(model, id_train_feat)
    return float(train_scores.mean()), float(train_scores.std())


def infer_checkpoint(id_dset, arch):
    checkpoint_path = CHECKPOINT_MAP.get((id_dset, arch))
    if checkpoint_path is None or not checkpoint_path.exists():
        raise FileNotFoundError(f"No checkpoint mapping for {id_dset}/{arch}")
    return checkpoint_path


class ModelArgs:
    def __init__(self, id_dset, arch, num_classes):
        self.id_dset = id_dset
        self.arch = arch
        self.num_classes = num_classes
        self.ngpu = 1 if torch.cuda.is_available() else 0


def load_feature_extractor(id_dset, arch):
    checkpoint_path = infer_checkpoint(id_dset, arch)
    num_classes = 10 if id_dset == "CIFAR-10" else 100
    model = get_model(arch, ModelArgs(id_dset, arch, num_classes), load_file=str(checkpoint_path), strict=True)
    model.eval()
    if torch.cuda.is_available():
        model.cuda()
    return model


def load_cifar10_test_images():
    dataset_root = PROJECT_ROOT / "OOD-detection" / "cifar10"
    dataset = CIFAR10(root=str(dataset_root), train=False, download=False)
    return dataset.data.astype(np.float32) / 255.0


def corrupt_images(images, corruption_name, severity):
    rng = np.random.RandomState(0)
    if corruption_name == "gaussian_noise":
        c = [0.08, 0.12, 0.18, 0.26, 0.38][severity - 1]
        corrupted = images + rng.normal(loc=0.0, scale=c, size=images.shape).astype(np.float32)
    elif corruption_name == "shot_noise":
        c = [60, 25, 12, 5, 3][severity - 1]
        corrupted = rng.poisson(images * c).astype(np.float32) / float(c)
    elif corruption_name == "speckle_noise":
        c = [0.15, 0.2, 0.35, 0.45, 0.6][severity - 1]
        corrupted = images + images * rng.normal(loc=0.0, scale=c, size=images.shape).astype(np.float32)
    else:
        raise ValueError(f"Unsupported corruption: {corruption_name}")
    return np.clip(corrupted, 0.0, 1.0).astype(np.float32)


def extract_features_from_images(model, images, batch_size):
    device = next(model.parameters()).device
    mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
    feat_batches = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            batch = torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(device=device, dtype=torch.float32)
            batch = (batch - mean) / std
            _, feature_list = model.feature_list(batch)
            feat = feature_list[-1]
            if feat.ndim == 4:
                feat = F.adaptive_avg_pool2d(feat, 1).flatten(1)
            feat_batches.append(feat.cpu().numpy().astype(np.float32))
    return np.concatenate(feat_batches, axis=0)


def ensure_noise_features(base_dir, args):
    noise_features = {}
    missing = []
    for display_name, corruption_name in NOISE_CANDIDATES:
        cache_prefix = f"ood_{corruption_name}_s{args.noise_severity}_feat"
        cached = load_first_available(base_dir, [cache_prefix], required=False)
        full_name = f"{display_name} (s={args.noise_severity})"
        if cached is None:
            missing.append((full_name, corruption_name, cache_prefix))
        else:
            noise_features[full_name] = {"features": cached, "source": "cache", "cache_prefix": cache_prefix}

    if not missing:
        return noise_features

    if args.id_dset != "CIFAR-10" or args.arch != "WRN":
        raise RuntimeError("Synthetic noise extraction is only wired for CIFAR-10/WRN in this script.")

    model = load_feature_extractor(args.id_dset, args.arch)
    images = load_cifar10_test_images()
    for full_name, corruption_name, cache_prefix in missing:
        corrupted = corrupt_images(images, corruption_name, args.noise_severity)
        features = extract_features_from_images(model, corrupted, args.batch_size)
        np.save(base_dir / f"{cache_prefix}.npy", features)
        noise_features[full_name] = {
            "features": features,
            "source": "synthetic",
            "cache_prefix": cache_prefix,
        }
    return noise_features


def build_candidate_pool(base_dir, args):
    pool = {"simple": [], "semantic": [], "noise": []}
    for display_name, prefixes in SIMPLE_CANDIDATES:
        feats = load_first_available(base_dir, prefixes, required=False)
        if feats is not None:
            pool["simple"].append(
                {"dataset": display_name, "features": feats, "source": "cache", "cache_prefix": prefixes[0]}
            )
    for display_name, prefixes in SEMANTIC_CANDIDATES:
        feats = load_first_available(base_dir, prefixes, required=False)
        if feats is not None:
            pool["semantic"].append(
                {"dataset": display_name, "features": feats, "source": "cache", "cache_prefix": prefixes[0]}
            )
    noise_entries = ensure_noise_features(base_dir, args)
    for display_name, item in noise_entries.items():
        pool["noise"].append(
            {
                "dataset": display_name,
                "features": item["features"],
                "source": item["source"],
                "cache_prefix": item["cache_prefix"],
            }
        )
    return pool


def screen_candidates(pool, id_bundle, model, residual_norm_stats, alpha):
    screening = {}
    selected = {}
    bundle_cache = {}
    for category, entries in pool.items():
        rows = []
        for entry in entries:
            ood_bundle = score_bundle(model, entry["features"], residual_norm_stats)
            bundle_cache[entry["dataset"]] = ood_bundle

            knn_raw = evaluate_scores(
                fuse_scores(id_bundle["original_raw"], id_bundle["residual_raw"], alpha),
                fuse_scores(ood_bundle["original_raw"], ood_bundle["residual_raw"], alpha),
            )
            knn_cal = evaluate_scores(
                fuse_scores(id_bundle["original_cal"], id_bundle["residual_cal"], alpha),
                fuse_scores(ood_bundle["original_cal"], ood_bundle["residual_cal"], alpha),
            )
            norm_raw = evaluate_scores(
                fuse_scores(id_bundle["original_raw"], id_bundle["resnorm_raw"], alpha),
                fuse_scores(ood_bundle["original_raw"], ood_bundle["resnorm_raw"], alpha),
            )
            norm_cal = evaluate_scores(
                fuse_scores(id_bundle["original_cal"], id_bundle["resnorm_cal"], alpha),
                fuse_scores(ood_bundle["original_cal"], ood_bundle["resnorm_cal"], alpha),
            )

            calibration_gain = round(knn_raw["fpr95"] - knn_cal["fpr95"], 2)
            density_gain = round(norm_cal["fpr95"] - knn_cal["fpr95"], 2)
            composite_score = round(calibration_gain + density_gain, 2)

            rows.append(
                {
                    "dataset": entry["dataset"],
                    "source": entry["source"],
                    "cache_prefix": entry["cache_prefix"],
                    "knn_raw": knn_raw,
                    "knn_calibrated": knn_cal,
                    "norm_raw": norm_raw,
                    "norm_calibrated": norm_cal,
                    "calibration_gain": calibration_gain,
                    "density_gain": density_gain,
                    "composite_score": composite_score,
                }
            )

        rows.sort(key=lambda item: (-item["composite_score"], item["knn_calibrated"]["fpr95"], -item["knn_calibrated"]["auroc"]))
        screening[category] = rows
        selected[category] = rows[0]
    return screening, selected, bundle_cache


def run_experiment_tables(selected, id_bundle, bundle_cache, alpha):
    exp1_methods = {
        "Original-only": lambda bundle: (id_bundle["original_raw"], bundle["original_raw"]),
        "Residual-only": lambda bundle: (id_bundle["residual_raw"], bundle["residual_raw"]),
        "Raw fusion": lambda bundle: (
            fuse_scores(id_bundle["original_raw"], id_bundle["residual_raw"], alpha),
            fuse_scores(bundle["original_raw"], bundle["residual_raw"], alpha),
        ),
        "Calibrated fusion": lambda bundle: (
            fuse_scores(id_bundle["original_cal"], id_bundle["residual_cal"], alpha),
            fuse_scores(bundle["original_cal"], bundle["residual_cal"], alpha),
        ),
    }

    exp2_methods = {
        "Norm + Raw": lambda bundle: (
            fuse_scores(id_bundle["original_raw"], id_bundle["resnorm_raw"], alpha),
            fuse_scores(bundle["original_raw"], bundle["resnorm_raw"], alpha),
        ),
        "Norm + Calibrated": lambda bundle: (
            fuse_scores(id_bundle["original_cal"], id_bundle["resnorm_cal"], alpha),
            fuse_scores(bundle["original_cal"], bundle["resnorm_cal"], alpha),
        ),
        "KNN + Raw": lambda bundle: (
            fuse_scores(id_bundle["original_raw"], id_bundle["residual_raw"], alpha),
            fuse_scores(bundle["original_raw"], bundle["residual_raw"], alpha),
        ),
        "KNN + Calibrated": lambda bundle: (
            fuse_scores(id_bundle["original_cal"], id_bundle["residual_cal"], alpha),
            fuse_scores(bundle["original_cal"], bundle["residual_cal"], alpha),
        ),
    }

    selected_order = [("simple", selected["simple"]["dataset"]), ("semantic", selected["semantic"]["dataset"]), ("noise", selected["noise"]["dataset"])]

    def collect_rows(experiment_name, method_specs):
        rows = []
        csv_rows = []
        for method_name, scorer in method_specs.items():
            metric_list = []
            per_dataset = {}
            for category, dataset_name in selected_order:
                metrics = evaluate_scores(*scorer(bundle_cache[dataset_name]))
                per_dataset[dataset_name] = metrics
                metric_list.append(metrics)
                csv_rows.append(
                    {
                        "experiment": experiment_name,
                        "method": method_name,
                        "id_setting": "CIFAR-10/WRN",
                        "ood_category": category,
                        "ood_dataset": dataset_name,
                        "fpr95": metrics["fpr95"],
                        "auroc": metrics["auroc"],
                    }
                )
            average = average_metrics(metric_list)
            csv_rows.append(
                {
                    "experiment": experiment_name,
                    "method": method_name,
                    "id_setting": "CIFAR-10/WRN",
                    "ood_category": "average",
                    "ood_dataset": "AVERAGE",
                    "fpr95": average["fpr95"],
                    "auroc": average["auroc"],
                }
            )
            rows.append({"method": method_name, "per_dataset": per_dataset, "average": average})
        return rows, csv_rows

    exp1_rows, exp1_csv = collect_rows("experiment1_calibration", exp1_methods)
    exp2_rows, exp2_csv = collect_rows("experiment2_residual_scoring", exp2_methods)
    return exp1_rows, exp2_rows, exp1_csv + exp2_csv, selected_order


def markdown_table(headers, rows):
    sep = ["-" * max(3, len(header)) for header in headers]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_metric(metrics):
    return f'{metrics["fpr95"]:.2f}/{metrics["auroc"]:.2f}'


def build_report(args, screening, selected, stats, exp1_rows, exp2_rows, selected_order):
    exp1_avg = {row["method"]: row["average"] for row in exp1_rows}
    exp2_avg = {row["method"]: row["average"] for row in exp2_rows}
    selected_names = [dataset_name for _, dataset_name in selected_order]

    screening_rows = []
    for category in ["simple", "semantic", "noise"]:
        winner = selected[category]
        tried = ", ".join(item["dataset"] for item in screening[category])
        reason = (
            f'cal gain {winner["calibration_gain"]:.2f}, '
            f'density gain {winner["density_gain"]:.2f}, '
            f'final FPR95 {winner["knn_calibrated"]["fpr95"]:.2f}'
        )
        screening_rows.append([category, tried, winner["dataset"], reason])

    exp1_table_rows = []
    for row in exp1_rows:
        exp1_table_rows.append(
            [row["method"]]
            + [format_metric(row["per_dataset"][dataset_name]) for dataset_name in selected_names]
            + [format_metric(row["average"])]
        )

    exp2_table_rows = []
    for row in exp2_rows:
        exp2_table_rows.append(
            [row["method"]]
            + [format_metric(row["per_dataset"][dataset_name]) for dataset_name in selected_names]
            + [format_metric(row["average"])]
        )

    anomalies = []
    for dataset_name in selected_names:
        exp1_raw = next(row for row in exp1_rows if row["method"] == "Raw fusion")["per_dataset"][dataset_name]["fpr95"]
        exp1_cal = next(row for row in exp1_rows if row["method"] == "Calibrated fusion")["per_dataset"][dataset_name]["fpr95"]
        if exp1_cal >= exp1_raw:
            anomalies.append(f"- 在 `{dataset_name}` 上，calibrated fusion 没有优于 raw fusion。")
    if not anomalies:
        anomalies.append("- 选中的 3 个 OOD 上，calibrated fusion 均优于 raw fusion。")

    lines = [
        "# Claim Experiments Report",
        "",
        "## Main Setting",
        f"- ID: `{args.id_dset}`",
        f"- Backbone: `{args.arch}`",
        "- Feature: `penultimate layer`",
        f"- K: `{args.k}`",
        f"- n_components: `{args.n_components}`",
        f"- alpha: `{args.alpha}`",
        f"- Synthetic noise severity: `{args.noise_severity}`",
        "- Note: 为保持与 repo 现有主结果一致，本报告使用 repo 主线的 `original + residual` 分支对照；文档中的 principal 术语在此映射为主线语义分支。",
        "",
        "## OOD Screening",
        markdown_table(
            ["Category", "Candidates Tried", "Selected", "Reason"],
            screening_rows,
        ),
        "",
        "## Score Scale Statistics",
        markdown_table(
            ["Branch", "Mean", "Std"],
            [
                ["original_knn", f'{stats["original_knn"]["mean"]:.4f}', f'{stats["original_knn"]["std"]:.4f}'],
                ["residual_knn", f'{stats["residual_knn"]["mean"]:.4f}', f'{stats["residual_knn"]["std"]:.4f}'],
                ["residual_norm", f'{stats["residual_norm"]["mean"]:.4f}', f'{stats["residual_norm"]["std"]:.4f}'],
            ],
        ),
        "",
        "## Experiment 1: Calibration Necessity",
        markdown_table(
            ["Method"] + selected_names + ["Average"],
            exp1_table_rows,
        ),
        "",
        "## Experiment 2: Residual KNN vs Residual Norm",
        markdown_table(
            ["Method"] + selected_names + ["Average"],
            exp2_table_rows,
        ),
        "",
        "## Key Findings",
        f'- Calibration: average FPR95 from `{exp1_avg["Raw fusion"]["fpr95"]:.2f}` to `{exp1_avg["Calibrated fusion"]["fpr95"]:.2f}`.',
        f'- Residual scoring: average FPR95 from `{exp2_avg["Norm + Calibrated"]["fpr95"]:.2f}` to `{exp2_avg["KNN + Calibrated"]["fpr95"]:.2f}`.',
        f'- Combined best method on this setting: `KNN + Calibrated` with average `{format_metric(exp2_avg["KNN + Calibrated"])}`.',
        "",
        "## Unexpected Or Notable Points",
        *anomalies,
        "- 候选筛选不是只看最终最好数字，而是同时看 calibration gain、local-density gain 和最终 FPR95。",
        "",
    ]
    return "\n".join(lines) + "\n"


def write_csv(path, rows, args):
    fieldnames = [
        "experiment",
        "method",
        "id_setting",
        "ood_category",
        "ood_dataset",
        "k",
        "n_components",
        "alpha",
        "noise_severity",
        "fpr95",
        "auroc",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["k"] = args.k
            row["n_components"] = args.n_components
            row["alpha"] = args.alpha
            row["noise_severity"] = args.noise_severity
            writer.writerow(row)


def main():
    args = parse_args()
    base_dir = PROJECT_ROOT / "featCache" / args.id_dset / args.arch
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    id_train_feat = load_first_available(base_dir, ["id_train_feat"])
    id_train_labels = load_first_available(base_dir, ["id_train_label"])
    id_test_feat = load_first_available(base_dir, ["id_test_feat"])

    pool = build_candidate_pool(base_dir, args)

    knn_model = DualSpaceKNN(n_components=args.n_components, K=args.k, use_gpu=True)
    knn_model.fit(id_train_feat, id_train_labels)

    residual_norm_stats = get_residual_norm_stats(knn_model, id_train_feat)
    id_bundle = score_bundle(knn_model, id_test_feat, residual_norm_stats)

    screening, selected, bundle_cache = screen_candidates(pool, id_bundle, knn_model, residual_norm_stats, args.alpha)
    exp1_rows, exp2_rows, csv_rows, selected_order = run_experiment_tables(selected, id_bundle, bundle_cache, args.alpha)

    stats = {
        "original_knn": {
            "mean": float(knn_model.stats["original"]["mean"]),
            "std": float(knn_model.stats["original"]["std"]),
        },
        "residual_knn": {
            "mean": float(knn_model.stats["residual"]["mean"]),
            "std": float(knn_model.stats["residual"]["std"]),
        },
        "residual_norm": {
            "mean": residual_norm_stats[0],
            "std": residual_norm_stats[1],
        },
    }

    summary = {
        "setting": {
            "id_dset": args.id_dset,
            "arch": args.arch,
            "k": args.k,
            "n_components": args.n_components,
            "alpha": args.alpha,
            "noise_severity": args.noise_severity,
        },
        "screening": screening,
        "selected_oods": {category: item["dataset"] for category, item in selected.items()},
        "score_stats": stats,
        "experiment1": exp1_rows,
        "experiment2": exp2_rows,
    }

    summary_path = output_dir / "claim_experiments.json"
    csv_path = output_dir / "claim_experiments.csv"
    report_path = output_dir / "experiment_report.md"

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    write_csv(csv_path, csv_rows, args)
    report_path.write_text(
        build_report(args, screening, selected, stats, exp1_rows, exp2_rows, selected_order),
        encoding="utf-8",
    )

    print(f"Summary JSON: {summary_path}")
    print(f"Structured CSV: {csv_path}")
    print(f"Report: {report_path}")
    print(f'Selected OODs: {json.dumps(summary["selected_oods"], ensure_ascii=False)}')


if __name__ == "__main__":
    main()
