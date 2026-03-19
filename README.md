# D-KNN

Anonymous code release for a dual-space KNN method for out-of-distribution detection.

This repository contains only the source code needed to reproduce the main evaluation pipeline:
- dual-space KNN scoring
- feature extraction for CIFAR and ImageNet settings
- baseline scorer evaluation
- a lightweight smoke test

Large artifacts are intentionally excluded:
- model checkpoints
- extracted features under `featCache/`
- raw datasets
- logs, plots, and result tables

## Repository Layout

```text
.
├── AI/
│   ├── benchmark_scorers.py
│   ├── dual_space_knn/
│   └── imagenet_eval/
├── dataset/
├── experiments/
├── models/
├── ood_scores/
├── tests/
├── utils/
├── feat_cifar.py
├── feat_extraction.py
├── run_claim_experiments.py
├── run_dual_knn_final.py
└── train_cifar100_supcon.py
```

## Environment

Python `3.10+` is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Expected Data Layout

The code expects datasets and extracted features to be placed under repository-local paths such as:
- `OOD-detection/`
- `data/`
- `featCache/`
- `checkpoints/`

These directories are not included in this anonymous release.

## Checkpoints

This repository does not ship pretrained weights.

For reproduction, place checkpoints under `checkpoints/` using the filenames expected by the scripts, or update the corresponding `--load_file` arguments in:
- `experiments/feat_Cifar.sh`
- `feat_cifar.py`
- `models/get_models.py`
- `run_claim_experiments.py`

## Minimal Smoke Test

The following command verifies that the main CIFAR evaluation entrypoint is wired correctly without requiring datasets or checkpoints:

```bash
python run_dual_knn_final.py --test-format
```

You can also run:

```bash
python tests/test_smoke.py
```

## Main Usage

### 1. Extract CIFAR Features

```bash
bash experiments/feat_Cifar.sh WRN
```

### 2. Extract ImageNet Features

```bash
bash experiments/feat_imgNet.sh resnet50 0
```

### 3. Evaluate D-KNN on CIFAR

```bash
python run_dual_knn_final.py --id_dset CIFAR-10 --arch WRN --k 50 --n_components 9 --dual_knn_version gitcifar
```

### 4. Evaluate D-KNN on ImageNet

```bash
python AI/imagenet_eval/eval_dual_knn_imagenet.py resnet50_ce
```

### 5. Run Claim-Specific Supplemental Script

```bash
python run_claim_experiments.py
```

## Version Notes

Three dual-space implementations are kept because the paper experiments rely on slightly different projection choices:

| Version | File | Intended setting |
|------|------|------|
| `current` | `AI/dual_space_knn/dual_knn.py` | centered projection |
| `gitcifar` | `AI/dual_space_knn/dual_knn_gitcifar.py` | CIFAR reproduction |
| `git` | `AI/dual_space_knn/dual_knn_git.py` | ImageNet reproduction |

## Upstream Acknowledgement

Parts of this codebase build on public OOD detection codebases and model implementations, including WDiscOOD, KNN-OOD, ViM, DeiT, and related open-source dependencies already cited in the source files.
