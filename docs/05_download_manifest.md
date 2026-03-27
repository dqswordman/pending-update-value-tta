# Download Manifest for the Next Codex Run

## Required datasets

### 1) MNIST
Purpose:
- generate ColoredMNIST

Place under:
- data/mnist/

Notes:
- can usually be auto-downloaded by torchvision

### 2) CIFAR-10
Purpose:
- source training and CIFAR-10-C base labels/checks

Place under:
- data/cifar10/

### 3) CIFAR-10-C
Purpose:
- main continual / corruption stream benchmark

Place under:
- data/cifar10_c/

Required files:
- all corruption .npy files actually used by the project
- labels.npy

### 4) Waterbirds
Purpose:
- real spurious benchmark #1

Preferred placement:
- data/waterbirds/

Recommended content:
- raw images
- metadata / split files
- any WILDS or group-DRO style annotations needed to reconstruct group labels

### 5) CelebA
Purpose:
- real spurious benchmark #2

Place under:
- data/celeba/

Required files:
- img_align_celeba.zip or extracted img_align_celeba/
- list_attr_celeba.txt
- list_eval_partition.txt
- (optional but useful) identity_CelebA.txt
- any project-specific metadata file if already prepared

Important:
- do not rely only on torchvision auto-download; keep the raw files locally

## Recommended external code repos

Place under:
- external/

### A) Tent official repo
- external/tent/

### B) EATA official repo
- external/EATA/

### C) DeYO official repo
- external/DeYO/

### D) COME official repo
- external/COME/

### E) Optional online TTA benchmark repo
- external/test-time-adaptation-benchmark/

### F) Optional group-DRO / WILDS reference repos
- external/group_DRO/
- external/wilds_reference/

## Required paper assets

Place under:
- paper/

Needed:
- NeurIPS 2026 paper template
- bibliography style files
- any latex macros you want preserved

## Recommended final directory tree

project_root/
├── data/
│   ├── mnist/
│   ├── cifar10/
│   ├── cifar10_c/
│   ├── waterbirds/
│   └── celeba/
├── external/
│   ├── tent/
│   ├── EATA/
│   ├── DeYO/
│   ├── COME/
│   ├── group_DRO/
│   └── test-time-adaptation-benchmark/
├── paper/
│   └── neurips_template/
├── docs/
├── src/
├── configs/
├── scripts/
└── outputs/

## Manual pre-run check before launching Codex

Confirm that:
- the raw dataset files are present locally
- extraction completed without missing metadata files
- Waterbirds and CelebA are not depending on flaky online download during the main run
- the paper template compiles by itself
