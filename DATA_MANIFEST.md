# Data Manifest

Last updated: 2026-03-26 16:57:23 +07:00

## Summary

| Dataset | Status | Canonical local path | Used in final study | Notes |
| --- | --- | --- | --- | --- |
| MNIST | Available | `data/mnist/raw` | Yes, via ColoredMNIST | Raw IDX files extracted locally; archived downloads preserved under `data/mnist/raw_archives/`. |
| CIFAR-10 | Available | `data/cifar10/cifar-10-batches-py` | Yes | Canonical extracted location. Compatibility path kept at `data/cifar-10-python`. |
| CIFAR-10-C | Available | `data/cifar10_c` | Yes | Extracted corruption arrays and `labels.npy` are present; raw tar preserved under `data/cifar10_c/raw/`. |
| Waterbirds | Available | `data/waterbirds` | Yes | Primary real spurious benchmark; extracted dataset and `metadata.csv` validated locally. |
| CelebA | Available | `data/celeba/celeba` | Yes | Image archive, split metadata, attribute annotations, and identity file are all available locally after preparation. |

## Audit details

### MNIST

- Canonical loader root: `data/mnist/raw`
- Files present for:
  - train images
  - train labels
  - test images
  - test labels
- Archived raw downloads preserved at:
  - `data/mnist/raw_archives/`
- Final use:
  - base dataset for all ColoredMNIST experiments

### CIFAR-10

- Canonical extracted directory:
  - `data/cifar10/cifar-10-batches-py`
- Compatibility path retained:
  - `data/cifar-10-python`
- Local shards present:
  - `data_batch_1` through `data_batch_5`
  - `test_batch`
- Final use:
  - source training for CIFAR-10-C experiments

### CIFAR-10-C

- Canonical root:
  - `data/cifar10_c`
- Preserved raw archive:
  - `data/cifar10_c/raw/CIFAR-10-C.tar`
- Required label file present:
  - `labels.npy`
- Extracted corruptions present:
  - `brightness`
  - `contrast`
  - `defocus_blur`
  - `elastic_transform`
  - `fog`
  - `frost`
  - `gaussian_blur`
  - `gaussian_noise`
  - `glass_blur`
  - `impulse_noise`
  - `jpeg_compression`
  - `motion_blur`
  - `pixelate`
  - `saturate`
  - `shot_noise`
  - `snow`
  - `spatter`
  - `speckle_noise`
  - `zoom_blur`
- Final use:
  - mixed stream
  - drifting stream
  - abrupt regime-switch reset validation
  - budget-matched controls
  - batch-level mechanism analyses

### Waterbirds

- Canonical root:
  - `data/waterbirds`
- Preserved raw archive:
  - `data/waterbirds/raw/waterbird_complete95_forest2water2.tar.gz`
- Metadata file present:
  - `data/waterbirds/metadata.csv`
- Metadata header:
  - `img_id,img_filename,y,split,place,place_filename`
- Metadata rows:
  - `11788`
- Split counts:
  - train: `4795`
  - val: `1199`
  - test: `5794`
- Final use:
  - main real spurious benchmark
  - budget-matched controls
  - batch-level mechanism analyses

### CelebA

- Canonical root:
  - `data/celeba/celeba`
- Preserved raw archive:
  - `data/celeba/raw/celeba.zip`
- Image directory present:
  - `data/celeba/celeba/img_align_celeba`
- Image count:
  - `202599`
- Required metadata files present:
  - `data/celeba/celeba/list_attr_celeba.txt`
  - `data/celeba/celeba/list_eval_partition.txt`
  - `data/celeba/celeba/identity_CelebA.txt`
- Additional prepared CSV mirrors present:
  - `list_attr_celeba.csv`
  - `list_eval_partition.csv`
  - `list_bbox_celeba.csv`
  - `list_landmarks_align_celeba.csv`
- Final split lengths observed by the loader:
  - train: `162770`
  - val: `19867`
  - test: `19962`
- Final use:
  - second real spurious benchmark
  - source training
  - budget-matched controls
  - batch-level mechanism analyses

## Fallback policy outcome

- Original fallback rule:
  - if Waterbirds is missing or corrupted, switch immediately to CelebA
- Final outcome in the strengthened repository:
  - Waterbirds was intact and used
  - CelebA was also prepared successfully and included as an additional benchmark
- Result:
  - the final study is not fallback-only on Waterbirds; it uses both Waterbirds and CelebA

## Normalized paths used by code

- `data/mnist`
- `data/cifar10`
- `data/cifar-10-python`
- `data/cifar10_c`
- `data/waterbirds`
- `data/celeba`

## Local reference repositories relevant to data handling

- `external/group_DRO`
- `external/tent`
- `external/EATA`
- `external/DeYO`
- `external/COME`
- `external/test-time-adaptation-benchmark`
