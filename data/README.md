# Data Layout

This folder is organized into canonical dataset directories. Extracted data stays next to its raw archives whenever possible.

## Canonical dataset directories

- `mnist/`
  - extracted files in `mnist/raw/`
  - archive in `mnist/raw_archives/mnist.zip`
- `cifar10/`
  - canonical extracted CIFAR-10 directory
- `cifar10_c/`
  - extracted corruption arrays in the folder root
  - archive in `cifar10_c/raw/CIFAR-10-C.tar`
- `waterbirds/`
  - extracted benchmark data in the folder root
  - archive in `waterbirds/raw/waterbird_complete95_forest2water2.tar.gz`
- `celeba/`
  - currently only `celeba/raw/celeba.zip`
  - required metadata files are still missing

## Compatibility path

- `cifar-10-python/`
  - directory junction pointing to `cifar10/`
  - kept only so older configs and scripts do not break immediately

## Important status note

This cleanup pass did not download new raw data and did not verify new CelebA metadata. It only reorganized existing local assets into clearer locations.
