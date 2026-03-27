from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torchvision.datasets.utils import download_file_from_google_drive

from src.utils.io import ensure_dir


REQUIRED_FILES = [
    ("0B7EVK8r0v71pblRyaVFSWGxPY0U", "75e246fa4810816ffd6ee81facbd244c", "list_attr_celeba.txt"),
    ("0B7EVK8r0v71pY0NSMzRuSXJEVkk", "d32c9cbf5e040fd4025c592c306e6668", "list_eval_partition.txt"),
    ("1_ee_0u7vcNLOfNLegJRHmolfH5ICW-XS", "32bd1bd63d3c78cd57e08160ec5ed1e2", "identity_CelebA.txt"),
    ("0B7EVK8r0v71pbThiMVRxWXZ4dU0", "00566efa6fedff7a56946cd1c10f1c16", "list_bbox_celeba.txt"),
    ("0B7EVK8r0v71pd0FJY3Blby1HUTQ", "cc24ecafdb5b50baae59b03474781f8c", "list_landmarks_align_celeba.txt"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CelebA metadata and extracted images from a local raw zip.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--force-extract", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = ROOT / args.data_root
    raw_zip = data_root / "celeba" / "raw" / "celeba.zip"
    if not raw_zip.exists():
        raise FileNotFoundError(f"Missing local CelebA archive: {raw_zip}")

    target_root = ensure_dir(data_root / "celeba" / "celeba")
    img_root = target_root / "img_align_celeba"
    nested_probe = img_root / "img_align_celeba"
    if not img_root.exists() or args.force_extract:
        with zipfile.ZipFile(raw_zip) as zf:
            zf.extractall(target_root)

    if nested_probe.exists():
        nested_items = list(nested_probe.iterdir())
        for item in nested_items:
            destination = img_root / item.name
            if not destination.exists():
                shutil.move(str(item), str(destination))
        nested_probe.rmdir()

    if not img_root.exists() or not any(img_root.iterdir()):
        raise RuntimeError(f"CelebA images were not extracted correctly into {img_root}")

    for file_id, md5, filename in REQUIRED_FILES:
        destination = target_root / filename
        if not destination.exists():
            download_file_from_google_drive(file_id, str(target_root), filename=filename, md5=md5)

    print(
        {
            "target_root": str(target_root),
            "images_dir": str(img_root),
            "metadata_ready": all((target_root / filename).exists() for _, _, filename in REQUIRED_FILES),
        }
    )


if __name__ == "__main__":
    main()
