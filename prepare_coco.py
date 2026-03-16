"""
Download and prepare COCO val2017 for detection attack experiments.

Usage:
    uv run python prepare_coco.py
    uv run python prepare_coco.py --images_only     # skip annotations
    uv run python prepare_coco.py --ann_only         # skip images

Downloads to: datasets/coco/
"""

import argparse
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

FILE_PATH = os.path.abspath(__file__)
ROOT = os.path.dirname(FILE_PATH)

COCO_BASE = os.path.join(ROOT, "datasets", "coco")

URLS = {
    "images": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}

EXPECTED_AFTER = {
    "images": os.path.join(COCO_BASE, "images", "val2017"),
    "annotations": os.path.join(COCO_BASE, "annotations", "instances_val2017.json"),
}


def _progress_hook(label: str):
    last = [-1]

    def hook(count, block_size, total_size):
        if total_size <= 0:
            return
        pct = int(count * block_size * 100 / total_size)
        pct = min(pct, 100)
        if pct != last[0]:
            last[0] = pct
            bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
            mb_done = count * block_size / 1024 / 1024
            mb_total = total_size / 1024 / 1024
            print(
                f"\r  [{bar}] {pct:3d}%  {mb_done:.1f}/{mb_total:.1f} MB",
                end="",
                flush=True,
            )
        if pct == 100:
            print()

    return hook


def _download_and_extract(name: str, url: str, dest_check: str):
    if os.path.exists(dest_check):
        print(f"[{name}] Already exists at {dest_check}, skip download.")
        return

    zip_path = os.path.join(COCO_BASE, f"{name}.zip")
    os.makedirs(COCO_BASE, exist_ok=True)

    print(f"[{name}] Downloading from {url}")
    print(f"[{name}] Saving to {zip_path}")
    urllib.request.urlretrieve(url, zip_path, reporthook=_progress_hook(name))

    print(f"[{name}] Extracting ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(COCO_BASE)

    os.remove(zip_path)
    print(f"[{name}] Done -> {dest_check}")


def main():
    parser = argparse.ArgumentParser(description="Prepare COCO val2017 dataset")
    parser.add_argument("--images_only", action="store_true", help="Download images only")
    parser.add_argument("--ann_only", action="store_true", help="Download annotations only")
    args = parser.parse_args()

    download_images = not args.ann_only
    download_ann = not args.images_only

    print(f"COCO target directory: {COCO_BASE}")

    if download_images:
        _download_and_extract("images", URLS["images"], EXPECTED_AFTER["images"])
    if download_ann:
        _download_and_extract("annotations", URLS["annotations"], EXPECTED_AFTER["annotations"])

    print("\n=== Verification ===")
    img_dir = EXPECTED_AFTER["images"]
    ann_file = EXPECTED_AFTER["annotations"]
    if os.path.isdir(img_dir):
        n = len([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg"))])
        print(f"  Images (val2017):  {n} JPEG files found at {img_dir}")
    else:
        print(f"  [!] Image dir not found: {img_dir}")

    if os.path.isfile(ann_file):
        size_mb = os.path.getsize(ann_file) / 1024 / 1024
        print(f"  Annotations:       instances_val2017.json ({size_mb:.1f} MB)")
    else:
        print(f"  [!] Annotation file not found: {ann_file}")

    print("\nAll set. You can now run:")
    print(
        "  uv run --project MOS-Attack python MOS-Attack/run_experiments.py "
        "--script run_attack_det.py "
        "--config MOS-Attack/configs/detection/YOLOv8_MOS_MVP_coco.yaml"
    )


if __name__ == "__main__":
    main()
