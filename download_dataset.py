"""
download_dataset.py
-------------------
Downloads and prepares the Face Mask Detection dataset.

Usage:
    python download_dataset.py

The script downloads the dataset from Kaggle (requires kaggle API key)
OR provides instructions to download manually.

Dataset: https://www.kaggle.com/datasets/andrewmvd/face-mask-detection
After download, the structure should be:
    dataset/
        with_mask/       (images of people wearing masks correctly)
        without_mask/    (images of people without masks)
        incorrect_mask/  (images of people wearing masks incorrectly)
"""

import os
import sys
import shutil
import urllib.request
import zipfile

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
DATASET_DIR = "dataset"
CLASSES = ["with_mask", "without_mask", "incorrect_mask"]

MANUAL_INSTRUCTIONS = """
============================================================
  MANUAL DATASET DOWNLOAD INSTRUCTIONS
============================================================

Option 1 — Kaggle CLI (recommended):
    1. Install kaggle:  pip install kaggle
    2. Place your kaggle.json API key in ~/.kaggle/kaggle.json
    3. Run:
         kaggle datasets download -d andrewmvd/face-mask-detection
         unzip face-mask-detection.zip -d dataset_raw/

Option 2 — GitHub alternative dataset (no login needed):
    The script will attempt to pull a smaller pre-organised
    version from GitHub automatically.

Option 3 — Manual:
    1. Go to: https://www.kaggle.com/datasets/andrewmvd/face-mask-detection
    2. Download and extract the zip
    3. Organise into:
         dataset/with_mask/
         dataset/without_mask/
         dataset/incorrect_mask/

============================================================
"""

GITHUB_DATASET_URL = (
    "https://github.com/chandrikadeb7/Face-Mask-Detection/archive/refs/heads/master.zip"
)


def download_from_github():
    """Download the pre-organised dataset from the reference GitHub repo."""
    print("[INFO] Attempting to download from GitHub...")
    zip_path = "face_mask_repo.zip"

    try:
        print(f"[INFO] Downloading {GITHUB_DATASET_URL} ...")
        urllib.request.urlretrieve(GITHUB_DATASET_URL, zip_path)

        print("[INFO] Extracting archive...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall("face_mask_repo_raw")

        # The repo contains dataset/ with with_mask/ and without_mask/
        src_base = os.path.join("face_mask_repo_raw", "Face-Mask-Detection-master", "dataset")
        os.makedirs(DATASET_DIR, exist_ok=True)

        for cls in ["with_mask", "without_mask"]:
            src = os.path.join(src_base, cls)
            dst = os.path.join(DATASET_DIR, cls)
            if os.path.exists(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
                count = len(os.listdir(dst))
                print(f"[INFO]   {cls}: {count} images")

        # Create incorrect_mask folder — can be populated from the
        # MAFA dataset or left with a few manual samples.
        os.makedirs(os.path.join(DATASET_DIR, "incorrect_mask"), exist_ok=True)
        print("[WARN] incorrect_mask class is empty — see README for sources.")

        # Cleanup
        os.remove(zip_path)
        shutil.rmtree("face_mask_repo_raw", ignore_errors=True)
        print("[INFO] Download complete!")
        return True

    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        return False


def verify_dataset():
    """Print a summary of the dataset structure."""
    print("\n[INFO] Dataset summary:")
    total = 0
    for cls in CLASSES:
        path = os.path.join(DATASET_DIR, cls)
        if os.path.exists(path):
            count = len([f for f in os.listdir(path)
                         if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            print(f"  {cls:20s}: {count:5d} images")
            total += count
        else:
            print(f"  {cls:20s}: MISSING — create folder and add images")
    print(f"  {'TOTAL':20s}: {total:5d} images")
    return total > 0


def main():
    if verify_dataset():
        print("\n[OK] Dataset already present.")
        return

    print(MANUAL_INSTRUCTIONS)
    answer = input("Try automatic GitHub download? [y/N]: ").strip().lower()
    if answer == "y":
        success = download_from_github()
        if success:
            verify_dataset()
        else:
            print("[INFO] Please download manually using the instructions above.")
    else:
        print("[INFO] Please download manually using the instructions above.")


if __name__ == "__main__":
    main()