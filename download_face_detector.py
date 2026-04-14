"""
download_face_detector.py
--------------------------
Downloads the OpenCV Res10 SSD face detector weights from the
official OpenCV GitHub repository.

Usage:
    python download_face_detector.py

Files saved to:
    face_detector/deploy.prototxt
    face_detector/res10_300x300_ssd_iter_140000.caffemodel
"""

import os
import urllib.request

DEST = "face_detector"

FILES = {
    "deploy.prototxt": (
        "https://raw.githubusercontent.com/opencv/opencv/master/"
        "samples/dnn/face_detector/deploy.prototxt"
    ),
    "res10_300x300_ssd_iter_140000.caffemodel": (
        "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
        "res10_300x300_ssd_iter_140000.caffemodel"
    ),
}


def download(url, dest_path):
    print(f"  Downloading: {os.path.basename(dest_path)}")
    print(f"  From:        {url}")
    try:
        urllib.request.urlretrieve(url, dest_path)
        size_mb = os.path.getsize(dest_path) / 1_048_576
        print(f"  Saved:       {dest_path}  ({size_mb:.2f} MB)\n")
        return True
    except Exception as e:
        print(f"  [ERROR] {e}\n")
        return False


def main():
    os.makedirs(DEST, exist_ok=True)
    print("[INFO] Downloading OpenCV Res10 SSD face detector...\n")

    all_ok = True
    for fname, url in FILES.items():
        dest = os.path.join(DEST, fname)
        if os.path.exists(dest):
            print(f"  [SKIP] Already exists: {dest}")
            continue
        ok = download(url, dest)
        if not ok:
            all_ok = False

    if all_ok:
        print("[OK] Face detector files ready in face_detector/")
    else:
        print("[WARN] Some files failed. Try downloading manually from:")
        for fname, url in FILES.items():
            print(f"  {url}")


if __name__ == "__main__":
    main()