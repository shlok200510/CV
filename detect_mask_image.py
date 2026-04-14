"""
detect_mask_image.py
--------------------
Run face mask detection on a single image.

Usage:
    python detect_mask_image.py --image path/to/image.jpg --model mask_detector.h5

Output:
    Annotated image saved to outputs/result_<filename>.jpg
    Also displays the result window (press any key to close).
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
CLASSES      = ["with_mask", "without_mask", "incorrect_mask"]
CLASS_COLORS = {
    "with_mask":      (0, 200, 0),    # Green
    "without_mask":   (0, 0, 220),    # Red (BGR)
    "incorrect_mask": (0, 140, 255),  # Orange
}
IMG_SIZE          = 224
FACE_CONF_THRESH  = 0.5

FACE_PROTO  = os.path.join("face_detector", "deploy.prototxt")
FACE_MODEL  = os.path.join("face_detector", "res10_300x300_ssd_iter_140000.caffemodel")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--image", required=True, help="Path to input image")
    ap.add_argument("-m", "--model", default="mask_detector.h5",
                    help="Path to trained mask detector model")
    ap.add_argument("-o", "--output", default="outputs",
                    help="Output directory for result images")
    return ap.parse_args()


def load_face_detector():
    if not os.path.exists(FACE_PROTO) or not os.path.exists(FACE_MODEL):
        raise FileNotFoundError(
            "Face detector weights not found.\n"
            "Run:  python download_face_detector.py\n"
            "or place the files in the face_detector/ folder."
        )
    return cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)


def detect_and_predict(frame, face_net, mask_net):
    """Detect faces and predict mask status for each."""
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0, (300, 300),
        (104.0, 177.0, 123.0)
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    faces, locs, preds = [], [], []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < FACE_CONF_THRESH:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")

        # Clip to frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        if x2 - x1 < 20 or y2 - y1 < 20:
            continue  # Skip tiny detections

        face = frame[y1:y2, x1:x2]
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        face = img_to_array(face)
        face = preprocess_input(face)
        faces.append(face)
        locs.append((x1, y1, x2, y2))

    if faces:
        faces = np.array(faces, dtype="float32")
        preds = mask_net.predict(faces, batch_size=32)

    return locs, preds


def draw_annotations(frame, locs, preds):
    """Draw bounding boxes and labels on the frame."""
    for (box, pred) in zip(locs, preds):
        (x1, y1, x2, y2) = box
        cls_idx = np.argmax(pred)
        label   = CLASSES[cls_idx]
        conf    = pred[cls_idx]
        color   = CLASS_COLORS[label]

        display = f"{label.replace('_', ' ').title()}: {conf * 100:.1f}%"

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Background pill for label
        (tw, th), _ = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = y1 - 10 if y1 > 30 else y1 + th + 15
        cv2.rectangle(frame, (x1, label_y - th - 6), (x1 + tw + 8, label_y + 2), color, -1)
        cv2.putText(frame, display, (x1 + 4, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return frame


def main():
    args = parse_args()

    print("[INFO] Loading face detector...")
    face_net = load_face_detector()

    print("[INFO] Loading mask detector model...")
    mask_net = load_model(args.model)

    print(f"[INFO] Processing image: {args.image}")
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"[ERROR] Could not read image: {args.image}")
        return

    locs, preds = detect_and_predict(frame, face_net, mask_net)

    if not locs:
        print("[INFO] No faces detected in the image.")
    else:
        print(f"[INFO] Detected {len(locs)} face(s).")
        for i, (loc, pred) in enumerate(zip(locs, preds)):
            cls = CLASSES[np.argmax(pred)]
            conf = pred[np.argmax(pred)]
            print(f"  Face {i+1}: {cls} ({conf*100:.1f}%)")

    annotated = draw_annotations(frame.copy(), locs, preds)

    # Save result
    os.makedirs(args.output, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.image))[0]
    out_path  = os.path.join(args.output, f"result_{base_name}.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"[INFO] Result saved → {out_path}")

    # Show result (optional — comment out if running headless)
    cv2.imshow("Face Mask Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()