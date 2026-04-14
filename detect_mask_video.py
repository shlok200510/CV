"""
detect_mask_video.py
--------------------
Real-time face mask detection using your webcam (or a video file).

Usage:
    python detect_mask_video.py                          # Use webcam (default)
    python detect_mask_video.py --video path/to/vid.mp4  # Use video file
    python detect_mask_video.py --save                   # Save output video

Controls:
    Q  —  Quit
    S  —  Screenshot (save current frame to outputs/)
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time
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
    "with_mask":      (0, 200, 0),
    "without_mask":   (0, 0, 220),
    "incorrect_mask": (0, 140, 255),
}
IMG_SIZE          = 224
FACE_CONF_THRESH  = 0.5
FRAME_SKIP        = 2    # process every Nth frame for speed

FACE_PROTO  = os.path.join("face_detector", "deploy.prototxt")
FACE_WEIGHTS = os.path.join("face_detector", "res10_300x300_ssd_iter_140000.caffemodel")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--video",  default=None,
                    help="Path to input video file (omit for webcam)")
    ap.add_argument("-m", "--model",  default="mask_detector.h5",
                    help="Path to trained mask detector")
    ap.add_argument("-s", "--save",   action="store_true",
                    help="Save annotated video to outputs/")
    ap.add_argument("-o", "--output", default="outputs",
                    help="Output directory")
    return ap.parse_args()


def load_face_detector():
    if not os.path.exists(FACE_PROTO) or not os.path.exists(FACE_WEIGHTS):
        raise FileNotFoundError(
            "Face detector files not found in face_detector/.\n"
            "Run: python download_face_detector.py"
        )
    return cv2.dnn.readNet(FACE_WEIGHTS, FACE_PROTO)


def detect_and_predict(frame, face_net, mask_net):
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
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 - x1 < 20 or y2 - y1 < 20:
            continue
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
    for (box, pred) in zip(locs, preds):
        (x1, y1, x2, y2) = box
        cls_idx = np.argmax(pred)
        label   = CLASSES[cls_idx]
        conf    = pred[cls_idx]
        color   = CLASS_COLORS[label]
        display = f"{label.replace('_', ' ').title()}: {conf * 100:.1f}%"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(display, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y = y1 - 10 if y1 > 30 else y1 + th + 15
        cv2.rectangle(frame, (x1, label_y - th - 6),
                      (x1 + tw + 8, label_y + 2), color, -1)
        cv2.putText(frame, display, (x1 + 4, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return frame


def draw_hud(frame, fps, counts):
    """Draw FPS counter and class counts on the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent HUD background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (260, 110), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

    y = 48
    for cls, color in CLASS_COLORS.items():
        text = f"{cls.replace('_', ' ').title()}: {counts.get(cls, 0)}"
        cv2.putText(frame, text, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
        y += 22

    # Bottom-right: hint
    hint = "Q: Quit | S: Screenshot"
    (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(frame, hint, (w - tw - 10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

    return frame


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    print("[INFO] Loading face detector...")
    face_net = load_face_detector()

    print("[INFO] Loading mask detector model...")
    mask_net = load_model(args.model)

    # Open video source
    src = 0 if args.video is None else args.video
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {src}")
        return

    # Video writer (optional)
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
        w_src = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_src = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_vid = os.path.join(args.output, "mask_detection_output.mp4")
        writer  = cv2.VideoWriter(out_vid, fourcc, fps_src, (w_src, h_src))
        print(f"[INFO] Saving output video → {out_vid}")

    print("[INFO] Starting detection... Press Q to quit, S for screenshot.")

    frame_count  = 0
    prev_locs, prev_preds = [], []
    fps, fps_t = 0.0, time.time()
    screenshot_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream.")
            break

        frame_count += 1

        # Only run inference every FRAME_SKIP frames for speed
        if frame_count % FRAME_SKIP == 0:
            prev_locs, prev_preds = detect_and_predict(frame, face_net, mask_net)

            # FPS
            now  = time.time()
            fps  = FRAME_SKIP / (now - fps_t + 1e-9)
            fps_t = now

        annotated = draw_annotations(frame.copy(), prev_locs, prev_preds)

        # Count per class
        counts = {c: 0 for c in CLASSES}
        for pred in prev_preds:
            counts[CLASSES[np.argmax(pred)]] += 1

        annotated = draw_hud(annotated, fps, counts)

        if writer:
            writer.write(annotated)

        cv2.imshow("Face Mask Detection — Press Q to quit", annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            ss_path = os.path.join(args.output, f"screenshot_{screenshot_idx:04d}.jpg")
            cv2.imwrite(ss_path, annotated)
            print(f"[INFO] Screenshot saved → {ss_path}")
            screenshot_idx += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()