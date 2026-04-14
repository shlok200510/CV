"""
train_mask_detector.py
----------------------
Trains a MobileNetV2-based face mask classifier with transfer learning.

Usage:
    python train_mask_detector.py --dataset dataset --model mask_detector.h5

Output files:
    mask_detector.h5          - Saved Keras model
    outputs/training_plot.png - Accuracy / loss curves
    outputs/confusion_matrix.png
    outputs/classification_report.txt
"""

import argparse
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imutils import paths

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import (AveragePooling2D, Dropout, Flatten,
                                     Dense, Input)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ──────────────────────────────────────────────
# HYPER-PARAMETERS
# ──────────────────────────────────────────────
INIT_LR    = 1e-4
FINETUNE_LR = 1e-5
WARMUP_EPOCHS  = 20
FINETUNE_EPOCHS = 10
BATCH_SIZE = 32
IMG_SIZE   = 224
CLASSES    = ["with_mask", "without_mask", "incorrect_mask"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", default="dataset",
                    help="Path to dataset directory")
    ap.add_argument("-m", "--model", default="mask_detector.h5",
                    help="Output model path")
    ap.add_argument("-p", "--plot", default="outputs",
                    help="Output directory for plots")
    return ap.parse_args()


# ──────────────────────────────────────────────
# STEP 1 — LOAD DATA
# ──────────────────────────────────────────────
def load_data(dataset_path):
    print("[INFO] Loading images from disk...")
    data, labels = [], []

    for cls in CLASSES:
        cls_dir = os.path.join(dataset_path, cls)
        if not os.path.exists(cls_dir):
            print(f"[WARN] Class folder not found: {cls_dir} — skipping.")
            continue
        img_paths = list(paths.list_images(cls_dir))
        for img_path in img_paths:
            try:
                img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
                img = img_to_array(img)
                img = preprocess_input(img)   # scale to [-1, 1] for MobileNetV2
                data.append(img)
                labels.append(cls)
            except Exception as e:
                print(f"[WARN] Skipping {img_path}: {e}")

    data   = np.array(data,   dtype="float32")
    labels = np.array(labels)
    print(f"[INFO] Loaded {len(data)} images across {len(set(labels))} classes.")
    return data, labels


# ──────────────────────────────────────────────
# STEP 2 — ENCODE LABELS & SPLIT
# ──────────────────────────────────────────────
def prepare_split(data, labels):
    lb = LabelBinarizer()
    labels = lb.fit_transform(labels)

    # Stratified 70/15/15 split
    X_train, X_temp, y_train, y_temp = train_test_split(
        data, labels, test_size=0.30, stratify=labels, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

    print(f"[INFO] Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test, lb


# ──────────────────────────────────────────────
# STEP 3 — DATA AUGMENTATION
# ──────────────────────────────────────────────
def build_augmentor():
    return ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest"
    )


# ──────────────────────────────────────────────
# STEP 4 — BUILD MODEL
# ──────────────────────────────────────────────
def build_model(num_classes):
    print("[INFO] Building MobileNetV2 transfer learning model...")

    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    )
    base.trainable = False  # Freeze base for warm-up phase

    # Custom classification head
    head = base.output
    head = AveragePooling2D(pool_size=(7, 7))(head)
    head = Flatten()(head)
    head = Dense(128, activation="relu")(head)
    head = Dropout(0.5)(head)
    head = Dense(num_classes, activation="softmax")(head)

    model = Model(inputs=base.input, outputs=head)
    return model, base


# ──────────────────────────────────────────────
# STEP 5 — TRAIN
# ──────────────────────────────────────────────
def train(model, base, aug, X_train, X_val, y_train, y_val):
    num_classes = y_train.shape[1]
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7)
    ]

    # ── Phase 1: Warm-up (head only) ──────────────────────────────
    print(f"\n[INFO] Phase 1: Warm-up training ({WARMUP_EPOCHS} epochs, head only)...")
    model.compile(
        optimizer=Adam(learning_rate=INIT_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    H1 = model.fit(
        aug.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        validation_data=(X_val, y_val),
        epochs=WARMUP_EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # ── Phase 2: Fine-tune (unfreeze top layers) ──────────────────
    print(f"\n[INFO] Phase 2: Fine-tuning ({FINETUNE_EPOCHS} epochs, unfreezing from layer 100)...")
    for layer in base.layers[100:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=FINETUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    H2 = model.fit(
        aug.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        validation_data=(X_val, y_val),
        epochs=FINETUNE_EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    return H1, H2


# ──────────────────────────────────────────────
# STEP 6 — EVALUATE & PLOTS
# ──────────────────────────────────────────────
def evaluate(model, X_test, y_test, lb, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)

    print("\n[INFO] Evaluating on test set...")
    y_pred = model.predict(X_test, batch_size=BATCH_SIZE)
    y_pred_cls = np.argmax(y_pred, axis=1)
    y_true_cls = np.argmax(y_test, axis=1)

    report = classification_report(y_true_cls, y_pred_cls,
                                   target_names=lb.classes_)
    print(report)

    # Save report
    report_path = os.path.join(plot_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"[INFO] Saved report → {report_path}")

    # Confusion matrix
    cm = confusion_matrix(y_true_cls, y_pred_cls)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=lb.classes_, yticklabels=lb.classes_, ax=ax)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix — Test Set")
    plt.tight_layout()
    cm_path = os.path.join(plot_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved confusion matrix → {cm_path}")


def plot_training(H1, H2, plot_dir):
    os.makedirs(plot_dir, exist_ok=True)

    # Concatenate histories
    acc  = H1.history["accuracy"]      + H2.history["accuracy"]
    vacc = H1.history["val_accuracy"]  + H2.history["val_accuracy"]
    loss = H1.history["loss"]          + H2.history["loss"]
    vloss= H1.history["val_loss"]      + H2.history["val_loss"]
    epochs = range(1, len(acc) + 1)
    split  = len(H1.history["accuracy"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, train_m, val_m, title in zip(
            axes,
            [acc, loss], [vacc, vloss],
            ["Accuracy", "Loss"]):
        ax.plot(epochs, train_m, "b-o", markersize=3, label="Train")
        ax.plot(epochs, val_m,   "r-o", markersize=3, label="Validation")
        ax.axvline(x=split, color="gray", linestyle="--", alpha=0.6, label="Fine-tune start")
        ax.set_title(f"Training & Validation {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("MobileNetV2 Face Mask Detector — Training Curves", fontsize=13)
    plt.tight_layout()
    plot_path = os.path.join(plot_dir, "training_plot.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved training plot → {plot_path}")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    args = parse_args()

    # Load & prepare data
    data, labels = load_data(args.dataset)
    if len(data) == 0:
        print("[ERROR] No images found. Run download_dataset.py first.")
        return

    X_train, X_val, X_test, y_train, y_val, y_test, lb = prepare_split(data, labels)
    aug = build_augmentor()

    # Build & train model
    model, base = build_model(num_classes=len(lb.classes_))
    H1, H2 = train(model, base, aug, X_train, X_val, y_train, y_val)

    # Evaluate
    evaluate(model, X_test, y_test, lb, args.plot)
    plot_training(H1, H2, args.plot)

    # Save model
    model.save(args.model)
    print(f"\n[INFO] Model saved → {args.model}")
    print("[INFO] Training complete!")


if __name__ == "__main__":
    main()