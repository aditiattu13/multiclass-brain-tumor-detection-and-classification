"""
Brain Tumour Detection and Classification using CNN
=====================================================
Dept. of CSE (AI & ML), AJIET, Mangaluru

This script implements the full pipeline described in the Phase-1 report:
  1. MRI Image Acquisition      -> load dataset (Benign / Malignant / Normal)
  2. Preprocessing              -> resize, grayscale, CLAHE, Gaussian filtering
  3. CNN Feature Extraction     -> Conv + Pool layers
  4. Detection & Classification -> Dense layers -> 3-class softmax
  5. Performance Evaluation     -> Accuracy, Precision, Recall, F1, Confusion Matrix, ROC

--------------------------------------------------------------------------
HOW TO USE
--------------------------------------------------------------------------
1. This script expects your existing dataset layout exactly as-is:

   D:\Modified_Dataset\
       Train\
           BENIGN\      img001.jpg, ...
           MALIGNANT\   img001.jpg, ...
           NORMAL\      img001.jpg, ...
       Test\
           BENIGN\      img001.jpg, ...
           MALIGNANT\   img001.jpg, ...
           NORMAL\      img001.jpg, ...

   No renaming needed — DATASET_DIR and CLASS_NAMES below already match
   this. If your path differs, just edit DATASET_DIR.

2. Set DATASET_DIR below to your actual path (default is
   D:\Modified_Dataset, matching your existing preprocessing.py).

3. Install requirements:
   pip install tensorflow opencv-python scikit-learn matplotlib seaborn numpy --break-system-packages

4. Run:
   python train_model.py

Outputs produced (used directly in your report's Results chapter):
   - trained_model.h5              (the saved CNN model)
   - confusion_matrix.png
   - roc_curve.png
   - training_history.png
   - classification_report.txt
   - preprocessing_comparison.png  (original vs preprocessed sample image)
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_curve, auc, precision_recall_fscore_support,
                              accuracy_score)
from sklearn.preprocessing import label_binarize

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------
DATASET_DIR = r"D:\Modified_Dataset"    # root folder containing Train/ and Test/
CLASS_NAMES = ["BENIGN", "MALIGNANT", "NORMAL"]   # matches your existing folder names
IMG_SIZE = 224                           # matches your existing preprocessing.py
BATCH_SIZE = 64
EPOCHS = 20
VAL_SPLIT = 0.10                        # carved out of the Train folder
RANDOM_STATE = 42

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# STEP 1: PREPROCESSING FUNCTIONS
# (Grayscale conversion, CLAHE contrast enhancement, Gaussian filtering,
#  uniform resizing — exactly as described in Chapter 4 of the report)
# --------------------------------------------------------------------------
def preprocess_image(img_path, img_size=IMG_SIZE):
    """Load an MRI image and apply the full preprocessing pipeline."""
    img = cv2.imread(img_path)
    if img is None:
        return None

    # 1. Resize to uniform dimensions
    img = cv2.resize(img, (img_size, img_size))

    # 2. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. CLAHE - Contrast Limited Adaptive Histogram Equalization
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 4. Gaussian filtering for noise removal / smoothing
    denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # 5. Normalize to [0, 1]
    normalized = denoised.astype("float32") / 255.0

    return normalized


def load_split(split_dir, class_names=CLASS_NAMES, img_size=IMG_SIZE):
    """Load one split (Train or Test) folder, preprocess every image, return X, y."""
    X, y = [], []
    for label_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            print(f"[WARNING] Folder not found: {class_dir} — skipping this class.")
            continue

        files = [f for f in os.listdir(class_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"  {class_name}: {len(files)} images")

        for fname in files:
            img_path = os.path.join(class_dir, fname)
            processed = preprocess_image(img_path, img_size)
            if processed is not None:
                X.append(processed)
                y.append(label_idx)

    X = np.array(X).reshape(-1, img_size, img_size, 1)
    y = np.array(y)
    return X, y


def load_dataset(dataset_dir=DATASET_DIR, class_names=CLASS_NAMES, img_size=IMG_SIZE):
    """Loads the pre-split Train/ and Test/ folders under dataset_dir
    (e.g. D:\\Modified_Dataset\\Train\\MALIGNANT, D:\\Modified_Dataset\\Test\\MALIGNANT, ...)."""
    print("Loading Train split:")
    X_train_full, y_train_full = load_split(os.path.join(dataset_dir, "Train"), class_names, img_size)
    print("Loading Test split:")
    X_test, y_test = load_split(os.path.join(dataset_dir, "Test"), class_names, img_size)
    return X_train_full, y_train_full, X_test, y_test


# --------------------------------------------------------------------------
# STEP 2: CNN MODEL ARCHITECTURE
# (Convolution -> Pooling -> ... -> Flatten -> Dense -> Softmax,
#  matching the "Design Steps" of Chapter 4)
# --------------------------------------------------------------------------
def build_cnn_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),

        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# --------------------------------------------------------------------------
# STEP 3: TRAINING
# --------------------------------------------------------------------------
def train():
    print("=" * 60)
    print("STEP 1: Loading and preprocessing MRI dataset")
    print("=" * 60)
    X_train_full, y_train_full, X_test, y_test_raw = load_dataset()

    if len(X_train_full) == 0 or len(X_test) == 0:
        raise RuntimeError(
            "No images were loaded. Check that DATASET_DIR points to your "
            r"Modified_Dataset folder (e.g. D:\Modified_Dataset) and that it "
            "contains Train/ and Test/ subfolders with BENIGN/MALIGNANT/NORMAL "
            "class folders inside each."
        )

    print(f"\nTotal Train+Val images loaded: {len(X_train_full)}")
    print(f"Total Test images loaded: {len(X_test)}")

    y_train_full_cat = to_categorical(y_train_full, num_classes=len(CLASS_NAMES))
    y_test = to_categorical(y_test_raw, num_classes=len(CLASS_NAMES))

    # Carve a validation set out of the Train folder (Test stays untouched)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full_cat, test_size=VAL_SPLIT, random_state=RANDOM_STATE,
        stratify=y_train_full
    )

    print(f"\nTrain set: {len(X_train)} | Val set: {len(X_val)} | Test set: {len(X_test)}")

    print("\n" + "=" * 60)
    print("STEP 2: Building CNN model")
    print("=" * 60)
    model = build_cnn_model((IMG_SIZE, IMG_SIZE, 1), len(CLASS_NAMES))
    model.summary()

    # Data augmentation (helps generalisation given typically limited medical data)
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    datagen.fit(X_train)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
        tf.keras.callbacks.TerminateOnNaN(),
    ]

    print("\n" + "=" * 60)
    print("STEP 3: Training CNN model")
    print("=" * 60)
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    model.save(os.path.join(OUTPUT_DIR, "trained_model.h5"))
    print(f"\nModel saved to {OUTPUT_DIR}/trained_model.h5")

    print("\n" + "=" * 60)
    print("STEP 4: Evaluating on test set")
    print("=" * 60)
    evaluate(model, X_test, y_test, history)


# --------------------------------------------------------------------------
# STEP 4: EVALUATION -- Accuracy, Precision, Recall, F1, Confusion Matrix, ROC
# --------------------------------------------------------------------------
def evaluate(model, X_test, y_test, history=None):
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted"
    )

    print(f"\nTest Accuracy : {acc*100:.2f}%")
    print(f"Precision     : {precision*100:.2f}%")
    print(f"Recall        : {recall*100:.2f}%")
    print(f"F1-Score      : {f1*100:.2f}%")

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
    print("\nClassification Report:\n", report)
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Test Accuracy : {acc*100:.2f}%\n")
        f.write(f"Precision     : {precision*100:.2f}%\n")
        f.write(f"Recall        : {recall*100:.2f}%\n")
        f.write(f"F1-Score      : {f1*100:.2f}%\n\n")
        f.write(report)

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    # --- ROC Curve (one-vs-rest for each class) ---
    y_true_bin = label_binarize(y_true, classes=list(range(len(CLASS_NAMES))))
    plt.figure(figsize=(6, 5))
    for i, class_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_name} (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (One-vs-Rest)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"), dpi=150)
    plt.close()

    # --- Training history (accuracy & loss curves) ---
    if history is not None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(history.history["accuracy"], label="Train")
        axes[0].plot(history.history["val_accuracy"], label="Validation")
        axes[0].set_title("Model Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()

        axes[1].plot(history.history["loss"], label="Train")
        axes[1].plot(history.history["val_loss"], label="Validation")
        axes[1].set_title("Model Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "training_history.png"), dpi=150)
        plt.close()

    print(f"\nAll evaluation plots saved in the '{OUTPUT_DIR}/' folder.")


# --------------------------------------------------------------------------
# BONUS: Show a before/after preprocessing comparison for your report figures
# --------------------------------------------------------------------------
def show_preprocessing_sample(sample_image_path):
    img = cv2.imread(sample_image_path)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    denoised = cv2.GaussianBlur(clahe, (3, 3), 0)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    titles = ["Original", "Grayscale", "CLAHE Enhanced", "Gaussian Filtered"]
    images = [cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB), gray, clahe, denoised]
    for ax, title, image in zip(axes, titles, images):
        cmap = None if title == "Original" else "gray"
        ax.imshow(image, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "preprocessing_comparison.png"), dpi=150)
    plt.close()
    print(f"Preprocessing comparison figure saved to {OUTPUT_DIR}/preprocessing_comparison.png")


if __name__ == "__main__":
    train()

    # Optional: generate a before/after preprocessing figure for the report.
    # Uncomment and point to any one sample image from your dataset:
    # show_preprocessing_sample("dataset/Benign/sample1.jpg")