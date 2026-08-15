import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from config import DATASET_DIR, OUTPUT_DIR, CLASS_NAMES, IMG_SIZE
from utils import preprocess_image_rgb


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "hybrid_semi_supervised_final.keras"
)

TEST_DIR = os.path.join(
    DATASET_DIR,
    "Testing"
)

OUTPUT_FOLDER = os.path.join(
    OUTPUT_DIR,
    "semi_supervised"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("SEMI-SUPERVISED MODEL EVALUATION")
print("=" * 70)

print("\nLoading model...")
print(f"Model: {MODEL_PATH}")

model = tf.keras.models.load_model(
    MODEL_PATH,
    safe_mode=False
)

print("✓ Model loaded successfully")
print("Input shape :", model.input_shape)
print("Output shape:", model.output_shape)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\nLoading untouched Testing dataset...")

X_test = []
y_test = []

for class_index, class_name in enumerate(CLASS_NAMES):

    class_path = os.path.join(
        TEST_DIR,
        class_name
    )

    if not os.path.isdir(class_path):
        print(f"WARNING: Folder not found: {class_path}")
        continue

    image_files = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    print(
        f"{class_name:12s}: "
        f"{len(image_files):4d} images"
    )

    for image_name in image_files:

        image_path = os.path.join(
            class_path,
            image_name
        )

        image = preprocess_image_rgb(
            image_path
        )

        if image is not None:
            X_test.append(image)
            y_test.append(class_index)


X_test = np.array(
    X_test,
    dtype=np.float32
)

y_test = np.array(
    y_test,
    dtype=np.int32
)

print("\n✓ Test data loaded")
print("Test images:", X_test.shape)
print("Test labels:", y_test.shape)


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("EVALUATING ON TEST DATA")
print("=" * 70)

probabilities = model.predict(
    X_test,
    batch_size=8,
    verbose=1
)

y_pred = np.argmax(
    probabilities,
    axis=1
)


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

print(
    f"\n✓ Test Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print("\nClassification Report:")
print(report)


report_path = os.path.join(
    OUTPUT_FOLDER,
    "classification_report.txt"
)

with open(
    report_path,
    "w"
) as f:

    f.write(
        "SEMI-SUPERVISED HYBRID MODEL\n"
    )

    f.write(
        "TEST DATA CLASSIFICATION REPORT\n"
    )

    f.write("=" * 70 + "\n\n")

    f.write(
        f"Test Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    f.write(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(CLASS_NAMES)))
)

print("Confusion Matrix:")
print(cm)


cm_path = os.path.join(
    OUTPUT_FOLDER,
    "confusion_matrix.npy"
)

np.save(
    cm_path,
    cm
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions_path = os.path.join(
    OUTPUT_FOLDER,
    "predictions.npy"
)

np.save(
    predictions_path,
    y_pred
)


print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print(
    f"\nClassification report:\n"
    f"{report_path}"
)

print(
    f"\nConfusion matrix:\n"
    f"{cm_path}"
)

print(
    f"\nPredictions:\n"
    f"{predictions_path}"
)

print("\n✓ Semi-supervised evaluation completed!")