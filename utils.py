# utils.py
# Purpose: Utility functions for data loading, preprocessing, and visualization

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

from config import IMG_SIZE, CLASS_NAMES

print("✓ utils.py loaded")


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image_rgb(image_path):
    """
    Preprocess a single MRI image.

    Steps:
    1. Load image
    2. Resize to 224 x 224
    3. Convert BGR to RGB
    4. Normalize pixel values to 0-1

    Returns:
        Image array of shape (224, 224, 3)
    """

    try:
        img = cv2.imread(image_path)

        if img is None:
            print(f"Error: Could not load image {image_path}")
            return None

        # Resize image
        img = cv2.resize(
            img,
            (IMG_SIZE, IMG_SIZE)
        )

        # Convert BGR to RGB
        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        # Normalize pixel values
        img = img.astype("float32") / 255.0

        return img

    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None


# ==========================================
# DATA LOADING - 4 CLASS
# ==========================================

def load_4class_data(dataset_dir, split):
    """
    Load the 4-class brain MRI dataset.

    Expected dataset structure:

    Dataset/
        Training/
            glioma/
            meningioma/
            pituitary/
            notumor/

        Testing/
            glioma/
            meningioma/
            pituitary/
            notumor/

    Args:
        dataset_dir: Path to Dataset folder
        split: "Train" or "Test"

    Returns:
        X: Image array
        y: Integer class labels

    Label mapping:

        0 = glioma
        1 = meningioma
        2 = pituitary
        3 = notumor
    """

    X = []
    y = []

    # Convert Train/Test to actual folder names
    if split.lower() == "train":
        split_folder = "Training"

    elif split.lower() == "test":
        split_folder = "Testing"

    else:
        raise ValueError(
            "split must be either 'Train' or 'Test'"
        )

    split_path = os.path.join(
        dataset_dir,
        split_folder
    )

    # Class mapping
    class_map = {
        "glioma": 0,
        "meningioma": 1,
        "pituitary": 2,
        "notumor": 3
    }

    print(f"\n  Loading {split_folder} data...")
    print(f"  Path: {split_path}")

    # Check split folder
    if not os.path.isdir(split_path):
        raise FileNotFoundError(
            f"Dataset folder not found: {split_path}"
        )

    # Load each class
    for class_name, label in class_map.items():

        class_path = os.path.join(
            split_path,
            class_name
        )

        if not os.path.isdir(class_path):
            print(
                f"    WARNING: {class_path} not found"
            )
            continue

        # Get image files
        image_files = [
            f
            for f in os.listdir(class_path)
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        print(
            f"    {class_name:12s}: "
            f"{len(image_files):4d} images",
            end=""
        )

        # Process images
        for image_name in image_files:

            image_path = os.path.join(
                class_path,
                image_name
            )

            processed = preprocess_image_rgb(
                image_path
            )

            if processed is not None:
                X.append(processed)
                y.append(label)

        print(" ✓")

    # Convert to NumPy arrays
    X = np.array(
        X,
        dtype=np.float32
    )

    y = np.array(
        y,
        dtype=np.int32
    )

    print(
        f"  Loaded successfully: "
        f"{len(X)} images"
    )

    return X, y


# ==========================================
# BACKWARD COMPATIBILITY
# ==========================================

def load_stage1_data(dataset_dir, split):
    """
    Alias for load_4class_data.
    Kept for compatibility with older code.
    """

    return load_4class_data(
        dataset_dir,
        split
    )


# ==========================================
# CLASS WEIGHTING
# ==========================================

def get_class_weights(y):
    """
    Calculate class weights.

    This function is kept for compatibility.
    Your current dataset is balanced, so class
    weights are not required for training.
    """

    from sklearn.utils.class_weight import (
        compute_class_weight
    )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y),
        y=y
    )

    weight_dict = {
        i: float(weight)
        for i, weight in enumerate(class_weights)
    }

    print(
        "\n  Class Weights:"
    )

    for class_idx, class_name in enumerate(
        CLASS_NAMES
    ):
        print(
            f"    {class_name}: "
            f"{weight_dict[class_idx]:.4f}"
        )

    return weight_dict


# ==========================================
# VISUALIZATION - TRAINING HISTORY
# ==========================================

def plot_training_history(
    history,
    output_path
):
    """
    Plot training and validation accuracy/loss.
    """

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5)
    )

    # Accuracy
    axes[0].plot(
        history.history["accuracy"],
        label="Train Accuracy",
        linewidth=2.5
    )

    axes[0].plot(
        history.history["val_accuracy"],
        label="Validation Accuracy",
        linewidth=2.5
    )

    axes[0].set_title(
        "Model Accuracy Over Epochs",
        fontsize=14,
        fontweight="bold"
    )

    axes[0].set_xlabel(
        "Epoch",
        fontsize=11
    )

    axes[0].set_ylabel(
        "Accuracy",
        fontsize=11
    )

    axes[0].legend(
        fontsize=10
    )

    axes[0].grid(
        True,
        alpha=0.3,
        linestyle="--"
    )

    axes[0].set_ylim(
        [0, 1.05]
    )

    # Loss
    axes[1].plot(
        history.history["loss"],
        label="Train Loss",
        linewidth=2.5
    )

    axes[1].plot(
        history.history["val_loss"],
        label="Validation Loss",
        linewidth=2.5
    )

    axes[1].set_title(
        "Model Loss Over Epochs",
        fontsize=14,
        fontweight="bold"
    )

    axes[1].set_xlabel(
        "Epoch",
        fontsize=11
    )

    axes[1].set_ylabel(
        "Loss",
        fontsize=11
    )

    axes[1].legend(
        fontsize=10
    )

    axes[1].grid(
        True,
        alpha=0.3,
        linestyle="--"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"\n✓ Training history saved to "
        f"{output_path}"
    )

    plt.close()


# ==========================================
# VISUALIZATION - CONFUSION MATRIX
# ==========================================

def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    output_path,
    labels=None
):
    """
    Plot confusion matrix.
    """

    if labels is None:
        labels = list(
            range(len(class_names))
        )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Count"},
        ax=ax,
        annot_kws={"size": 12}
    )

    ax.set_title(
        "Confusion Matrix",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_ylabel(
        "True Label",
        fontsize=12
    )

    ax.set_xlabel(
        "Predicted Label",
        fontsize=12
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"✓ Confusion matrix saved to "
        f"{output_path}"
    )

    plt.close()


# ==========================================
# ROC CURVE
# ==========================================

def plot_roc_curve(
    y_true,
    y_prob,
    output_path
):
    """
    Plot ROC curve.

    This function is intended for binary
    classification.
    """

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob
    )

    roc_auc = auc(
        fpr,
        tpr
    )

    plt.figure(
        figsize=(10, 8)
    )

    plt.plot(
        fpr,
        tpr,
        lw=2.5,
        label=f"ROC Curve (AUC = {roc_auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        lw=2,
        linestyle="--",
        label="Random Classifier",
        alpha=0.7
    )

    plt.xlim(
        [-0.02, 1.02]
    )

    plt.ylim(
        [-0.02, 1.02]
    )

    plt.xlabel(
        "False Positive Rate",
        fontsize=12
    )

    plt.ylabel(
        "True Positive Rate",
        fontsize=12
    )

    plt.title(
        "ROC Curve - Model Performance",
        fontsize=14,
        fontweight="bold"
    )

    plt.legend(
        loc="lower right",
        fontsize=11
    )

    plt.grid(
        True,
        alpha=0.3,
        linestyle="--"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"✓ ROC curve saved to {output_path}"
    )

    plt.close()


# ==========================================
# SAVE CLASSIFICATION REPORT
# ==========================================

def save_classification_report(
    y_true,
    y_pred,
    class_names,
    output_path,
    labels=None
):
    """
    Save precision, recall and F1-score report.
    """

    if labels is None:
        labels = list(
            range(len(class_names))
        )

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        labels=labels,
        digits=4
    )

    with open(
        output_path,
        "w"
    ) as f:

        f.write(
            "=" * 80 + "\n"
        )

        f.write(
            "HYBRID 4-CLASS MODEL - "
            "CLASSIFICATION REPORT\n"
        )

        f.write(
            "=" * 80 + "\n\n"
        )

        f.write(
            "Metrics Explanation:\n"
        )

        f.write(
            "  - Precision: Of all predicted positive, "
            "how many were correct\n"
        )

        f.write(
            "  - Recall: Of all actual positive, "
            "how many were found\n"
        )

        f.write(
            "  - F1-Score: Harmonic mean of "
            "precision and recall\n"
        )

        f.write(
            "  - Support: Number of samples "
            "in true label\n\n"
        )

        f.write(
            "=" * 80 + "\n\n"
        )

        f.write(report)

        f.write(
            "\n" + "=" * 80 + "\n"
        )

    print(
        f"✓ Classification report saved to "
        f"{output_path}"
    )

    print(
        "\n" + report
    )


# ==========================================
# VISUALIZE SAMPLE IMAGES
# ==========================================

def visualize_sample_images(
    X,
    y,
    class_names,
    output_path,
    num_samples=12
):
    """
    Save random sample images from the dataset.
    """

    if len(X) == 0:
        print(
            "WARNING: No images available "
            "for visualization."
        )
        return

    num_samples = min(
        num_samples,
        len(X)
    )

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(14, 10)
    )

    axes = axes.ravel()

    for i in range(12):

        if i < num_samples:

            idx = np.random.randint(
                0,
                len(X)
            )

            axes[i].imshow(
                X[idx]
            )

            axes[i].set_title(
                class_names[y[idx]],
                fontsize=11,
                fontweight="bold"
            )

        axes[i].axis("off")

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        f"✓ Sample images saved to "
        f"{output_path}"
    )

    plt.close()