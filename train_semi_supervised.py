import os
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from config import (
    DATASET_DIR,
    MODELS_DIR,
    IMG_SIZE,
    BATCH_SIZE,
    NUM_CLASSES,
    CLASS_NAMES,
    RANDOM_SEED
)

# ============================================================
# SETTINGS
# ============================================================

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

SUPERVISED_RATIO = 0.30
CONFIDENCE_THRESHOLD = 0.90

EPOCHS = 5
LEARNING_RATE = 1e-5

SOURCE_MODEL = os.path.join(
    MODELS_DIR,
    "hybrid_4class_final.keras"
)

OUTPUT_MODEL = os.path.join(
    MODELS_DIR,
    "hybrid_semi_supervised_final.keras"
)

# ============================================================
# LOAD IMAGES
# ============================================================

def load_images():

    X = []
    y = []

    class_map = {
        "glioma": 0,
        "meningioma": 1,
        "pituitary": 2,
        "notumor": 3
    }

    training_dir = os.path.join(
        DATASET_DIR,
        "Training"
    )

    print("\nLoading training images...")

    for class_name, label in class_map.items():

        class_dir = os.path.join(
            training_dir,
            class_name
        )

        files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        ]

        print(
            f"{class_name:12s}: "
            f"{len(files)} images"
        )

        for filename in files:

            path = os.path.join(
                class_dir,
                filename
            )

            img = tf.keras.utils.load_img(
                path,
                target_size=(IMG_SIZE, IMG_SIZE)
            )

            img = tf.keras.utils.img_to_array(img)

            img = img / 255.0

            X.append(img)
            y.append(label)

    X = np.array(
        X,
        dtype=np.float32
    )

    y = np.array(
        y,
        dtype=np.int32
    )

    print("\nTotal images:", len(X))

    return X, y


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("SEMI-SUPERVISED HYBRID BRAIN TUMOR CLASSIFICATION")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load training data
    # --------------------------------------------------------

    X, y = load_images()

    # --------------------------------------------------------
    # 2. Split Training data
    # --------------------------------------------------------

    X_labeled, X_unlabeled, y_labeled, y_hidden = train_test_split(
        X,
        y,
        train_size=SUPERVISED_RATIO,
        random_state=RANDOM_SEED,
        stratify=y
    )

    print("\nDataset split:")
    print("Labeled images  :", len(X_labeled))
    print("Unlabeled images:", len(X_unlabeled))

    # IMPORTANT:
    # y_hidden is NOT used during pseudo-label generation.
    # It is only retained so that we know the original split.
    del y_hidden

    # --------------------------------------------------------
    # 3. Load existing trained model
    # --------------------------------------------------------

    print("\nLoading existing supervised model...")

    model = load_model(
        SOURCE_MODEL,
        safe_mode=False
    )

    print("✓ Existing model loaded")
    print("Input :", model.input_shape)
    print("Output:", model.output_shape)

    # --------------------------------------------------------
    # 4. Generate pseudo-labels
    # --------------------------------------------------------

    print("\nGenerating pseudo-labels...")
    print(
        "Confidence threshold:",
        CONFIDENCE_THRESHOLD
    )

    predictions = model.predict(
        X_unlabeled,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    pseudo_labels = np.argmax(
        predictions,
        axis=1
    )

    confidence = np.max(
        predictions,
        axis=1
    )

    # Keep only high-confidence predictions

    mask = confidence >= CONFIDENCE_THRESHOLD

    X_pseudo = X_unlabeled[mask]
    y_pseudo = pseudo_labels[mask]

    print("\nPseudo-label results:")
    print(
        "Unlabeled images       :",
        len(X_unlabeled)
    )

    print(
        "High-confidence images :",
        len(X_pseudo)
    )

    print(
        "Rejected images        :",
        len(X_unlabeled) - len(X_pseudo)
    )

    if len(X_pseudo) == 0:

        print(
            "\nERROR: No high-confidence "
            "pseudo-labels were generated."
        )

        return

    # --------------------------------------------------------
    # 5. Convert labels to one-hot
    # --------------------------------------------------------

    y_labeled_onehot = tf.keras.utils.to_categorical(
        y_labeled,
        NUM_CLASSES
    )

    y_pseudo_onehot = tf.keras.utils.to_categorical(
        y_pseudo,
        NUM_CLASSES
    )

    # --------------------------------------------------------
    # 6. Combine labeled + pseudo-labeled data
    # --------------------------------------------------------

    X_combined = np.concatenate(
        [
            X_labeled,
            X_pseudo
        ],
        axis=0
    )

    y_combined = np.concatenate(
        [
            y_labeled_onehot,
            y_pseudo_onehot
        ],
        axis=0
    )

    print("\nFinal semi-supervised dataset:")
    print(
        "Labeled samples       :",
        len(X_labeled)
    )

    print(
        "Pseudo-labeled samples:",
        len(X_pseudo)
    )

    print(
        "Total samples         :",
        len(X_combined)
    )

    # --------------------------------------------------------
    # 7. Fine-tune model
    # --------------------------------------------------------

    print("\nStarting semi-supervised training...")

    model.compile(
        optimizer=Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        X_combined,
        y_combined,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=0.15,
        shuffle=True,
        verbose=1
    )

    # --------------------------------------------------------
    # 8. Save model
    # --------------------------------------------------------

    model.save(
        OUTPUT_MODEL
    )

    print("\n" + "=" * 65)
    print("SEMI-SUPERVISED TRAINING COMPLETED")
    print("=" * 65)

    print(
        "\nModel saved to:"
    )

    print(
        OUTPUT_MODEL
    )

    print(
        "\nNext step:"
    )

    print(
        "Evaluate this model on the untouched Testing dataset."
    )


if __name__ == "__main__":
    main()