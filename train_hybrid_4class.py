import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

from config import (
    BATCH_SIZE,
    DATASET_DIR,
    MODELS_DIR,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    FINE_TUNE_EPOCHS,
    OUTPUT_DIR,
    RANDOM_SEED,
    REDUCE_LR_FACTOR,
    REDUCE_LR_PATIENCE,
    VALIDATION_SPLIT,
    CLASS_NAMES,
    NUM_CLASSES,
    HYBRID_MODEL_PATH,
)

from semi_supervised_hybrid_model import (
    build_hybrid_4class_model,
    unfreeze_top_layers,
)

from utils import (
    load_4class_data,
    plot_confusion_matrix,
    plot_training_history,
    save_classification_report,
    visualize_sample_images,
)


# ============================================================
# CALLBACKS
# ============================================================

def get_callbacks(checkpoint_path):

    return [
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


# ============================================================
# DATA AUGMENTATION
# ============================================================

def get_train_generator(X_train, y_train_onehot):

    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.10,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    return datagen.flow(
        X_train,
        y_train_onehot,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=RANDOM_SEED,
    )


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train_hybrid_4class():

    print("=" * 70)
    print("HYBRID RESNET50 + DENSENET121")
    print("4-CLASS BRAIN MRI CLASSIFICATION")
    print("=" * 70)

    # ========================================================
    # STEP 1: LOAD DATASET
    # ========================================================

    print("\n[1/7] Loading dataset...")

    X_train_full, y_train_full = load_4class_data(
        DATASET_DIR,
        "Train"
    )

    X_test, y_test = load_4class_data(
        DATASET_DIR,
        "Test"
    )

    if len(X_train_full) == 0:
        raise RuntimeError("Training dataset is empty.")

    if len(X_test) == 0:
        raise RuntimeError("Testing dataset is empty.")

    print("\nDataset loaded successfully.")

    print("Training images:", X_train_full.shape)
    print("Testing images :", X_test.shape)

    # ========================================================
    # STEP 2: VISUALIZE SAMPLE IMAGES
    # ========================================================

    print("\n[2/7] Creating sample image visualization...")

    visualize_sample_images(
        X_train_full,
        y_train_full,
        CLASS_NAMES,
        os.path.join(
            OUTPUT_DIR,
            "sample_images.png"
        ),
    )

    # ========================================================
    # STEP 3: TRAIN / VALIDATION SPLIT
    # ========================================================

    print("\n[3/7] Splitting training data...")

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SPLIT,
        stratify=y_train_full,
        random_state=RANDOM_SEED,
    )

    print("Training samples  :", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples   :", len(X_test))

    # ========================================================
    # ONE-HOT ENCODING
    # ========================================================

    y_train_onehot = to_categorical(
        y_train,
        NUM_CLASSES
    )

    y_val_onehot = to_categorical(
        y_val,
        NUM_CLASSES
    )

    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )

    class_weight_dict = {
        i: float(weight)
        for i, weight in enumerate(class_weights)
    }

    print("\nClass weights:")

    for i, weight in class_weight_dict.items():
        print(
            f"  {CLASS_NAMES[i]}: {weight:.4f}"
        )

    # ========================================================
    # BATCH STEPS
    # ========================================================

    steps_per_epoch = max(
        1,
        len(X_train) // BATCH_SIZE
    )

    print(
        "\nSteps per epoch:",
        steps_per_epoch
    )

    # ========================================================
    # STEP 4: BUILD HYBRID MODEL
    # ========================================================

    print("\n[4/7] Building hybrid model...")

    model = build_hybrid_4class_model(
        num_classes=NUM_CLASSES,
        trainable_backbones=False,
    )

    model.summary()

    # ========================================================
    # PHASE 1
    # FROZEN RESNET50 + DENSENET121
    # ========================================================

    print("\n" + "=" * 70)
    print("PHASE 1")
    print("Training fusion + classification head")
    print("ResNet50 and DenseNet121 are FROZEN")
    print("=" * 70)

    train_gen = get_train_generator(
        X_train,
        y_train_onehot
    )

    phase1_model_path = os.path.join(
        MODELS_DIR,
        "hybrid_phase1_best.keras"
    )

    history_1 = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=(
            X_val,
            y_val_onehot
        ),
        epochs=EPOCHS,
        callbacks=get_callbacks(
            phase1_model_path
        ),
        class_weight=class_weight_dict,
        verbose=1,
    )

    # ========================================================
    # STEP 5: FINE-TUNING
    # ========================================================

    print("\n[5/7] Fine-tuning top backbone layers...")

    model = unfreeze_top_layers(
        model,
        num_layers=20
    )

    print("\nTop 20 layers of each backbone are now trainable.")

    train_gen = get_train_generator(
        X_train,
        y_train_onehot
    )

    phase2_model_path = os.path.join(
        MODELS_DIR,
        "hybrid_phase2_best.keras"
    )

    history_2 = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=(
            X_val,
            y_val_onehot
        ),
        epochs=FINE_TUNE_EPOCHS,
        callbacks=get_callbacks(
            phase2_model_path
        ),
        class_weight=class_weight_dict,
        verbose=1,
    )

    # ========================================================
    # STEP 6: SAVE FINAL MODEL
    # ========================================================

    print("\n[6/7] Saving final model...")

    model.save(
        HYBRID_MODEL_PATH
    )

    print(
        "Final model saved to:",
        HYBRID_MODEL_PATH
    )

    # ========================================================
    # TRAINING HISTORY
    # ========================================================

    plot_training_history(
        history_2,
        os.path.join(
            OUTPUT_DIR,
            "hybrid_training_history.png"
        )
    )

    # ========================================================
    # STEP 7: TEST EVALUATION
    # ========================================================

    print("\n[7/7] Evaluating on test dataset...")

    y_prob = model.predict(
        X_test,
        verbose=1
    )

    y_pred = np.argmax(
        y_prob,
        axis=1
    )

    accuracy = np.mean(
        y_pred == y_test
    )

    print("\n" + "=" * 70)
    print(
        f"FINAL TEST ACCURACY: {accuracy * 100:.2f}%"
    )
    print("=" * 70)

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    plot_confusion_matrix(
        y_test,
        y_pred,
        CLASS_NAMES,
        os.path.join(
            OUTPUT_DIR,
            "hybrid_confusion_matrix.png"
        ),
        labels=list(
            range(NUM_CLASSES)
        ),
    )

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    save_classification_report(
        y_test,
        y_pred,
        CLASS_NAMES,
        os.path.join(
            OUTPUT_DIR,
            "hybrid_classification_report.txt"
        ),
        labels=list(
            range(NUM_CLASSES)
        ),
    )

    print("\nTraining completed successfully.")

    print("\nGenerated files:")

    print(
        "  Model:",
        HYBRID_MODEL_PATH
    )

    print(
        "  Confusion matrix:",
        os.path.join(
            OUTPUT_DIR,
            "hybrid_confusion_matrix.png"
        )
    )

    print(
        "  Classification report:",
        os.path.join(
            OUTPUT_DIR,
            "hybrid_classification_report.txt"
        )
    )

    print(
        "  Training history:",
        os.path.join(
            OUTPUT_DIR,
            "hybrid_training_history.png"
        )
    )

    print("\nNext step:")
    print("  streamlit run app.py")


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    train_hybrid_4class()