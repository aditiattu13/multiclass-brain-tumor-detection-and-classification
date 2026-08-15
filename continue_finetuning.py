import os
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

from config import (
    DATASET_DIR,
    OUTPUT_DIR,
    MODELS_DIR,
    NUM_CLASSES,
    CLASS_NAMES,
    BATCH_SIZE,
    VALIDATION_SPLIT,
    RANDOM_SEED,
    FINE_TUNE_EPOCHS,
    FINE_TUNE_LEARNING_RATE,
)

from semi_supervised_hybrid_model import unfreeze_top_layers

from utils import (
    load_4class_data,
    plot_confusion_matrix,
    save_classification_report,
)


# ============================================================
# PATHS
# ============================================================

PHASE1_MODEL = os.path.join(
    MODELS_DIR,
    "hybrid_phase1_best.keras"
)

FINAL_MODEL = os.path.join(
    MODELS_DIR,
    "hybrid_4class_final.keras"
)

FINETUNE_MODEL = os.path.join(
    MODELS_DIR,
    "hybrid_finetune_best.keras"
)


# ============================================================
# MAIN
# ============================================================

def continue_finetuning():

    print("=" * 70)
    print("CONTINUING FROM PHASE 1")
    print("RESNET50 + DENSENET121 HYBRID MODEL")
    print("=" * 70)

    # ========================================================
    # STEP 1: CHECK SAVED MODEL
    # ========================================================

    print("\n[1/6] Checking Phase 1 model...")

    if not os.path.exists(PHASE1_MODEL):
        raise FileNotFoundError(
            f"Phase 1 model not found:\n{PHASE1_MODEL}"
        )

    print("Found:")
    print(PHASE1_MODEL)

    # ========================================================
    # STEP 2: LOAD DATA
    # ========================================================

    print("\n[2/6] Loading dataset...")

    X_train_full, y_train_full = load_4class_data(
        DATASET_DIR,
        "Train"
    )

    X_test, y_test = load_4class_data(
        DATASET_DIR,
        "Test"
    )

    print("\nTraining:", X_train_full.shape)
    print("Testing :", X_test.shape)

    # ========================================================
    # SAME TRAIN / VALIDATION SPLIT
    # ========================================================

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SPLIT,
        stratify=y_train_full,
        random_state=RANDOM_SEED
    )

    print("\nTraining samples  :", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples   :", len(X_test))

    y_val_onehot = to_categorical(
        y_val,
        NUM_CLASSES
    )

    # ========================================================
    # STEP 3: LOAD SAVED PHASE 1 MODEL
    # ========================================================

    print("\n[3/6] Loading Phase 1 model...")

    model = tf.keras.models.load_model(
    PHASE1_MODEL,
    safe_mode=False
    )

    print("Phase 1 model loaded successfully.")

    # ========================================================
    # STEP 4: UNFREEZE TOP LAYERS
    # ========================================================

    print("\n[4/6] Preparing fine-tuning...")

    model = unfreeze_top_layers(
        model,
        num_layers=5
    )

    # Recompile with small learning rate
    model.compile(
        optimizer=Adam(
            learning_rate=FINE_TUNE_LEARNING_RATE
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Top 20 layers of each backbone are trainable.")
    print(
        f"Fine-tuning learning rate: "
        f"{FINE_TUNE_LEARNING_RATE}"
    )

    # ========================================================
    # CALLBACKS
    # ========================================================

    callbacks = [

        ModelCheckpoint(
            FINETUNE_MODEL,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=1,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # ========================================================
    # STEP 5: FINE-TUNE
    # ========================================================

    print("\n" + "=" * 70)
    print("PHASE 2 — FINE-TUNING")
    print("=" * 70)

    history = model.fit(
        X_train,
        to_categorical(
            y_train,
            NUM_CLASSES
        ),
        batch_size=BATCH_SIZE,
        validation_data=(
            X_val,
            y_val_onehot
        ),
        epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks,
        shuffle=True,
        verbose=1
    )

    # ========================================================
    # STEP 6: SAVE FINAL MODEL
    # ========================================================

    print("\n[6/6] Saving final model...")

    model.save(
        FINAL_MODEL
    )

    print(
        f"\nFinal model saved to:\n{FINAL_MODEL}"
    )

    # ========================================================
    # TEST EVALUATION
    # ========================================================

    print("\n" + "=" * 70)
    print("EVALUATING ON TEST DATA")
    print("=" * 70)

    y_prob = model.predict(
        X_test,
        batch_size=BATCH_SIZE,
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
        f"FINAL TEST ACCURACY: "
        f"{accuracy * 100:.2f}%"
    )
    print("=" * 70)

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    confusion_path = os.path.join(
        OUTPUT_DIR,
        "hybrid_finetuned_confusion_matrix.png"
    )

    plot_confusion_matrix(
        y_test,
        y_pred,
        CLASS_NAMES,
        confusion_path,
        labels=list(
            range(NUM_CLASSES)
        )
    )

    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    report_path = os.path.join(
        OUTPUT_DIR,
        "hybrid_finetuned_classification_report.txt"
    )

    save_classification_report(
        y_test,
        y_pred,
        CLASS_NAMES,
        report_path,
        labels=list(
            range(NUM_CLASSES)
        )
    )

    print("\n" + "=" * 70)
    print("FINE-TUNING COMPLETED")
    print("=" * 70)

    print("\nFiles created:")

    print(
        f"Best fine-tuned model:\n"
        f"{FINETUNE_MODEL}"
    )

    print(
        f"\nFinal model:\n"
        f"{FINAL_MODEL}"
    )

    print(
        f"\nConfusion matrix:\n"
        f"{confusion_path}"
    )

    print(
        f"\nClassification report:\n"
        f"{report_path}"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    continue_finetuning()