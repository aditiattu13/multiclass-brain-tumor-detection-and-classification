import os

# =============================================================================
# PATHS
# =============================================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Your actual dataset
# Dataset/
# ├── Training/
# │   ├── glioma/
# │   ├── meningioma/
# │   ├── pituitary/
# │   └── notumor/
# │
# └── Testing/
#     ├── glioma/
#     ├── meningioma/
#     ├── pituitary/
#     └── notumor/

DATASET_DIR = os.path.join(PROJECT_DIR, "Dataset")

OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")

HYBRID_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "hybrid_4class_model.h5"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# =============================================================================
# IMAGE + TRAINING
# =============================================================================

IMG_SIZE = 160
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, 3)

BATCH_SIZE = 8

# Initial training
EPOCHS = 5

# Fine-tuning
FINE_TUNE_EPOCHS = 2

# Validation split
VALIDATION_SPLIT = 0.15

RANDOM_SEED = 42


# =============================================================================
# LEARNING RATES
# =============================================================================

LEARNING_RATE = 1e-3

FINE_TUNE_LEARNING_RATE = 1e-5


# =============================================================================
# 4-CLASS LABELS
# =============================================================================

NUM_CLASSES = 4

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "pituitary",
    "notumor"
]


# =============================================================================
# CALLBACKS
# =============================================================================

EARLY_STOPPING_PATIENCE = 10

REDUCE_LR_PATIENCE = 4

REDUCE_LR_FACTOR = 0.5