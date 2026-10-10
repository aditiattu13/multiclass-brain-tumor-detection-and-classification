"""
3-STAGE HIERARCHICAL SUPERVISED PRE-TRAINING  (save as train_supervised.py)

Stage 1: Tumor / No Tumor
Stage 2: Benign / Malignant(glioma)      (tumor images only)
Stage 3: Meningioma / Pituitary          (benign images only)

Trains ResNet50 + DenseNet121 on the 30% LABELED split only.
Checkpoints after EVERY epoch; re-run the script to resume.
Output: outputs_3stage_resnet_densenet/{stage}_{backbone}.keras
"""

import os, json
import numpy as np
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50, DenseNet121

# ============================================================
# CONFIGURATION
# ============================================================
DATASET_DIR = "Dataset"
OUTPUT_DIR = "outputs_v2_supervised"

IMG_SIZE = 224
BATCH_SIZE = 16
RANDOM_STATE = 42

SUPERVISED_RATIO = 0.30      # labeled share of the training pool
VAL_RATIO = 0.15             # real-labeled validation hold-out

HEAD_EPOCHS, HEAD_LR = 3, 1e-3
FINETUNE_EPOCHS, FINETUNE_LR = 12, 3e-5
FINETUNE_FROM = "conv4_"     # unfreeze from this block upward (BatchNorm stays frozen)
KEEP_ALL_EPOCHS = False      # True = also keep a weights file for every epoch (more disk)

CLASS_BOOST = {"stage2": {1: 1.3}}   # extra weight on glioma (malignant) in stage 2

CLASSES = ["MENINGIOMA", "PITUITARY", "GLIOMA", "NOTUMOR"]       # final ids 0..3
CLASS_DIRS = [(0, "BENIGN/meningioma"), (1, "BENIGN/pituitary"),
              (2, "MALIGNANT/glioma"), (3, "notumor")]
BACKBONES = ["resnet50", "densenet"]
STAGES = ["stage1", "stage2", "stage3"]
EXTS = (".jpg", ".jpeg", ".png")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# DATA
# ============================================================
def preprocess_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.createCLAHE(2.0, (8, 8)).apply(img)
    return cv2.GaussianBlur(img, (3, 3), 0)               # uint8 (224,224)


def load_split(split_dir):
    X, y = [], []
    for cid, rel in CLASS_DIRS:
        d = os.path.join(split_dir, *rel.split("/"))
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Missing folder: {d}")
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(EXTS))
        print(f"  {rel:20s}: {len(files)} images")
        for f in files:
            im = preprocess_gray(os.path.join(d, f))
            if im is not None:
                X.append(im); y.append(cid)
    return np.stack(X), np.array(y)


def stage_view(stage, X, y):
    if stage == "stage1":                          # 0 no tumor, 1 tumor
        return X, (y != 3).astype(int)
    if stage == "stage2":                          # 0 benign, 1 malignant (glioma)
        m = y != 3
        return X[m], (y[m] == 2).astype(int)
    m = (y == 0) | (y == 1)                        # stage3: 0 meningioma, 1 pituitary
    return X[m], y[m]


def split_stage(stage, X, y):
    """Deterministic split. Script 2 calls the same function -> identical splits."""
    Xs, ys = stage_view(stage, X, y)
    X_rest, X_val, y_rest, y_val = train_test_split(
        Xs, ys, test_size=VAL_RATIO, stratify=ys, random_state=RANDOM_STATE)
    X_lab, X_unl, y_lab, y_unl = train_test_split(
        X_rest, y_rest, train_size=SUPERVISED_RATIO, stratify=y_rest,
        random_state=RANDOM_STATE)
    return X_lab, y_lab, X_unl, y_unl, X_val, y_val


def sample_weights(y, boost=None):
    counts = np.bincount(y)
    cw = len(y) / (len(counts) * counts)
    for c, f in (boost or {}).items():
        cw[c] *= f
    return cw[y].astype("float32")


# ============================================================
# INPUT PIPELINE (identical at train / refine / inference)
# ============================================================
def gray_to_rgb(x):
    return tf.repeat(tf.cast(x, tf.float32)[..., None], 3, axis=-1)      # 0..255


def normalize(x, backbone):
    if backbone == "resnet50":
        return x - tf.constant([103.939, 116.779, 123.68])
    return (x / 255.0 - tf.constant([0.485, 0.456, 0.406])) / tf.constant([0.229, 0.224, 0.225])


def make_ds(X, y, backbone, train, w=None):
    ds = tf.data.Dataset.from_tensor_slices((X, y) if w is None else (X, y, w))
    if train:
        ds = ds.shuffle(2048, seed=RANDOM_STATE)
    ds = ds.batch(BATCH_SIZE)
    aug = tf.keras.Sequential([
        layers.RandomFlip("horizontal"), layers.RandomRotation(0.06),
        layers.RandomZoom(0.1), layers.RandomContrast(0.15)]) if train else None

    def prep(x, y, *w):
        x = gray_to_rgb(x)
        if train:
            x = aug(x, training=True)
        return (normalize(x, backbone), y) + tuple(w)

    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def predict_probs(model, X, backbone):
    ds = (tf.data.Dataset.from_tensor_slices(X).batch(BATCH_SIZE)
          .map(lambda x: normalize(gray_to_rgb(x), backbone)).prefetch(tf.data.AUTOTUNE))
    return model.predict(ds, verbose=0)


def ensemble_probs(models_dict, X):
    return np.mean([predict_probs(m, X, bk) for bk, m in models_dict.items()], axis=0)


# ============================================================
# MODEL  (flat model: Grad-CAM friendly, separate 'logits' layer)
# ============================================================
def build_model(backbone, num_classes=2):
    Base = ResNet50 if backbone == "resnet50" else DenseNet121
    base = Base(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(0.4, name="drop")(x)
    logits = layers.Dense(num_classes, name="logits")(x)
    probs = layers.Softmax(name="probs")(logits)
    return models.Model(base.input, probs, name=backbone)


def set_trainable(model, mode):
    if mode == "head":
        for l in model.layers:
            l.trainable = (l.name == "logits")
    else:
        start = next(i for i, l in enumerate(model.layers) if l.name.startswith(FINETUNE_FROM))
        for i, l in enumerate(model.layers):
            l.trainable = i >= start and not isinstance(l, layers.BatchNormalization)
        model.get_layer("logits").trainable = True


def compile_model(model, lr):
    model.compile(tf.keras.optimizers.Adam(lr, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


# ============================================================
# CHECKPOINT EVERY EPOCH + RESUME
# ============================================================
def best_path(d): return os.path.join(d, "best.keras")
def last_path(d): return os.path.join(d, "last.keras")


def save_atomic(model, path):
    tmp = path.replace(".keras", ".tmp.keras")
    model.save(tmp)
    os.replace(tmp, path)                      # never leaves a half-written checkpoint


class ResumeCheckpoint(tf.keras.callbacks.Callback):
    def __init__(self, d, state, keep_all=False):
        super().__init__()
        self.d, self.state, self.keep_all = d, state, keep_all

    def on_epoch_end(self, epoch, logs=None):
        va = float((logs or {}).get("val_accuracy", 0))
        if va > self.state["best"]:
            self.state["best"] = va
            save_atomic(self.model, best_path(self.d))
        save_atomic(self.model, last_path(self.d))          # full model + optimizer state
        if self.keep_all:
            self.model.save_weights(os.path.join(self.d, f"epoch_{epoch + 1:02d}.weights.h5"))
        self.state["epoch"] = epoch + 1
        with open(os.path.join(self.d, "state.json"), "w") as f:
            json.dump(self.state, f)
        print(f"\n[CHECKPOINT] epoch {epoch + 1} saved | best val_acc {self.state['best']:.4f}")


def run_phase(d, build_fn, train_ds, val_ds, epochs, keep_all=False):
    os.makedirs(d, exist_ok=True)
    sf = os.path.join(d, "state.json")
    state = {"epoch": 0, "best": -1.0}
    if os.path.exists(sf):
        try:
            state = json.load(open(sf))
        except Exception:
            pass

    if state["epoch"] >= epochs:
        print(f"[SKIP] {d} already complete")
        return tf.keras.models.load_model(
            best_path(d) if os.path.exists(best_path(d)) else last_path(d))

    if state["epoch"] > 0 and os.path.exists(last_path(d)):
        print(f"[RESUME] {d} -> continuing from epoch {state['epoch'] + 1}")
        model = tf.keras.models.load_model(last_path(d))
    else:
        state = {"epoch": 0, "best": -1.0}
        model = build_fn()

    model.fit(train_ds, validation_data=val_ds, initial_epoch=state["epoch"],
              epochs=epochs, callbacks=[ResumeCheckpoint(d, state, keep_all)], verbose=1)
    return tf.keras.models.load_model(best_path(d))


# ============================================================
# TRAIN ONE (stage, backbone)
# ============================================================
def fit_supervised(stage, bk, Xl, yl, Xv, yv):
    tr = make_ds(Xl, yl, bk, True, sample_weights(yl, CLASS_BOOST.get(stage)))
    va = make_ds(Xv, yv, bk, False)
    base = os.path.join(OUTPUT_DIR, "ckpt", f"{stage}_{bk}")

    def build_head():
        m = build_model(bk)
        set_trainable(m, "head"); compile_model(m, HEAD_LR)
        return m
    A = run_phase(base + "_A_head", build_head, tr, va, HEAD_EPOCHS, KEEP_ALL_EPOCHS)

    def build_ft():
        set_trainable(A, "finetune"); compile_model(A, FINETUNE_LR)
        return A
    return run_phase(base + "_B_finetune", build_ft, tr, va, FINETUNE_EPOCHS, KEEP_ALL_EPOCHS)


def main():
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    print("=" * 60 + "\n3-STAGE SUPERVISED PRE-TRAINING (30% labeled)\n" + "=" * 60)
    print("Loading Training split:")
    X, y = load_split(os.path.join(DATASET_DIR, "Training"))

    for stage in STAGES:
        X_lab, y_lab, X_unl, _, X_val, y_val = split_stage(stage, X, y)
        print(f"\n{'#' * 60}\n# {stage}: labeled {len(X_lab)} | unlabeled {len(X_unl)} "
              f"| val {len(X_val)}\n{'#' * 60}")
        for bk in BACKBONES:
            print(f"\n--- {stage}_{bk} ---")
            model = fit_supervised(stage, bk, X_lab, y_lab, X_val, y_val)
            acc = (predict_probs(model, X_val, bk).argmax(1) == y_val).mean()
            print(f"{stage}_{bk} validation accuracy: {acc * 100:.2f}%")
            model.save(os.path.join(OUTPUT_DIR, f"{stage}_{bk}.keras"))

    print("\nSUPERVISED PRE-TRAINING COMPLETE -> now run semi_supervised_refine.py")


if __name__ == "__main__":
    main()