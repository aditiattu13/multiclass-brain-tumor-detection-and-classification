"""
3-STAGE HIERARCHICAL SEMI-SUPERVISED REFINEMENT + GRAD-CAM
(save as semi_supervised_refine.py; needs train_supervised.py in the same folder)

  python semi_supervised_refine.py                      -> refine + full test evaluation
  python semi_supervised_refine.py predict image.jpg    -> prediction + Grad-CAM image

Hierarchy: Tumor? -> Benign/Malignant(GLIOMA) -> Meningioma/Pituitary
Pseudo-labels: ResNet50+DenseNet121 ensemble, confidence >= 90%
Checkpoint after EVERY epoch, automatic resume.
"""

import sys, base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report, accuracy_score,
                             precision_recall_fscore_support)

from train_supervised import *          # shared config, data, models, run_phase
from train_supervised import OUTPUT_DIR as SOURCE_DIR

# ============================================================
# CONFIGURATION
# ============================================================
OUTPUT_DIR = "outputs_v2_supervised"
FINAL_DIR = os.path.join(OUTPUT_DIR, "final_models")
CONFIDENCE_THRESHOLD = 0.90
REFINE_EPOCHS = 6
REFINE_LR = 2e-5
TUMOR_T = 0.50
MIN_GLIOMA_RECALL = 0.92                # target used when auto-picking the malignant threshold
LAST_CONV = {"resnet50": "conv5_block3_out", "densenet": "relu"}

os.makedirs(FINAL_DIR, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================
def pick_malignant_threshold(p_mal, y_val):
    """Highest balanced accuracy among thresholds that keep glioma recall >= target."""
    best, best_bal, fb, fb_bal = None, -1, 0.5, -1
    for t in np.arange(0.20, 0.71, 0.02):
        pred = p_mal >= t
        rec = pred[y_val == 1].mean()
        spec = (~pred[y_val == 0]).mean()
        bal = (rec + spec) / 2
        if bal > fb_bal:
            fb, fb_bal = t, bal
        if rec >= MIN_GLIOMA_RECALL and bal > best_bal:
            best, best_bal = t, bal
    return round(float(best if best is not None else fb), 2)


def hier_combine(p1, p2, p3, t_tumor, t_mal):
    """p1 = P(tumor), p2 = P(malignant), p3 = (N,2) meningioma/pituitary."""
    return np.where(p1 < t_tumor, 3, np.where(p2 >= t_mal, 2, p3.argmax(1)))


def refine_backbone(stage, bk, Xa, ya, Xv, yv):
    src = os.path.join(SOURCE_DIR, f"{stage}_{bk}.keras")
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src} not found - run train_supervised.py first")
    tr = make_ds(Xa, ya, bk, True, sample_weights(ya, CLASS_BOOST.get(stage)))
    va = make_ds(Xv, yv, bk, False)          # REAL labels only

    def build():
        m = tf.keras.models.load_model(src)
        set_trainable(m, "finetune"); compile_model(m, REFINE_LR)
        return m
    d = os.path.join(OUTPUT_DIR, "ckpt", f"{stage}_{bk}_semi")
    return run_phase(d, build, tr, va, REFINE_EPOCHS, KEEP_ALL_EPOCHS)


# ============================================================
# MAIN: REFINE + EVALUATE
# ============================================================
def main():
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    print("=" * 60 + "\n3-STAGE SEMI-SUPERVISED REFINEMENT\n" + "=" * 60)
    print("Training split:");  X, y = load_split(os.path.join(DATASET_DIR, "Training"))
    print("Testing split:");   Xte, yte = load_split(os.path.join(DATASET_DIR, "Testing"))

    final, thr = {}, {"tumor": TUMOR_T, "malignant": 0.5}

    for stage in STAGES:
        print(f"\n{'#' * 60}\n# {stage}\n{'#' * 60}")
        X_lab, y_lab, X_unl, y_unl_hidden, X_val, y_val = split_stage(stage, X, y)

        sup = {bk: tf.keras.models.load_model(
                   os.path.join(SOURCE_DIR, f"{stage}_{bk}.keras"), compile=False)
               for bk in BACKBONES}
        acc_sup = accuracy_score(y_val, ensemble_probs(sup, X_val).argmax(1))
        print(f"supervised ensemble val acc: {acc_sup * 100:.2f}%")

        # ---- pseudo-labels from the ensemble ----
        P = ensemble_probs(sup, X_unl)
        keep = P.max(1) >= CONFIDENCE_THRESHOLD
        pl = P.argmax(1)
        print(f"pseudo-labels kept: {keep.sum()}/{len(X_unl)}"
              + (f" | their accuracy (monitor only): "
                 f"{(pl[keep] == y_unl_hidden[keep]).mean() * 100:.2f}%" if keep.any() else ""))
        X_aug = np.concatenate([X_lab, X_unl[keep]])
        y_aug = np.concatenate([y_lab, pl[keep]])
        print(f"refinement set: {len(X_aug)} images")

        # ---- refine both backbones ----
        ref = {bk: refine_backbone(stage, bk, X_aug, y_aug, X_val, y_val) for bk in BACKBONES}
        acc_ref = accuracy_score(y_val, ensemble_probs(ref, X_val).argmax(1))
        print(f"refined ensemble val acc: {acc_ref * 100:.2f}%")

        final[stage] = ref if acc_ref >= acc_sup else sup
        print(f"using {'REFINED' if acc_ref >= acc_sup else 'SUPERVISED'} models for {stage}")

        if stage == "stage2":
            p_mal = ensemble_probs(final[stage], X_val)[:, 1]
            thr["malignant"] = pick_malignant_threshold(p_mal, y_val)
            print(f"malignant (glioma) threshold chosen on validation: {thr['malignant']}")

        for bk, m in final[stage].items():
            m.save(os.path.join(FINAL_DIR, f"{stage}_{bk}.keras"))

    with open(os.path.join(OUTPUT_DIR, "thresholds.json"), "w") as f:
        json.dump(thr, f)

    # ---------- test: per stage ----------
    print("\n" + "=" * 60 + "\nTEST RESULTS\n" + "=" * 60)
    for stage in STAGES:
        Xs, ys = stage_view(stage, Xte, yte)
        p = ensemble_probs(final[stage], Xs)
        pred = (p[:, 1] >= thr["malignant"]).astype(int) if stage == "stage2" else p.argmax(1)
        print(f"{stage} test accuracy: {accuracy_score(ys, pred) * 100:.2f}%")

    # ---------- test: full hierarchy ----------
    p1 = ensemble_probs(final["stage1"], Xte)[:, 1]
    p2 = ensemble_probs(final["stage2"], Xte)[:, 1]
    p3 = ensemble_probs(final["stage3"], Xte)
    pred = hier_combine(p1, p2, p3, thr["tumor"], thr["malignant"])

    acc = accuracy_score(yte, pred)
    pr, rc, f1, _ = precision_recall_fscore_support(yte, pred, average="weighted")
    report = classification_report(yte, pred, target_names=CLASSES, digits=4)
    print(f"\nFULL PIPELINE TEST ACCURACY: {acc * 100:.2f}%")
    print(f"Precision {pr * 100:.2f}% | Recall {rc * 100:.2f}% | F1 {f1 * 100:.2f}%\n")
    print(report)

    with open(os.path.join(OUTPUT_DIR, "full_pipeline_semisupervised_report.txt"), "w") as f:
        f.write(f"Full pipeline accuracy: {acc * 100:.2f}%\n"
                f"Thresholds: {thr}\n\n{report}")

    cm = confusion_matrix(yte, pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("3-Stage Hierarchical Semi-Supervised\nResNet50 + DenseNet121")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "full_pipeline_semisupervised_confusion_matrix.png"), dpi=150)
    plt.close()
    print(f"\nResults saved in: {OUTPUT_DIR}")


# ============================================================
# GRAD-CAM + INFERENCE (use this from your backend / result page)
# ============================================================
def grad_cam(model, x, conv_name, class_idx):
    gm = tf.keras.Model(model.input, [model.get_layer(conv_name).output,
                                      model.get_layer("logits").output])
    with tf.GradientTape() as tape:
        conv, logits = gm(x, training=False)
        score = logits[:, class_idx]                    # pre-softmax: no saturation
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * conv, axis=-1))[0].numpy()
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    cam -= cam.min()
    return cam / (cam.max() + 1e-8)


def overlay(gray, cam, alpha=0.5, box=True):
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(base, 1 - alpha, heat, alpha, 0)
    out = np.where((cam > 0.25)[..., None], blended, base).astype("uint8")
    if box:
        cnts, _ = cv2.findContours((cam >= 0.6).astype("uint8"),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 2)
    return out


def b64(img):
    return base64.b64encode(cv2.imencode(".png", img)[1]).decode()


class HierarchicalPredictor:
    def __init__(self, model_dir=FINAL_DIR, thr_file=None):
        thr_file = thr_file or os.path.join(OUTPUT_DIR, "thresholds.json")
        self.thr = json.load(open(thr_file))
        self.m = {s: {bk: tf.keras.models.load_model(
                      os.path.join(model_dir, f"{s}_{bk}.keras"), compile=False)
                      for bk in BACKBONES} for s in STAGES}

    def _probs(self, stage, gray):
        return ensemble_probs(self.m[stage], gray[None])[0]

    def _cam(self, stage, gray, cls):
        return np.mean([grad_cam(m, normalize(gray_to_rgb(gray[None]), bk), LAST_CONV[bk], cls)
                        for bk, m in self.m[stage].items()], axis=0)

    def predict(self, image_path, as_base64=True):
        enc = b64 if as_base64 else (lambda im: im)
        gray = preprocess_gray(image_path)
        p_tumor = float(self._probs("stage1", gray)[1])
        res = {"original": enc(gray), "p_tumor": p_tumor}

        if p_tumor < self.thr["tumor"]:
            return {**res, "label": "NOTUMOR", "confidence": 1 - p_tumor,
                    "overlay": None, "stage_overlay": None}

        p_mal = float(self._probs("stage2", gray)[1])
        if p_mal >= self.thr["malignant"]:
            label, conf, stage, cls = "GLIOMA", p_mal, "stage2", 1
        else:
            p3 = self._probs("stage3", gray)
            cls = int(p3.argmax())
            label, conf, stage = CLASSES[cls], (1 - p_mal) * float(p3[cls]), "stage3"

        return {**res, "label": label, "confidence": conf, "p_malignant": p_mal,
                # affected area = where the tumor detector (stage 1) looked
                "overlay": enc(overlay(gray, self._cam("stage1", gray, 1))),
                # evidence for the final tumor type (stage 2 or 3)
                "stage_overlay": enc(overlay(gray, self._cam(stage, gray, cls), box=False))}


def demo_predict(image_path):
    r = HierarchicalPredictor().predict(image_path, as_base64=False)
    print(f"Prediction: {r['label']}  (confidence {r['confidence'] * 100:.1f}%)")
    if r["overlay"] is not None:
        side = np.hstack([cv2.cvtColor(r["original"], cv2.COLOR_GRAY2BGR), r["overlay"]])
        cv2.imwrite("gradcam_result.png", side)
        print("Saved gradcam_result.png")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "predict":
        demo_predict(sys.argv[2])
    else:
        main()