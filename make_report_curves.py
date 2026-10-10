"""
make_report_curves.py  -> report-ready figures (300 dpi) in <OUTPUT_DIR>/report_curves/
  roc_curves.png            one-vs-rest ROC for the 4 final classes (+ micro average)
  pr_curves.png             precision-recall curves for the 4 classes
  stage_roc_curves.png      ROC for each hierarchy stage
  confusion_matrix_counts.png / confusion_matrix_percent.png
  per_class_metrics.png     precision / recall / F1 per class
  train_curves_*.png        accuracy+loss vs epoch (only if history was recorded, see patch below)
"""
from semi_supervised_refine import *
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize

CURVE_DIR = os.path.join(OUTPUT_DIR, "report_curves")
os.makedirs(CURVE_DIR, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(CURVE_DIR, name), dpi=300)
    plt.close()
    print("saved", name)


# ---------- load models + test predictions ----------
thr = json.load(open(os.path.join(OUTPUT_DIR, "thresholds.json")))
M = {s: {bk: tf.keras.models.load_model(os.path.join(FINAL_DIR, f"{s}_{bk}.keras"), compile=False)
         for bk in BACKBONES} for s in STAGES}
Xte, yte = load_split(os.path.join(DATASET_DIR, "Testing"))

p1 = ensemble_probs(M["stage1"], Xte)[:, 1]          # P(tumor)
p2 = ensemble_probs(M["stage2"], Xte)[:, 1]          # P(malignant)
p3 = ensemble_probs(M["stage3"], Xte)                # meningioma / pituitary
pred = hier_combine(p1, p2, p3, thr["tumor"], thr["malignant"])

# soft 4-class probabilities from the hierarchy (ids: 0 MEN, 1 PIT, 2 GLIO, 3 NOTUMOR)
P = np.stack([p1 * (1 - p2) * p3[:, 0], p1 * (1 - p2) * p3[:, 1], p1 * p2, 1 - p1], axis=1)
Y = label_binarize(yte, classes=[0, 1, 2, 3])

# ---------- 1. ROC (4 classes) ----------
plt.figure(figsize=(7, 6))
for i, n in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(Y[:, i], P[:, i])
    plt.plot(fpr, tpr, lw=2, label=f"{n} (AUC = {auc(fpr, tpr):.3f})")
fpr, tpr, _ = roc_curve(Y.ravel(), P.ravel())
plt.plot(fpr, tpr, "k:", lw=2, label=f"Micro-average (AUC = {auc(fpr, tpr):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves (one-vs-rest)\n3-Stage Hierarchical ResNet50 + DenseNet121")
plt.legend(loc="lower right"); save("roc_curves.png")

# ---------- 2. Precision-Recall ----------
plt.figure(figsize=(7, 6))
for i, n in enumerate(CLASSES):
    pr, rc, _ = precision_recall_curve(Y[:, i], P[:, i])
    plt.plot(rc, pr, lw=2, label=f"{n} (AP = {average_precision_score(Y[:, i], P[:, i]):.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.ylim(0.0, 1.02)
plt.title("Precision-Recall Curves"); plt.legend(loc="lower left"); save("pr_curves.png")

# ---------- 3. Per-stage ROC ----------
tm = yte != 3
bm = (yte == 0) | (yte == 1)
plt.figure(figsize=(7, 6))
for name, yy, ss in [("Stage 1: Tumor vs No tumor", (yte != 3).astype(int), p1),
                     ("Stage 2: Benign vs Malignant", (yte[tm] == 2).astype(int), p2[tm]),
                     ("Stage 3: Meningioma vs Pituitary", (yte[bm] == 1).astype(int), p3[bm][:, 1])]:
    fpr, tpr, _ = roc_curve(yy, ss)
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve per Hierarchy Stage"); plt.legend(loc="lower right"); save("stage_roc_curves.png")

# ---------- 4. Confusion matrices ----------
for norm, fmt, fname, title in [(None, "d", "confusion_matrix_counts.png", "Confusion Matrix (counts)"),
                                ("true", ".1%", "confusion_matrix_percent.png", "Confusion Matrix (row-normalised)")]:
    cm = confusion_matrix(yte, pred, normalize=norm)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(title); plt.grid(False)
    save(fname)

# ---------- 5. Per-class metrics ----------
pr_, rc_, f1_, _ = precision_recall_fscore_support(yte, pred)
x = np.arange(4)
plt.figure(figsize=(8, 5))
for k, (v, lab) in enumerate([(pr_, "Precision"), (rc_, "Recall"), (f1_, "F1-score")]):
    plt.bar(x + (k - 1) * 0.26, v, 0.26, label=lab)
plt.xticks(x, CLASSES); plt.ylim(0.7, 1.0); plt.ylabel("Score")
plt.title("Per-class Metrics (test set)"); plt.legend(); save("per_class_metrics.png")

# ---------- 6. Training curves (only if history was recorded) ----------
def load_hist(stage, bk, tags):
    h = []
    for t in tags:
        sf = os.path.join(OUTPUT_DIR, "ckpt", f"{stage}_{bk}_{t}", "state.json")
        if os.path.exists(sf):
            h += json.load(open(sf)).get("history", [])
    return h

for stage in STAGES:
    for bk in BACKBONES:
        for label, tags in [("supervised", ["A_head", "B_finetune"]), ("refine", ["C_semi"])]:
            h = load_hist(stage, bk, tags)
            if not h:
                continue
            ep = np.arange(1, len(h) + 1)
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            for a, (tr, va, ttl) in zip(ax, [("accuracy", "val_accuracy", "Accuracy"),
                                             ("loss", "val_loss", "Loss")]):
                a.plot(ep, [e.get(tr, np.nan) for e in h], lw=2, label="Train")
                a.plot(ep, [e.get(va, np.nan) for e in h], lw=2, label="Validation")
                if label == "supervised" and len(h) > HEAD_EPOCHS:
                    a.axvline(HEAD_EPOCHS + 0.5, color="gray", ls="--", lw=1)
                a.set_xlabel("Epoch"); a.set_ylabel(ttl); a.set_title(f"{stage} {bk} - {ttl}"); a.legend()
            save(f"train_curves_{stage}_{bk}_{label}.png")

print("\nAll figures in:", CURVE_DIR)