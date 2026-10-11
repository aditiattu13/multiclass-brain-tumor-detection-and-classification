# Brain Tumour Detection and Classification
### 3-Stage Hierarchical Semi-Supervised CNN Ensemble (ResNet50 + DenseNet121) with Grad-CAM

This project classifies brain MRI images into four classes: **Meningioma, Pituitary, Glioma, No Tumour**.
Instead of one flat 4-class classifier, it follows the clinical reasoning order
(*is there a tumour? -> is it benign or malignant? -> which benign type?*) using three
binary classifiers, each an ensemble of two CNN backbones. Training uses only **30% labeled data**
plus confident **pseudo-labels** for the remaining 70%. **Grad-CAM** highlights the region
that drove the decision, for display on the result page.

> **Research / decision-support prototype only. Not a medical device and not for clinical diagnosis.**

---

## 1. Results (held-out test set, 400 images per class)

| Metric | Value |
|---|---|
| **Full pipeline accuracy** | **91.75%** |
| Stage 1 (Tumour / No tumour) | 98.00% |
| Stage 2 (Benign / Malignant) | 92.25% |
| Stage 3 (Meningioma / Pituitary) | 96.88% |
| Weighted Precision / Recall / F1 | 91.76% / 91.75% / 91.65% |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Meningioma | 0.8624 | 0.8775 | 0.8699 |
| Pituitary | 0.9444 | 0.9775 | 0.9607 |
| Glioma | 0.9296 | 0.8250 | 0.8742 |
| No tumour | 0.9340 | 0.9900 | 0.9612 |

Confusion matrix (rows = actual, columns = predicted):

| | Meningioma | Pituitary | Glioma | No tumour |
|---|---|---|---|---|
| **Meningioma** | 351 | 20 | 20 | 9 |
| **Pituitary** | 5 | 391 | 4 | 0 |
| **Glioma** | 48 | 3 | 330 | 19 |
| **No tumour** | 3 | 0 | 1 | 396 |

Figures are in [`outputs_v2_supervised/report_curves/`](outputs_v2_supervised/report_curves/):
`roc_curves.png`, `pr_curves.png`, `stage_roc_curves.png`, `confusion_matrix_counts.png`,
`confusion_matrix_percent.png`, `per_class_metrics.png`.

![ROC](outputs_v2_supervised/report_curves/roc_curves.png)
![Confusion matrix](outputs_v2_supervised/report_curves/confusion_matrix_percent.png)

---

## 2. Architecture

### 2.1 Hierarchy

```
                         MRI image
                             |
                  +----------v-----------+
                  | Stage 1: Tumour?     |
                  +----------+-----------+
               no tumour     |      tumour
                  |          |         |
              NOTUMOR        |  +------v--------------+
                             |  | Stage 2: Benign /   |
                             |  |          Malignant  |
                             |  +------+--------+-----+
                             |  malignant       benign
                             |      |              |
                             |   GLIOMA     +------v-----------+
                             |              | Stage 3:         |
                             |              | Meningioma /     |
                             |              | Pituitary        |
                             |              +------+-----+-----+
                             |                MENINGIOMA PITUITARY
```

Decision rule (probabilities are averaged over the ResNet50 and DenseNet121 models of each stage):

```
if P(tumour)    <  0.50           -> NOTUMOR
elif P(malignant) >= glioma_thr   -> GLIOMA
else                              -> argmax(Stage 3)  -> MENINGIOMA | PITUITARY
```

`glioma_thr` is chosen automatically on the validation split (see 3.5) and stored in
`outputs_v2_supervised/thresholds.json`.

| Stage | Question | Trained on | Labels |
|---|---|---|---|
| 1 | Tumour present? | all images | no tumour / tumour |
| 2 | Benign or malignant? | tumour images only | benign (meningioma + pituitary) / malignant (glioma) |
| 3 | Which benign tumour? | benign images only | meningioma / pituitary |

### 2.2 Model (6 networks in total)

Each stage has two networks, one per backbone:

```
Input 224x224x3
  -> ImageNet-pretrained backbone (ResNet50 or DenseNet121, include_top=False)
  -> GlobalAveragePooling2D
  -> Dropout(0.4)
  -> Dense(2)  "logits"      (linear, used by Grad-CAM)
  -> Softmax   "probs"
```

The models are *flat* (the backbone layers belong directly to the model, not a nested sub-model),
which is what makes Grad-CAM straightforward. The ensemble prediction of a stage is the mean of the
two softmax outputs. Using two different architectures reduces the variance of any single network.

### 2.3 Preprocessing

1. Read as grayscale, resize to 224x224
2. CLAHE contrast enhancement (clip limit 2.0, 8x8 tiles)
3. Gaussian blur (3x3) for light denoising
4. Replicate the single channel to 3 channels
5. Backbone-specific normalisation: ResNet50 uses caffe-style mean subtraction, DenseNet121 uses
   torch-style scaling (mean/std). The same function is used for training, evaluation and inference.

---

## 3. Training approach

### 3.1 Data split (per stage)

The 2D training pool of each stage is split deterministically (seed 42):

```
Training pool
  |- 15%  real-labeled VALIDATION   (checkpoint selection, threshold tuning; never pseudo-labeled)
  |- 85%  remainder
        |- 30%  LABELED
        |- 70%  UNLABELED  (labels hidden; used only through pseudo-labels)
```

The test folder is never used for any selection or tuning.
Dataset: balanced, 1400 images per class for training and 400 per class for testing,
organised as `Dataset/{Training,Testing}/{notumor, BENIGN/meningioma, BENIGN/pituitary, MALIGNANT/glioma}`.

### 3.2 Supervised stage (`train_supervised.py`) - 30% labeled data only

Two phases per network:

| Phase | Epochs | LR | What is trained |
|---|---|---|---|
| A: head | 3 | 1e-3 | only the new classification layer, backbone frozen |
| B: fine-tune | 12 | 3e-5 | backbone from block `conv4_` upward + head. **BatchNorm layers stay frozen** |

Other details: Adam with gradient clipping (clipnorm 1.0); sparse categorical cross-entropy;
data augmentation (horizontal flip, small rotation, 10% zoom, 15% contrast);
class-balanced sample weights, with an extra x1.3 weight on glioma in Stage 2.

### 3.3 Semi-supervised refinement (`semi_supervised_refine.py`)

For each stage:

1. Predict the 70% unlabeled images with the **ensemble** of the two supervised models.
2. Keep only predictions with **confidence >= 0.90** as pseudo-labels.
   (The script prints how accurate these pseudo-labels are against the hidden true labels,
   for monitoring only; the hidden labels are never used for training.)
3. Fine-tune both networks on **labeled + pseudo-labeled** data (6 epochs, LR 2e-5).
4. Validate on the **real-labeled** validation split.
5. Keep the refined models for that stage only if their ensemble validation accuracy is
   greater than or equal to the supervised ensemble; otherwise keep the supervised models.

### 3.4 Checkpointing and resume

After **every epoch** the full model (including optimizer state) is saved atomically to `last.keras`,
the best validation model to `best.keras`, and progress to `state.json`.
If training is interrupted, run the same command again and it resumes from the last completed epoch;
finished phases are skipped.

### 3.5 Glioma-focused threshold

Glioma is the hardest class (it is visually close to meningioma). The Stage 2 decision threshold is
picked automatically on the validation split: the threshold with the best balanced accuracy among those
that keep glioma recall >= 92% (falls back to the best balanced accuracy if none reach it).
It is stored in `thresholds.json` and used at test and inference time.

---

## 4. Explainability: Grad-CAM

For each backbone, gradients of the class score (taken from the **pre-softmax logits**, so confident
predictions do not saturate) are computed with respect to the last convolutional feature map
(`conv5_block3_out` for ResNet50, `relu` for DenseNet121). The two heat-maps are averaged.

`HierarchicalPredictor.predict(image_path)` returns:

| Key | Content |
|---|---|
| `label` | NOTUMOR / MENINGIOMA / PITUITARY / GLIOMA |
| `confidence` | decision confidence (0-1) |
| `original` | preprocessed MRI slice (base64 PNG) |
| `overlay` | **affected area**: Stage 1 "tumour" Grad-CAM heat-map with a bounding box (base64 PNG). `None` for "no tumour" |
| `stage_overlay` | Grad-CAM for the evidence behind the final tumour type (Stage 2 or 3) |

Use `overlay` on the result page to highlight the affected region.

---

## 5. Repository layout and how to run

```
train_supervised.py          Stage 1-3 supervised training on the 30% labeled split
semi_supervised_refine.py    Pseudo-labelling, refinement, test evaluation, Grad-CAM + HierarchicalPredictor
make_report_curves.py        ROC / PR / confusion-matrix / per-class figures for the report
outputs_v2_supervised/
    deploy_models/           6 trained models (.keras, stored with Git LFS)
    thresholds.json          tumour / glioma thresholds
    report_curves/           result figures
    full_pipeline_semisupervised_report.txt
```

### Use the trained models (no training needed)

```bash
git lfs install                      # once per computer, BEFORE cloning
git clone <repo-url>
cd <repo>
pip install tensorflow opencv-python scikit-learn matplotlib seaborn
```

```python
from semi_supervised_refine import HierarchicalPredictor

predictor = HierarchicalPredictor(model_dir="outputs_v2_supervised/deploy_models",
                                  thr_file="outputs_v2_supervised/thresholds.json")
result = predictor.predict("path/to/mri.jpg")
print(result["label"], result["confidence"])
```

Create the predictor once when the backend starts (loading six models takes a while); reuse it for every request.
Make sure the model files are real (30 MB / 95 MB), not tiny LFS pointer files. If they are tiny, run `git lfs pull`.

### Retrain from scratch (needs the dataset; many hours on CPU)

```bash
python train_supervised.py
python semi_supervised_refine.py
python make_report_curves.py
```

Edit `DATASET_DIR` and `OUTPUT_DIR` at the top of the scripts if your paths differ.
Training uses seed 42, but results can vary slightly between runs and machines.

---

## 6. Limitations

- **Glioma recall is 82.5%.** Most errors are glioma <-> meningioma (48 gliomas predicted as meningioma,
  20 meningiomas as glioma), which is a known hard pair.
- **28 tumours (19 glioma, 9 meningioma) were called "no tumour"** by Stage 1. For any real use, this
  type of miss would be unacceptable.
- The hierarchy propagates errors: a Stage 1 or Stage 2 mistake cannot be corrected by later stages.
- Evaluated on a single dataset, 2D slices only; no external validation, no patient-level split guarantee.
  Public MRI datasets can contain label noise and duplicate scans.
- Grad-CAM shows where the model looked, not a clinical proof of the lesion boundary.

## 7. Possible improvements

- Fine-tune deeper (`FINETUNE_FROM = "conv3_"`), more epochs, or higher input resolution
- Tune the Stage 1 tumour threshold on validation to reduce missed tumours
- Test-time augmentation and a stronger ensemble
- Review misclassified glioma/meningioma images and their Grad-CAM for label noise
- External validation on an independent dataset

## 8. Disclaimer

This software is for research and education. It must not be used to make medical decisions.
