# Brain Tumour Detection and Classification using CNN — Working Implementation

## Quick Start

1. **Your dataset** should already be laid out like this (matches your
   existing `D:\Modified_Dataset` — no renaming needed):

```
D:\Modified_Dataset\
    Train\
        BENIGN\      img1.jpg, img2.jpg, ...
        MALIGNANT\   img1.jpg, ...
        NORMAL\      img1.jpg, ...
    Test\
        BENIGN\      img1.jpg, ...
        MALIGNANT\   img1.jpg, ...
        NORMAL\      img1.jpg, ...
```

If your path is different, just edit `DATASET_DIR` at the top of
`train_model.py`.

2. **Install dependencies:**
```bash
pip install -r requirements.txt --break-system-packages
```

3. **Run training:**
```bash
python train_model.py
```

4. **Outputs** (land in `outputs/` folder, use these directly in your report):
   - `trained_model.h5` — the saved CNN
   - `confusion_matrix.png`
   - `roc_curve.png`
   - `training_history.png` (accuracy/loss curves)
   - `classification_report.txt` (Accuracy, Precision, Recall, F1)

5. **Launch the web app** (once `trained_model.h5` exists in `outputs/`):
```bash
pip install streamlit --break-system-packages
streamlit run app.py
```
This opens an interactive browser UI where you upload an MRI scan and see
the full pipeline (preprocessing stages, tumour detection, classification,
and a confidence chart) — this is your live project demo for evaluation.

## What the code does (maps directly to your Phase 1 report, Chapter 4)

| Report Stage | Code |
|---|---|
| MRI Image Acquisition | `load_dataset()` |
| Preprocessing (resize, grayscale, CLAHE, Gaussian filter) | `preprocess_image()` |
| CNN Feature Extraction | Conv2D + BatchNorm + MaxPooling layers in `build_cnn_model()` |
| Detection & Classification | Dense + Softmax layers (3-class: Benign/Malignant/Normal) |
| Performance Evaluation | `evaluate()` — Accuracy, Precision, Recall, F1, Confusion Matrix, ROC |

## Notes for your viva / defense

- The model is a **single-stage 3-class classifier** (Normal vs Benign vs
  Malignant all at once) rather than the exact two-stage flowchart shown in
  Fig 4.1 (detect tumour presence, then classify type). This is simpler to
  train and defend, and still satisfies your stated objectives. If you want
  to match the two-stage flow exactly, that would need two separate models
  (a binary tumour/no-tumour detector, then a binary benign/malignant
  classifier on the tumour-positive images) — let me know if you want that
  version instead.
- Training time depends on dataset size; with a few thousand images this
  typically takes 15–40 minutes on a laptop CPU, faster with a GPU.
- If accuracy is low, try increasing `EPOCHS`, or check for class imbalance
  using the per-class image counts printed at the start of training.
