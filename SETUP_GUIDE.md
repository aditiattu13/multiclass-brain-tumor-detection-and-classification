# Brain Tumor Hybrid Model — Setup Guide

Start here. Follow these steps in order.

---

## What you are building

```text
MRI Image
   ├── ResNet50 branch
   └── DenseNet121 branch
            ↓
     Attention Fusion
            ↓
   4-class output: MENINGIOMA | GLIOMA | PITUITARY | NORMAL
```

---

## Step 0 — Open project folder

```powershell
cd C:\multiclass-brain-tumor-detection-and-classification
```

---

## Step 1 — Download the original 4-class dataset

You need the **original** dataset with true tumor-type labels.

### Option A: Kaggle (recommended)

1. Go to: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
2. Download and extract the zip
3. Copy the extracted folder contents into:

```text
C:\multiclass-brain-tumor-detection-and-classification\Dataset\
```

### Expected folder structure (either works)

**Style 1 — with Train/Test split:**
```text
Dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/
```

**Style 2 — flat class folders (auto 80/20 split):**
```text
Dataset/
├── glioma/
├── meningioma/
├── pituitary/
└── notumor/
```

> Do **not** use the old `Modified_Dataset` (BENIGN/MALIGNANT/NORMAL).  
> Meningioma and pituitary were merged there and labels cannot be recovered.

---

## Step 2 — Install dependencies

```powershell
pip install -r requirements.txt
```

---

## Step 3 — Build the 4-class dataset

This creates `Modified_Dataset_4Class/` with correct labels:

```powershell
python dataset_builder_4class.py
```

**Expected output:**
```text
Train / MENINGIOMA  :  xxx images
Train / GLIOMA      :  xxx images
Train / PITUITARY   :  xxx images
Train / NORMAL      :  xxx images
Test  / MENINGIOMA  :  xxx images
...
DATASET READY
```

If you see an error about missing source, go back to Step 1.

---

## Step 4 — Train the hybrid model

```powershell
python train_hybrid_4class.py
```

Training runs in **2 phases**:

| Phase | What happens | Epochs |
|-------|-------------|--------|
| Phase 1 | Frozen ResNet + DenseNet, train fusion head | 50 |
| Phase 2 | Unfreeze top layers, fine-tune | 20 |

**Outputs saved to:**
```text
models/hybrid_4class_model.h5
outputs/hybrid_training_history.png
outputs/hybrid_confusion_matrix.png
outputs/hybrid_classification_report.txt
outputs/sample_images.png
```

Training time: ~3–6 hours on CPU, ~1–2 hours on GPU.

---

## Step 5 — Run the web app

```powershell
streamlit run app.py
```

Upload an MRI image → get prediction for all 4 classes.

---

## Step 6 — Explain a single prediction (optional)

Edit the image path in `explain_predictions.py`, then run:

```powershell
python explain_predictions.py
```

---

## Project file structure

```text
multiclass-brain-tumor-detection-and-classification/
├── config.py                      # Paths and training settings
├── dataset_builder_4class.py      # Step 3 — build dataset
├── semi_supervised_hybrid_model.py # Hybrid architecture
├── train_hybrid_4class.py         # Step 4 — train model
├── utils.py                       # Data loading + plots
├── explain_predictions.py         # Single-image explanation
├── app.py                         # Step 5 — Streamlit UI
├── requirements.txt
├── SETUP_GUIDE.md                 # This file
│
├── Dataset/                       # YOU add raw downloaded data here
├── Modified_Dataset_4Class/       # Auto-created by Step 3
├── models/                        # Saved .h5 model
└── outputs/                       # Plots and reports
```

---

## Config settings you can tune (`config.py`)

```python
BATCH_SIZE = 8          # Lower if you run out of memory
EPOCHS = 50             # Phase 1 epochs
FINE_TUNE_EPOCHS = 20   # Phase 2 epochs
LEARNING_RATE = 1e-3    # Phase 1 learning rate
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Source dataset not found` | Complete Step 1 — put data in `Dataset/` |
| `Dataset is empty` | Run `python dataset_builder_4class.py` first |
| `Trained model not found` in app | Run `python train_hybrid_4class.py` first |
| Out of memory | Set `BATCH_SIZE = 4` in `config.py` |
| Low accuracy | Ensure Step 1 used the original 4-class dataset, not BENIGN/MALIGNANT split |

---

## For viva / report

**Project title:**
> Attention-Based Hybrid Deep Learning Model for Multi-Class Brain Tumor Classification

**Architecture:** ResNet50 + DenseNet121 + Attention Fusion → 4 classes

**Contribution:**
- Hybrid dual-backbone model with attention-based feature fusion
- Direct 4-class clinical classification (not coarse benign/malignant)
- Two-phase transfer learning (frozen → fine-tuned)
- Evaluation with confusion matrix, classification report, and Streamlit demo

**Report actual test accuracy** from `outputs/hybrid_classification_report.txt` — do not claim a fixed number before training.

---

## Quick command summary

```powershell
cd C:\multiclass-brain-tumor-detection-and-classification
pip install -r requirements.txt
python dataset_builder_4class.py
python train_hybrid_4class.py
streamlit run app.py
```
