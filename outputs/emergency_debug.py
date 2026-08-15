import numpy as np
import cv2
import os
from config import DATASET_DIR, IMG_SIZE
from utils import preprocess_image, load_stage1_data

print("=" * 70)
print("EMERGENCY ACCURACY DEBUG - FIND THE PROBLEM")
print("=" * 70)

# 1. CHECK DATASET PATH
print("\n1. CHECKING DATASET PATH")
print(f"   DATASET_DIR: {DATASET_DIR}")
print(f"   Exists? {os.path.exists(DATASET_DIR)}")

train_path = os.path.join(DATASET_DIR, "Train")
test_path = os.path.join(DATASET_DIR, "Test")

print(f"   Train folder exists? {os.path.exists(train_path)}")
print(f"   Test folder exists? {os.path.exists(test_path)}")

# 2. CHECK CLASS FOLDERS
print("\n2. CHECKING CLASS FOLDERS")
for split in ["Train", "Test"]:
    split_path = os.path.join(DATASET_DIR, split)
    for class_name in ["NORMAL", "BENIGN", "MALIGNANT"]:
        class_path = os.path.join(split_path, class_name)
        if os.path.exists(class_path):
            num_images = len(os.listdir(class_path))
            print(f"   {split}/{class_name}: {num_images} images ✓")
        else:
            print(f"   {split}/{class_name}: MISSING ❌")

# 3. CHECK IMAGE PREPROCESSING
print("\n3. CHECKING PREPROCESSING")
train_path = os.path.join(DATASET_DIR, "Train", "NORMAL")
if os.path.exists(train_path):
    sample_img = os.path.join(train_path, os.listdir(train_path)[0])
    
    # Raw image
    raw = cv2.imread(sample_img)
    print(f"   Raw image shape: {raw.shape}")
    print(f"   Raw image dtype: {raw.dtype}")
    print(f"   Raw image value range: [{raw.min()}, {raw.max()}]")
    
    # Preprocessed
    processed = preprocess_image(sample_img)
    print(f"\n   Processed image shape: {processed.shape}")
    print(f"   Processed image dtype: {processed.dtype}")
    print(f"   Processed image value range: [{processed.min():.4f}, {processed.max():.4f}]")
    
    # CHECK FOR PROBLEMS
    print("\n   CHECKS:")
    if processed.shape != (IMG_SIZE, IMG_SIZE, 1):
        print(f"   ❌ Wrong shape! Should be ({IMG_SIZE}, {IMG_SIZE}, 1)")
    else:
        print(f"   ✓ Shape correct: ({IMG_SIZE}, {IMG_SIZE}, 1)")
    
    if processed.dtype != np.float32:
        print(f"   ❌ Wrong dtype! Should be float32, got {processed.dtype}")
    else:
        print(f"   ✓ Dtype correct: float32")
    
    if processed.max() > 1.0 or processed.min() < 0.0:
        print(f"   ❌ NOT NORMALIZED! Values should be 0-1, got [{processed.min():.4f}, {processed.max():.4f}]")
    else:
        print(f"   ✓ Normalized correctly: [0.0, 1.0]")
    
    if np.isnan(processed).any():
        print(f"   ❌ NaN values found!")
    else:
        print(f"   ✓ No NaN values")

# 4. CHECK DATA LOADING
print("\n4. CHECKING DATA LOADING")
X_train, y_train = load_stage1_data(DATASET_DIR, "Train")
X_test, y_test = load_stage1_data(DATASET_DIR, "Test")

print(f"   Train images loaded: {len(X_train)}")
print(f"   Test images loaded: {len(X_test)}")
print(f"   NORMAL: {np.sum(y_train == 0)}")
print(f"   TUMOR: {np.sum(y_train == 1)}")

if len(X_train) == 0:
    print("   ❌ NO IMAGES LOADED! Check dataset path!")
else:
    print(f"   ✓ Images loaded successfully")

# 5. CHECK DATA PROPERTIES
print("\n5. CHECKING DATA PROPERTIES")
print(f"   Mean: {X_train.mean():.4f} (should be ~0.5)")
print(f"   Std: {X_train.std():.4f} (should be ~0.2)")
print(f"   Min: {X_train.min():.4f} (should be ~0.0)")
print(f"   Max: {X_train.max():.4f} (should be ~1.0)")

if X_train.max() > 1.1:
    print("   ❌ VALUES NOT NORMALIZED TO 0-1!")
elif X_train.mean() > 0.9 or X_train.mean() < 0.1:
    print("   ⚠️  WARNING: Data distribution unusual")
else:
    print("   ✓ Data distribution looks normal")

print("\n" + "=" * 70)
print("DIAGNOSIS COMPLETE - SEE ABOVE FOR PROBLEMS")
print("=" * 70)