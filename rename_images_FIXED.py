import os
import re

# ==========================================
# DATASET PATH
# ==========================================

dataset_path = r"D:\Modified_Dataset"

# ==========================================
# FOLDERS TO RENAME
# ==========================================

folders = [
    "Train/BENIGN",
    "Train/MALIGNANT",
    "Train/NORMAL",
    "Test/BENIGN",
    "Test/MALIGNANT",
    "Test/NORMAL"
]

# ==========================================
# RENAME IMAGES (Two-Pass Method)
# Pass 1: Rename to temp names (avoid collision)
# Pass 2: Rename temp to final names
# ==========================================

for folder in folders:
    folder_path = os.path.join(dataset_path, folder)
    
    if not os.path.isdir(folder_path):
        print(f"Warning: Folder not found: {folder_path}")
        continue

    images = os.listdir(folder_path)
    
    # Filter only image files
    images = [img for img in images if img.lower().endswith(('.jpg', '.jpeg', '.png', '.gif'))]
    
    # Sort numerically (not alphabetically)
    # Extract numbers from filename, sort by that number
    images.sort(key=lambda x: int(re.search(r'\d+', x).group()) if re.search(r'\d+', x) else 0)

    print(f"\nRenaming {len(images)} images in: {folder}")

    # ========== PASS 1: Rename to temp names ==========
    for index, image in enumerate(images, start=1):
        old_path = os.path.join(folder_path, image)
        extension = os.path.splitext(image)[1]
        temp_path = os.path.join(folder_path, f"temp_{index}{extension}")
        
        if os.path.exists(old_path):
            os.rename(old_path, temp_path)

    # ========== PASS 2: Rename temp to final names ==========
    temp_images = os.listdir(folder_path)
    temp_images = [img for img in temp_images if img.startswith("temp_")]
    temp_images.sort(key=lambda x: int(re.search(r'\d+', x).group()))

    for index, image in enumerate(temp_images, start=1):
        old_path = os.path.join(folder_path, image)
        extension = os.path.splitext(image)[1]
        new_path = os.path.join(folder_path, f"{index}{extension}")
        
        if os.path.exists(old_path):
            os.rename(old_path, new_path)

    print(f"✓ Completed: {len(temp_images)} images renamed")

print("\n✓ All images renamed successfully!")
print("\nTo verify: Check your Modified_Dataset folders and count images before/after.")