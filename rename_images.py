import os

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
# RENAME IMAGES
# ==========================================

for folder in folders:

    folder_path = os.path.join(dataset_path, folder)

    images = os.listdir(folder_path)

    # Sort images
    images.sort()

    print(f"\nRenaming images in: {folder}")

    for index, image in enumerate(images, start=1):

        old_path = os.path.join(folder_path, image)

        # Keep original extension
        extension = os.path.splitext(image)[1]

        # New filename
        new_name = f"{index}{extension}"

        new_path = os.path.join(folder_path, new_name)

        # Rename image
        os.rename(old_path, new_path)

    print("Completed")

print("\nAll images renamed successfully!")