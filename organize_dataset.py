import os
import shutil

# ==========================================
# ORIGINAL DATASET PATH
# ==========================================

source_dataset = r"C:\tumourdataset"

# ==========================================
# NEW DATASET PATH
# ==========================================

target_dataset = r"D:\Modified_Dataset"

# ==========================================
# CREATE NEW FOLDERS
# ==========================================

folders = [
    "Train/BENIGN",
    "Train/MALIGNANT",
    "Train/NORMAL",
    "Test/BENIGN",
    "Test/MALIGNANT",
    "Test/NORMAL"
]

for folder in folders:
    os.makedirs(os.path.join(target_dataset, folder), exist_ok=True)

# ==========================================
# CLASS MAPPING
# ==========================================

mapping = {
    "glioma_tumor": "MALIGNANT",
    "meningioma_tumor": "BENIGN",
    "pituitary_tumor": "BENIGN",
    "no_tumor": "NORMAL"
}

# ==========================================
# FUNCTION TO COPY IMAGES
# ==========================================

def copy_images(dataset_type):

    source_path = os.path.join(source_dataset, dataset_type)

    for old_class, new_class in mapping.items():

        old_folder = os.path.join(source_path, old_class)

        new_folder = os.path.join(
            target_dataset,
            dataset_type.replace("Training", "Train").replace("Testing", "Test"),
            new_class
        )

        # Copy all images
        for image in os.listdir(old_folder):

            source_image = os.path.join(old_folder, image)
            target_image = os.path.join(new_folder, image)

            shutil.copy(source_image, target_image)

        print(f"Copied {old_class} -> {new_class}")

# ==========================================
# RUN FOR TRAINING AND TESTING
# ==========================================

copy_images("Training")
copy_images("Testing")

print("\nDataset organization completed successfully!")