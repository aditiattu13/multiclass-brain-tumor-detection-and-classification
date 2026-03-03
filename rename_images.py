import os

dataset_dir = r"multiclass-brain-tumor-detection-and-classification/Dataset"

for split in os.listdir(dataset_dir):
    split_path = os.path.join(dataset_dir, split)

    if not os.path.isdir(split_path):
        continue

    for cls in os.listdir(split_path):
        class_path = os.path.join(split_path, cls)

        if not os.path.isdir(class_path):
            continue

        # Get image files only
        images = [img for img in os.listdir(class_path)
                  if img.lower().endswith((".jpg", ".jpeg", ".png"))]

        # STEP 1: Rename all files to temporary names
        for i, img_name in enumerate(images):
            old_path = os.path.join(class_path, img_name)
            temp_path = os.path.join(class_path, f"temp_{i}.jpg")
            os.rename(old_path, temp_path)

        # STEP 2: Rename temp files to final ordered names
        temp_images = [img for img in os.listdir(class_path)
                       if img.startswith("temp_")]

        for index, img_name in enumerate(temp_images, start=1):
            old_path = os.path.join(class_path, img_name)
            new_path = os.path.join(class_path, f"{index}.jpg")
            os.rename(old_path, new_path)

        print(f"Renamed images in {split}/{cls}")

print("All folders renamed successfully ✅")