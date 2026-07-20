import os
import random
from PIL import Image
import matplotlib.pyplot as plt

dataset_dir = "multiclass-brain-tumor-detection-and-classification/Dataset"

plt.figure(figsize=(12, 8))

count = 1

# Loop through Training and Testing
for split in os.listdir(dataset_dir):
    split_path = os.path.join(dataset_dir, split)

    if not os.path.isdir(split_path):
        continue

    # Loop through tumor classes
    for cls in os.listdir(split_path):
        class_path = os.path.join(split_path, cls)

        if not os.path.isdir(class_path):
            continue

        images = [
            img for img in os.listdir(class_path)
            if img.lower().endswith((".jpg", ".png", ".jpeg"))
        ]

        if len(images) == 0:
            continue

        img_name = random.choice(images)
        img_path = os.path.join(class_path, img_name)

        img = Image.open(img_path)

        plt.subplot(3, 3, count)
        plt.imshow(img)
        plt.title(f"{split} - {cls}")
        plt.axis("off")

        count += 1
        if count > 9:
            break
    if count > 9:
        break

plt.tight_layout()
plt.show()