import os
import cv2
import matplotlib.pyplot as plt

# ==========================================
# DATASET PATH
# ==========================================

dataset_path = r"D:\Modified_Dataset"

# ==========================================
# SELECT DATASET TYPE
# ==========================================

print("\nSelect Dataset Type")
print("1. Train")
print("2. Test")

dataset_choice = input("Enter choice (1/2): ")

if dataset_choice == "1":
    dataset_type = "Train"

elif dataset_choice == "2":
    dataset_type = "Test"

else:
    print("Invalid Choice")
    exit()

# ==========================================
# SELECT CATEGORY
# ==========================================

print("\nSelect Category")
print("1. BENIGN")
print("2. MALIGNANT")
print("3. NORMAL")

category_choice = input("Enter choice (1/2/3): ")

if category_choice == "1":
    category = "BENIGN"

elif category_choice == "2":
    category = "MALIGNANT"

elif category_choice == "3":
    category = "NORMAL"

else:
    print("Invalid Choice")
    exit()

# ==========================================
# CREATE FOLDER PATH
# ==========================================

folder_path = os.path.join(dataset_path, dataset_type, category)

# ==========================================
# CHECK FOLDER EXISTS
# ==========================================

if not os.path.exists(folder_path):
    print("\nFolder not found!")
    print("Current Path:", folder_path)
    exit()

# ==========================================
# LOAD IMAGES
# ==========================================

images = os.listdir(folder_path)

# Display maximum 20 images
num_images = min(20, len(images))

print(f"\nDisplaying {num_images} images from:")
print(f"{dataset_type} -> {category}")

# ==========================================
# DISPLAY IMAGES
# ==========================================

plt.figure(figsize=(15, 10))

for i in range(num_images):

    image_path = os.path.join(folder_path, images[i])

    # Read image
    img = cv2.imread(image_path)

    if img is None:
        continue

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Plot image
    plt.subplot(4, 5, i + 1)
    plt.imshow(img)
    plt.title(category)
    plt.axis("off")

plt.tight_layout()
plt.show()