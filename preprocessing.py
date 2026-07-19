import cv2
import matplotlib.pyplot as plt

# ==========================================
# READ MRI IMAGE
# ==========================================

img = cv2.imread(r"D:\Modified_Dataset\Train\MALIGNANT\31.jpg")

# ==========================================
# RESIZE IMAGE
# ==========================================

img = cv2.resize(img, (224, 224))

# ==========================================
# CONVERT TO GRAYSCALE
# ==========================================

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ==========================================
# APPLY CLAHE
# ==========================================

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8,8)
)

enhanced = clahe.apply(gray)

# ==========================================
# NOISE REMOVAL
# ==========================================

blur = cv2.GaussianBlur(enhanced, (3,3), 0)

# ==========================================
# DISPLAY IMAGES
# ==========================================

titles = [
    "Original Image",
    "Grayscale Image",
    "CLAHE Enhanced",
    "Noise Removed"
]

images = [
    cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
    gray,
    enhanced,
    blur
]

plt.figure(figsize=(12,8))

for i in range(4):

    plt.subplot(2,2,i+1)

    if i == 0:
        plt.imshow(images[i])

    else:
        plt.imshow(images[i], cmap='gray')

    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()