import os
import cv2
import numpy as np
import tensorflow as tf

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/hybrid_semi_supervised_final.keras"
IMG_SIZE = 160

CLASS_NAMES = [
    "GLIOMA",
    "MENINGIOMA",
    "PITUITARY",
    "NORMAL"
]


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    safe_mode=False
)

print("✓ Model loaded successfully")
print("Input shape :", model.input_shape)
print("Output shape:", model.output_shape)


# ============================================================
# PREPROCESS IMAGE
# ============================================================

def preprocess_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            "Could not read the image."
        )

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = image.astype(
        np.float32
    ) / 255.0

    image = np.expand_dims(
        image,
        axis=0
    )

    return image


# ============================================================
# PREDICTION
# ============================================================

def predict_image(image_path):

    image = preprocess_image(
        image_path
    )

    predictions = model.predict(
        image,
        verbose=0
    )

    probabilities = predictions[0]

    predicted_index = np.argmax(
        probabilities
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = (
        probabilities[predicted_index]
        * 100
    )


    # ========================================================
    # DISPLAY RESULT
    # ========================================================

    print()
    print("=" * 60)
    print("             BRAIN MRI PREDICTION")
    print("=" * 60)

    print()
    print(
        f"Prediction : {predicted_class}"
    )

    print(
        f"Confidence : {confidence:.2f}%"
    )

    print()
    print("Class probabilities:")
    print("-" * 60)

    for i, class_name in enumerate(
        CLASS_NAMES
    ):

        probability = (
            float(probabilities[i])
            * 100
        )

        print(
            f"{class_name:<12} : "
            f"{probability:.2f}%"
        )

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print()
    print("Enter the path of the MRI image.")
    print()

    image_path = input(
        "Image path: "
    ).strip()

    image_path = image_path.strip(
        '"'
    )

    try:

        predict_image(
            image_path
        )

    except Exception as e:

        print()
        print("ERROR:")
        print(e)