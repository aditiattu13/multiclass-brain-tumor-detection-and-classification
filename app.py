import os
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

from config import CLASS_NAMES, IMG_SIZE

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Brain Tumor Classification",
    page_icon="🧠",
    layout="wide"
)

# ============================================================
# MODEL PATH
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "hybrid_4class",
    "final.keras"
)

# If your actual filename is hybrid_4class_final.keras,
# change the path above accordingly.

# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_hybrid_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        safe_mode=False
    )

    return model


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_bytes):

    file_bytes = np.asarray(
        bytearray(image_bytes),
        dtype=np.uint8
    )

    image_bgr = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image_bgr is None:
        raise ValueError(
            "Could not read the uploaded image."
        )

    # Resize
    resized = cv2.resize(
        image_bgr,
        (IMG_SIZE, IMG_SIZE)
    )

    # BGR → RGB
    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    # Normalize
    normalized = (
        rgb.astype("float32") / 255.0
    )

    # Add batch dimension
    model_input = np.expand_dims(
        normalized,
        axis=0
    )

    return rgb, model_input


# ============================================================
# HEADER
# ============================================================

st.title("🧠 Brain Tumor Classification")

st.subheader(
    "ResNet50 + DenseNet121 + Attention Fusion"
)

st.write(
    "Upload an MRI image to classify it into "
    "one of four classes."
)

st.info(
    "Classes: Glioma • Meningioma • Pituitary • Normal"
)

# ============================================================
# LOAD MODEL
# ============================================================

try:

    with st.spinner("Loading trained model..."):

        model = load_hybrid_model()

    st.success("✅ Model loaded successfully!")

except Exception as e:

    st.error("❌ Failed to load the trained model.")

    st.code(
        str(e)
    )

    st.stop()


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)


# ============================================================
# PREDICTION
# ============================================================

if uploaded_file is not None:

    try:

        # Preprocess image
        image_rgb, model_input = preprocess_image(
            uploaded_file.read()
        )

        # Display image
        st.subheader("Uploaded MRI")

        st.image(
            image_rgb,
            caption="MRI Scan",
            use_container_width=True
        )

        # Prediction
        with st.spinner(
            "Analyzing MRI image..."
        ):

            probabilities = model.predict(
                model_input,
                verbose=0
            )[0]

        # Get prediction
        predicted_index = int(
            np.argmax(probabilities)
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index]
        )

        # ====================================================
        # RESULT
        # ====================================================

        st.divider()

        st.subheader("Prediction Result")

        if predicted_class == "NORMAL":

            st.success(
                f"🟢 NORMAL — No tumor detected\n\n"
                f"Confidence: {confidence * 100:.2f}%"
            )

        else:

            st.warning(
                f"🔴 {predicted_class} detected\n\n"
                f"Confidence: {confidence * 100:.2f}%"
            )

        # ====================================================
        # CLASS PROBABILITIES
        # ====================================================

        st.subheader(
            "Class Probabilities"
        )

        for class_name, probability in zip(
            CLASS_NAMES,
            probabilities
        ):

            percentage = (
                float(probability) * 100
            )

            st.write(
                f"**{class_name}**: "
                f"{percentage:.2f}%"
            )

            st.progress(
                float(probability)
            )

        # ====================================================
        # DISCLAIMER
        # ====================================================

        st.divider()

        st.caption(
            "⚠️ This application is for educational and "
            "research purposes only. It is not a medical "
            "diagnostic tool. Results must be reviewed "
            "and confirmed by a qualified medical professional."
        )

    except Exception as e:

        st.error(
            "❌ Error while processing the image."
        )

        st.code(
            str(e)
        )

else:

    st.info(
        "👆 Upload an MRI image above to get a prediction."
    )