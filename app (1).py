"""
Brain Tumour Detection and Classification using CNN — Web App
================================================================
A polished Streamlit interface implementing the exact flow of Fig 4.1
in the Phase-1 report:

    Upload MRI Image -> Preprocessing -> CNN Feature Extraction
    -> Tumour Detected? -> (No -> Normal) / (Yes -> Benign or Malignant)
    -> Evaluate/Display Result with confidence score -> Scan another image?

HOW TO RUN
----------
1. First train the model using train_model.py (produces outputs/trained_model.h5)
2. Install streamlit:  pip install streamlit --break-system-packages
3. Run:                streamlit run app.py
4. It opens automatically in your browser at http://localhost:8501
"""

import os
import numpy as np
import cv2
import streamlit as st
import matplotlib.pyplot as plt
import tensorflow as tf

# --------------------------------------------------------------------------
# CONFIG (must match train_model.py)
# --------------------------------------------------------------------------
IMG_SIZE = 224   # matches your existing preprocessing.py / train_model.py
CLASS_NAMES = ["BENIGN", "MALIGNANT", "NORMAL"]   # matches your dataset folder names
MODEL_PATH = "outputs/trained_model.h5"

CLASS_INFO = {
    "BENIGN": {
        "color": "#2e7d32",
        "icon": "🟢",
        "label": "Benign",
        "description": "Non-cancerous tumour detected. Benign tumours generally "
                       "grow slowly and do not spread to other parts of the body.",
    },
    "MALIGNANT": {
        "color": "#c62828",
        "icon": "🔴",
        "label": "Malignant",
        "description": "Cancerous tumour detected. Malignant tumours can grow "
                       "aggressively and require prompt medical attention.",
    },
    "NORMAL": {
        "color": "#1565c0",
        "icon": "🔵",
        "label": "Normal",
        "description": "No tumour detected. The scan appears to show normal "
                       "brain tissue.",
    },
}

# --------------------------------------------------------------------------
# PAGE CONFIG + STYLING
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Brain Tumour Detection | CNN",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #4568dc, #b06ab3);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .subtitle {
        text-align: center;
        color: #6c757d;
        font-size: 1.05rem;
        margin-bottom: 1.8rem;
    }
    .result-card {
        padding: 1.4rem 1.6rem;
        border-radius: 14px;
        border: 1px solid rgba(0,0,0,0.08);
        box-shadow: 0 4px 18px rgba(0,0,0,0.06);
        margin-top: 1rem;
    }
    .stage-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        background: #eef1ff;
        color: #4453c4;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.6rem;
    }
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# MODEL LOADING (cached so it only loads once)
# --------------------------------------------------------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return tf.keras.models.load_model(MODEL_PATH)


# --------------------------------------------------------------------------
# PREPROCESSING (identical pipeline to train_model.py)
# --------------------------------------------------------------------------
def preprocess_for_display(img_bgr):
    """Returns each intermediate preprocessing stage for visual display."""
    resized = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    denoised = cv2.GaussianBlur(clahe, (3, 3), 0)
    normalized = denoised.astype("float32") / 255.0
    return {
        "original": cv2.cvtColor(resized, cv2.COLOR_BGR2RGB),
        "grayscale": gray,
        "clahe": clahe,
        "denoised": denoised,
        "model_input": normalized.reshape(1, IMG_SIZE, IMG_SIZE, 1),
    }


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧠 About")
    st.info(
        "This tool uses a Convolutional Neural Network (CNN) trained on MRI "
        "brain scans to detect and classify tumours as **Benign**, "
        "**Malignant**, or **Normal**."
    )
    st.markdown("### 🔬 Pipeline")
    st.markdown(
        "1. Upload MRI scan\n"
        "2. Preprocessing (resize, grayscale, CLAHE, denoise)\n"
        "3. CNN feature extraction\n"
        "4. Tumour detection\n"
        "5. Classification (Benign / Malignant)\n"
        "6. Result + confidence report"
    )
    st.markdown("---")
    st.caption("Dept. of CSE(AI&ML), AJIET, Mangaluru — 2025-26")
    st.caption("⚠️ For academic/demonstration purposes only. Not a substitute "
               "for professional medical diagnosis.")

# --------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------
st.markdown('<p class="main-title">🧠 Brain Tumour Detection & Classification</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">CNN-Based MRI Analysis System</p>', unsafe_allow_html=True)

model = load_model()

if model is None:
    st.warning(
        f"⚠️ No trained model found at `{MODEL_PATH}`. Please run "
        "`python train_model.py` first to train and save the model, then "
        "reload this page."
    )
    st.stop()

# --------------------------------------------------------------------------
# UPLOAD SECTION
# --------------------------------------------------------------------------
col_upload, col_sample = st.columns([2, 1])
with col_upload:
    uploaded_file = st.file_uploader(
        "📤 Upload an MRI Brain Scan",
        type=["jpg", "jpeg", "png"],
        help="Upload a .jpg, .jpeg, or .png MRI image for analysis",
    )

if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    with st.spinner("🔄 Running preprocessing and CNN inference..."):
        stages = preprocess_for_display(img_bgr)
        preds = model.predict(stages["model_input"], verbose=0)[0]

    pred_idx = int(np.argmax(preds))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(preds[pred_idx]) * 100
    info = CLASS_INFO[pred_class]

    st.markdown("---")

    # --- Stage 1: Preprocessing visualization ---
    st.markdown('<span class="stage-badge">STAGE 1 · PREPROCESSING</span>', unsafe_allow_html=True)
    p1, p2, p3, p4 = st.columns(4)
    p1.image(stages["original"], caption="Original", use_container_width=True)
    p2.image(stages["grayscale"], caption="Grayscale", use_container_width=True, clamp=True)
    p3.image(stages["clahe"], caption="CLAHE Enhanced", use_container_width=True, clamp=True)
    p4.image(stages["denoised"], caption="Noise Removed", use_container_width=True, clamp=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Stage 2: Detection + Classification result ---
    st.markdown('<span class="stage-badge">STAGE 2 · DETECTION & CLASSIFICATION</span>', unsafe_allow_html=True)

    result_col, chart_col = st.columns([1.3, 1])

    with result_col:
        st.markdown(
            f"""
            <div class="result-card" style="border-left: 6px solid {info['color']};">
                <h2 style="margin:0; color:{info['color']};">{info['icon']} {info['label']}</h2>
                <p style="font-size:1rem; color:#444; margin-top:0.6rem;">{info['description']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        m1.metric("Confidence Score", f"{confidence:.2f}%")
        m2.metric("Predicted Class", info['label'])

        if pred_class == "NORMAL":
            st.success("✅ No tumour detected in this scan.")
        else:
            st.error(f"⚠️ Tumour detected — classified as **{info['label']}**. "
                     "Please consult a qualified radiologist/oncologist for "
                     "clinical confirmation.")

    with chart_col:
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        colors = [CLASS_INFO[c]["color"] for c in CLASS_NAMES]
        display_labels = [CLASS_INFO[c]["label"] for c in CLASS_NAMES]
        bars = ax.barh(display_labels, preds * 100, color=colors)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Confidence (%)")
        ax.set_title("Class Probability Distribution", fontsize=10)
        for bar, val in zip(bars, preds * 100):
            ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f}%", va="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)

    st.markdown("---")
    if st.button("🔄 Scan Another Image"):
        st.rerun()

else:
    st.markdown(
        """
        <div style="text-align:center; padding: 3rem 1rem; color:#888;">
            <h3>👆 Upload an MRI scan above to begin analysis</h3>
            <p>Supported formats: JPG, JPEG, PNG</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
