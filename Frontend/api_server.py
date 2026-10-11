import os
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CLASS_NAMES, IMG_SIZE

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

MODEL_CANDIDATES = [
    BASE_DIR / "models" / "hybrid_semi_supervised_v3_aug_best.keras",
    BASE_DIR / "models" / "hybrid_semi_supervised_final.keras",
    BASE_DIR / "models" / "hybrid_4class_final.keras",
    BASE_DIR / "models" / "hybrid_4class" / "final.keras",
    BASE_DIR / "models" / "hybrid_4class_model.h5",
]

MODEL_PATH = next(
    (path for path in MODEL_CANDIDATES if path.is_file()),
    None
)
MODEL_PATH = next((path for path in MODEL_CANDIDATES if path.is_file()), None)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_model = None


def get_model():
    """Load the saved model on the first prediction request, not at server startup."""
    global _model
    if _model is None:
        if MODEL_PATH is None:
            raise FileNotFoundError(
                "No saved model was found in the models folder. "
                "Expected hybrid_semi_supervised_v3_aug_best.keras or another configured model."
            )
        import tensorflow as tf
        _model = tf.keras.models.load_model(str(MODEL_PATH), safe_mode=False)
    return _model


def preprocess_upload(file_storage):
    filename = (file_storage.filename or "").strip()
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Please upload a JPG, JPEG, or PNG image.")

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Image is too large. Maximum upload size is 10 MB.")

    # Validate the image with Pillow, then preprocess like the existing predict.py:
    # RGB -> resize to IMG_SIZE -> float32 / 255 -> batch dimension.
    try:
        from io import BytesIO
        image = Image.open(BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise ValueError("The uploaded file is not a valid image.")

    preview_rgb = np.asarray(image)
    resized_rgb = cv2.resize(preview_rgb, (IMG_SIZE, IMG_SIZE))
    batch = np.expand_dims(resized_rgb.astype(np.float32) / 255.0, axis=0)
    return batch


@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "service": "NeuroScan AI prediction API",
        "model_file_found": MODEL_PATH is not None,
        "model_file": str(MODEL_PATH.relative_to(BASE_DIR)) if MODEL_PATH else None,
        "model_loaded": _model is not None,
        "image_size": IMG_SIZE,
        "classes": CLASS_NAMES,
    })


@app.post("/api/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use form field name 'image'."}), 400

    try:
        batch = preprocess_upload(request.files["image"])
        model = get_model()
        raw = np.asarray(model.predict(batch, verbose=0))[0].astype(float)

        if raw.ndim != 1 or len(raw) != len(CLASS_NAMES):
            return jsonify({
                "error": f"Model returned {len(raw)} outputs, but config.py defines {len(CLASS_NAMES)} classes."
            }), 500
        if not np.all(np.isfinite(raw)):
            return jsonify({"error": "The model returned invalid numeric scores."}), 500

        # This project model uses a softmax classification head. If output values do
        # not resemble probabilities, normalize them with softmax for display.
        total = float(np.sum(raw))
        looks_like_probabilities = (
            np.all(raw >= 0) and np.all(raw <= 1) and np.isclose(total, 1.0, atol=0.05)
        )
        if looks_like_probabilities:
            scores = raw
        else:
            shifted = raw - np.max(raw)
            exp_scores = np.exp(shifted)
            scores = exp_scores / np.sum(exp_scores)

        index = int(np.argmax(scores))
        return jsonify({
            "prediction": CLASS_NAMES[index],
            "confidence": round(float(scores[index]) * 100, 2),
            "probabilities": [
                {"class": name, "probability": round(float(score) * 100, 2)}
                for name, score in zip(CLASS_NAMES, scores)
            ],
            "filename": request.files["image"].filename,
            "model_file": str(MODEL_PATH.relative_to(BASE_DIR)) if MODEL_PATH else None,
            "note": "Research prototype only; not a medical diagnosis.",
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({
            "error": "Prediction failed while loading or running the saved model.",
            "details": str(exc),
        }), 500


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Image is too large. Maximum upload size is 10 MB."}), 413


if __name__ == "__main__":
    print("NeuroScan AI REST API")
    print(f"Project directory: {BASE_DIR}")
    print(f"Model file: {MODEL_PATH if MODEL_PATH else 'NOT FOUND'}")
    print("Open http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
