
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from flask import Flask, jsonify, request, send_from_directory

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from semi_supervised_refine import (
    HierarchicalPredictor,
    preprocess_gray,
    CLASSES,
)

MODEL_DIR = BASE_DIR / "outputs_v2_supervised" / "deploy_models"
THRESHOLDS_FILE = BASE_DIR / "outputs_v2_supervised" / "thresholds.json"

MODEL_FILES = [
    MODEL_DIR / f"{stage}_{backbone}.keras"
    for stage in ("stage1", "stage2", "stage3")
    for backbone in ("resnet50", "densenet")
]

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="/static",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

_predictor = None


# --------------------------------------------------
# LOAD THE SIX-MODEL HIERARCHICAL PREDICTOR
# --------------------------------------------------
def get_predictor():
    global _predictor

    if _predictor is None:
        missing = [str(p) for p in MODEL_FILES if not p.is_file()]

        if missing:
            raise FileNotFoundError(
                "Missing model files: " + ", ".join(missing)
            )

        if not THRESHOLDS_FILE.is_file():
            raise FileNotFoundError(
                f"Threshold file not found: {THRESHOLDS_FILE}"
            )

        _predictor = HierarchicalPredictor(
            model_dir=str(MODEL_DIR),
            thr_file=str(THRESHOLDS_FILE),
        )

    return _predictor


# --------------------------------------------------
# IMAGE VALIDATION
# Keep the friend's own preprocessing pipeline intact.
# --------------------------------------------------
def validate_upload(file_storage):
    filename = (file_storage.filename or "").strip()

    if not filename:
        raise ValueError("Please select an MRI image.")

    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Please upload a JPG, JPEG, or PNG image.")

    raw = file_storage.read()

    if not raw:
        raise ValueError("The uploaded file is empty.")

    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Image is too large. Maximum size is 10 MB.")

    try:
        from io import BytesIO

        with Image.open(BytesIO(raw)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError):
        raise ValueError("The uploaded file is not a valid image.")

    return raw, filename


# --------------------------------------------------
# ROUTES
# --------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/api/health")
def health():
    files_present = all(p.is_file() for p in MODEL_FILES)
    thresholds_present = THRESHOLDS_FILE.is_file()

    return jsonify({
        "status": "ok",
        "service": "MRIVista hierarchical prediction API",
        "model_file_found": files_present and thresholds_present,
        "model_files": [
            p.name for p in MODEL_FILES if p.is_file()
        ],
        "thresholds_found": thresholds_present,
        "model_loaded": _predictor is not None,
        "classes": CLASSES,
    })


@app.post("/api/predict")
def predict():
    if "image" not in request.files:
        return jsonify({
            "error": "No image file provided. Use form field name 'image'."
        }), 400

    temp_path = None

    try:
        raw, filename = validate_upload(request.files["image"])
        predictor = get_predictor()

        # The wrapper expects an image PATH, not an RGB NumPy batch.
        suffix = Path(filename).suffix.lower()

        with tempfile.NamedTemporaryFile(
            suffix=suffix, delete=False
        ) as temp:
            temp.write(raw)
            temp_path = Path(temp.name)

        # Run the friend's hierarchical predictor and thresholds.
        result = predictor.predict(str(temp_path), as_base64=True)

        label = str(result["label"]).upper()

        if label not in CLASSES:
            raise ValueError(
                f"Unexpected class returned by predictor: {label}"
            )

        # Calculate display scores using the same hierarchical ensembles.
        # Stage 1: index 1 = tumor.
        # Stage 2: index 1 = malignant glioma.
        # Stage 3: index 0 = meningioma, index 1 = pituitary.
        gray = preprocess_gray(str(temp_path))

        if gray is None:
            raise ValueError("Could not preprocess the uploaded MRI image.")

        p_tumor = float(predictor._probs("stage1", gray)[1])
        p_malignant = float(predictor._probs("stage2", gray)[1])
        p_stage3 = np.asarray(
            predictor._probs("stage3", gray), dtype=float
        )

        scores = np.array([
            p_tumor * (1.0 - p_malignant) * float(p_stage3[0]),
            p_tumor * (1.0 - p_malignant) * float(p_stage3[1]),
            p_tumor * p_malignant,
            1.0 - p_tumor,
        ], dtype=float)

        scores = np.clip(scores, 0.0, 1.0)
        total = float(scores.sum())

        if not np.isfinite(total) or total <= 0:
            raise ValueError("The model returned invalid probability scores.")

        scores /= total

        # Keep the wrapper's threshold-based final label.
        # Report that class's hierarchical score as the displayed confidence.
        class_index = CLASSES.index(label)
        confidence = float(scores[class_index]) * 100.0

        return jsonify({
            "prediction": label,
            "original_image": result.get("original"),
            "gradcam_overlay": result.get("overlay"),
            "stage_overlay": result.get("stage_overlay"),
            "confidence": round(confidence, 2),
            "probabilities": [
                {
                    "class": name,
                    "probability": round(float(score) * 100.0, 2),
                }
                for name, score in zip(CLASSES, scores)
            ],
            "filename": filename,
            "model_file": "outputs_v2_supervised/deploy_models",
            "note": (
                "Research prototype only; not a medical diagnosis. "
                "Scores are hierarchical ensemble estimates."
            ),
        })

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    except FileNotFoundError as exc:
        app.logger.exception("Model file unavailable")
        return jsonify({"error": str(exc)}), 503

    except Exception as exc:
        app.logger.exception("Hierarchical prediction failed")
        return jsonify({
            "error": "Prediction failed while loading or running the model.",
            "details": str(exc),
        }), 500

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({
        "error": "Image is too large. Maximum upload size is 10 MB."
    }), 413


if __name__ == "__main__":
    print("MRIVista hierarchical prediction API")
    print(f"Project directory: {BASE_DIR}")
    print(f"Model directory: {MODEL_DIR}")
    print(f"Thresholds: {THRESHOLDS_FILE}")
    print("Open http://127.0.0.1:5000")

    app.run(host="127.0.0.1", port=5000, debug=False)
