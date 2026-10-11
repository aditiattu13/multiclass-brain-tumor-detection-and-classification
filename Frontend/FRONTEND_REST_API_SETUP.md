# NeuroScan AI — HTML/CSS frontend + Flask REST API

This adds a separate HTML/CSS/JavaScript frontend and Flask REST API to the existing project. It does **not** replace your Streamlit `app.py`, retrain the model, or include the large model/dataset in this package.

## Files

- `api_server.py` — Flask backend and REST endpoints
- `frontend/index.html` — dashboard structure
- `frontend/style.css` — responsive professional styling
- `frontend/script.js` — image preview and REST API calls
- `requirements_frontend.txt` — Flask dependency

## Copy into the existing project

Copy `api_server.py`, `requirements_frontend.txt`, and the `frontend` folder into:

`D:\multiclass-brain-tumor-detection-and-classification`

Do not delete or replace your existing `app.py`, `config.py`, `models`, or `Dataset`.

The backend expects your saved model at:

`models\hybrid_semi_supervised_v3_aug_best.keras`

It checks a few alternate model filenames too. The existing `config.py` must define `CLASS_NAMES` and `IMG_SIZE`, which it already does in this project.

## Install Flask

Open PowerShell in the project folder and run:

```powershell
python -m pip install -r requirements_frontend.txt
```

TensorFlow, NumPy, OpenCV, and Pillow are also needed by the model code. You already have TensorFlow and Streamlit installed; verify OpenCV and Pillow if the backend reports an import error:

```powershell
python -m pip show opencv-python pillow
```

## Start the HTML frontend + API backend

Run:

```powershell
python api_server.py
```

Open this URL in your browser:

`http://127.0.0.1:5000`

Do not open `frontend/index.html` directly as a file. It must be served by Flask so browser requests reach the REST API on the same origin.

## REST API endpoints

### `GET /api/health`

Returns service status, configured classes, image size, and whether a model file is present.

### `POST /api/predict`

Send `multipart/form-data` with the field name `image` containing a JPG, JPEG, or PNG image. Maximum upload size is 10 MB.

Example response:

```json
{
  "prediction": "glioma",
  "confidence": 94.21,
  "probabilities": [
    {"class": "glioma", "probability": 94.21},
    {"class": "meningioma", "probability": 2.35},
    {"class": "pituitary", "probability": 1.14},
    {"class": "notumor", "probability": 2.3}
  ],
  "filename": "scan.jpg",
  "model_file": "models/hybrid_semi_supervised_v3_aug_best.keras",
  "note": "Research prototype only; not a medical diagnosis."
}
```

Scores above are illustrative only, not actual project results.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'flask'`**: run the pip install command above.
- **Model not found**: check that the `.keras` file is inside the root project's `models` folder.
- **Model loading error**: copy the full terminal traceback. Do not retrain or rename the model. The saved model may require compatible TensorFlow/Keras versions or custom-object handling.
- **Blank or unavailable page**: make sure `python api_server.py` is still running and open `http://127.0.0.1:5000`.
- **Prediction differs from earlier results**: this endpoint follows the project's existing `predict.py` preprocessing (RGB, resize to `IMG_SIZE`, divide by 255). The model's actual training preprocessing should be verified before interpreting results.

This is an academic research prototype and must not be used for clinical decisions.
