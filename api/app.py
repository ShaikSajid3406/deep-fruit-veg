"""
Flask REST API for Fruit & Vegetable Image Classification.
"""

import io
import os
import sys

# Ensure project root directory is in Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, jsonify, render_template, request
from PIL import Image

from src.model import load_model, predict
from src.utils import CLASS_NAMES, NUTRITION_DATA, get_device

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max image upload

# Load model at application startup
MODEL_PATH = os.environ.get("MODEL_PATH", "models/fruit_veg_model.pth")
device = get_device()

print(f"[INFO] Initializing Deep Fruit Veg API on {device}...")
model, model_classes = load_model(weights_path=MODEL_PATH if os.path.exists(MODEL_PATH) else None,
                                  device=device)
print(f"[INFO] Model loaded successfully with {len(model_classes)} classes ready for inference!")


@app.route("/", methods=["GET"])
def index():
    """Renders browser UI for image upload and live prediction."""
    return render_template("index.html", classes=CLASS_NAMES, num_classes=len(CLASS_NAMES))


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "model": "MobileNetV2 Transfer Learning",
        "device": str(device),
        "supported_classes_count": len(CLASS_NAMES)
    })


@app.route("/classes", methods=["GET"])
def get_classes():
    """Returns list of supported fruit and vegetable classes with nutrition data."""
    return jsonify({
        "total_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "nutrition_catalog": NUTRITION_DATA
    })


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    """
    Inference endpoint:
    Accepts multipart/form-data with 'file' or 'image' field containing an image file.
    Returns JSON with predicted class, confidence, top-3 candidates, and nutritional info.
    """
    if "file" not in request.files and "image" not in request.files:
        return jsonify({"error": "Missing image file in request. Use form field 'file' or 'image'."}), 400

    file = request.files.get("file") or request.files.get("image")
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Run model prediction
        result = predict(model=model, image_input=image, class_names=model_classes, top_k=3, device=device)

        return jsonify({
            "status": "success",
            "prediction": result["predicted_class"],
            "confidence": f"{result['confidence_percentage']}%",
            "confidence_raw": result["confidence_percentage"],
            "nutrition": result["nutrition"],
            "top_candidates": result["top_predictions"]
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[START] Deep Fruit Veg server starting on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)
