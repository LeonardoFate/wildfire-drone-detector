"""
App web Flask para detección de incendios en fotos de dron — PyTorch.

Inicio:  python app.py
Abre:    http://127.0.0.1:5000
"""

import re
import uuid
import io
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torchvision import models, transforms
from flask import Flask, request, jsonify, render_template, send_from_directory

BASE_DIR   = Path(__file__).parent
MODEL_PATH = BASE_DIR / "wildfire_model.pt"
UPLOAD_DIR = BASE_DIR / "uploads"
IMG_SIZE   = 224
COORD_RE   = re.compile(r"(-?\d+\.?\d*),(-?\d+\.?\d*)")

UPLOAD_DIR.mkdir(exist_ok=True)

TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

_model  = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                "Modelo no encontrado. Ejecuta primero: python train.py"
            )
        m = models.mobilenet_v2(weights=None)
        m.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(m.last_channel, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )
        m.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
        m.to(_device).eval()
        _model = m
    return _model


def parse_coords(filename: str):
    mat = COORD_RE.search(Path(filename).stem)
    if mat:
        return {"lon": float(mat.group(1)), "lat": float(mat.group(2))}
    return None


@torch.no_grad()
def predict_bytes(img_bytes: bytes, filename: str, threshold: float = 0.5):
    img    = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0).to(_device)
    logit  = get_model()(tensor).squeeze().item()
    score  = torch.sigmoid(torch.tensor(logit)).item()
    label  = "wildfire" if score >= threshold else "nowildfire"
    return {"filename": filename, "score": round(score, 4),
            "label": label, "coords": parse_coords(filename)}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    threshold = float(request.form.get("threshold", 0.5))
    files = request.files.getlist("images")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "No se enviaron imágenes"}), 400

    try:
        get_model()
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503

    results = []
    for f in files:
        if not f.filename:
            continue
        try:
            img_bytes  = f.read()
            saved_name = uuid.uuid4().hex + Path(f.filename).suffix.lower()
            (UPLOAD_DIR / saved_name).write_bytes(img_bytes)
            result = predict_bytes(img_bytes, f.filename, threshold)
            result["preview_url"] = f"/uploads/{saved_name}"
            results.append(result)
        except Exception as e:
            results.append({"filename": f.filename, "error": str(e)})

    return jsonify(results)


@app.route("/status")
def status():
    return jsonify({"model_ready": MODEL_PATH.exists(),
                    "model_path": str(MODEL_PATH),
                    "device": str(_device)})


if __name__ == "__main__":
    print("=" * 50)
    print("  Detector de incendios — Fotos de dron")
    print(f"  Dispositivo: {_device}")
    if not MODEL_PATH.exists():
        print("  AVISO: sin modelo. Entrena con:  python train.py")
    print("  URL: http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=False, port=5000)
