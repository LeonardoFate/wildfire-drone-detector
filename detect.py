"""
Detección de incendios en fotos de dron (CLI) — PyTorch.

Uso:
    python detect.py foto.jpg
    python detect.py /ruta/carpeta/ --map resultado.html --threshold 0.6
    python detect.py /ruta/carpeta/ --json resultados.json
"""

import re
import json
import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms
import torch.nn as nn

BASE_DIR   = Path(__file__).parent
MODEL_PATH = BASE_DIR / "wildfire_model.pt"
IMG_SIZE   = 224
CLASSES    = ["nowildfire", "wildfire"]
COORD_RE   = re.compile(r"(-?\d+\.?\d*),(-?\d+\.?\d*)")

TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def load_model(device):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {MODEL_PATH}.\n"
            "Ejecuta primero:  python train.py"
        )
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(m.last_channel, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 1),
    )
    m.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    m.to(device).eval()
    return m


def parse_coords(filename: str):
    m = COORD_RE.search(Path(filename).stem)
    if m:
        return {"lon": float(m.group(1)), "lat": float(m.group(2))}
    return None


@torch.no_grad()
def predict_image(model, image_path: Path, device, threshold=0.5):
    img    = Image.open(image_path).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0).to(device)
    logit  = model(tensor).squeeze().item()
    score  = torch.sigmoid(torch.tensor(logit)).item()
    label  = "INCENDIO" if score >= threshold else "sin incendio"
    return {"path": str(image_path), "score": score, "label": label,
            "coords": parse_coords(image_path.name)}


def collect_images(source: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.suffix.lower() in exts)


def build_map(results, output_path):
    try:
        import folium
    except ImportError:
        print("Instala folium:  pip install folium"); return

    points = [r for r in results if r.get("coords")]
    if not points:
        print("Sin coordenadas en los nombres de archivo."); return

    avg_lat = sum(r["coords"]["lat"] for r in points) / len(points)
    avg_lon = sum(r["coords"]["lon"] for r in points) / len(points)
    m = folium.Map(location=[avg_lat, avg_lon], zoom_start=10)

    for r in points:
        lat, lon = r["coords"]["lat"], r["coords"]["lon"]
        fire = r["label"] == "INCENDIO"
        color = "red" if fire else "green"
        folium.CircleMarker(
            [lat, lon], radius=8 if fire else 5,
            color=color, fill=True, fill_color=color,
            fill_opacity=0.85 if fire else 0.5,
            popup=f"<b>{'INCENDIO' if fire else 'OK'}</b><br>{r['score']:.1%}<br>{Path(r['path']).name}",
        ).add_to(m)

    m.save(output_path)
    fires = sum(1 for r in results if r["label"] == "INCENDIO")
    print(f"\nMapa guardado en: {output_path}")
    print(f"  Incendios: {fires}  |  Seguros: {len(results)-fires}")


def print_summary(results, threshold):
    fires = [r for r in results if r["label"] == "INCENDIO"]
    print(f"\n{'═'*60}")
    print(f"  RESULTADOS  (umbral={threshold:.0%})")
    print(f"{'═'*60}")
    print(f"  Total     : {len(results)}")
    print(f"  Incendios : {len(fires)}  ({len(fires)/len(results):.1%})")
    print(f"  Seguros   : {len(results)-len(fires)}")
    print(f"{'═'*60}")
    if fires:
        print("\n  Alertas de INCENDIO:")
        for r in sorted(fires, key=lambda x: -x["score"]):
            c = r["coords"]
            geo = f"  ({c['lat']:.4f}°N, {c['lon']:.4f}°E)" if c else ""
            print(f"    [{r['score']:.1%}] {Path(r['path']).name}{geo}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--map",  type=str, default=None)
    p.add_argument("--json", type=str, default=None)
    args   = p.parse_args()
    source = Path(args.source)

    if not source.exists():
        print(f"Error: '{source}' no existe."); return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cargando modelo ({device})...")
    model  = load_model(device)
    images = collect_images(source)
    if not images:
        print("No se encontraron imágenes."); return

    print(f"Analizando {len(images)} imagen(es)...\n")
    results = []
    for i, img_path in enumerate(images, 1):
        try:
            r = predict_image(model, img_path, device, args.threshold)
            results.append(r)
            icon = "🔥" if r["label"] == "INCENDIO" else "✓"
            print(f"[{i:4d}/{len(images)}] {icon} {r['label']:14s} ({r['score']:.1%})  {img_path.name}")
        except Exception as e:
            print(f"[{i:4d}/{len(images)}] ERROR: {e}")

    print_summary(results, args.threshold)
    if args.map:
        build_map(results, args.map)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"JSON guardado en: {args.json}")


if __name__ == "__main__":
    main()
