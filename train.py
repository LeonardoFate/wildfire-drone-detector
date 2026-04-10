"""
Entrenamiento del modelo de detección de incendios con PyTorch.
Usa MobileNetV2 (torchvision) con transfer learning.

Uso:
    python train.py
    python train.py --epochs 20 --batch_size 32
"""

import argparse
from pathlib import Path

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # tolerar imágenes corruptas/truncadas

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR
MODEL_PATH = BASE_DIR / "wildfire_model.pt"
IMG_SIZE   = 224
CLASSES    = ["nowildfire", "wildfire"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",         type=int,   default=15)
    p.add_argument("--batch_size",     type=int,   default=32)
    p.add_argument("--val_split",      type=float, default=0.2)
    p.add_argument("--learning_rate",  type=float, default=1e-4)
    return p.parse_args()


def build_model(device):
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    # Reemplazar el clasificador por uno binario
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.last_channel, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, 1),
    )
    return model.to(device)


def make_loaders(batch_size, val_split):
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    class WildfireDataset(datasets.ImageFolder):
        def find_classes(self, directory):
            classes = ["nowildfire", "wildfire"]
            class_to_idx = {cls: i for i, cls in enumerate(classes)}
            return classes, class_to_idx

    full = WildfireDataset(str(DATA_DIR), transform=train_tf)
    n_val   = int(len(full) * val_split)
    n_train = len(full) - n_val
    train_ds, val_ds = random_split(full, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))
    val_ds.dataset = WildfireDataset(str(DATA_DIR), transform=val_tf)

    print(f"Clases: {full.class_to_idx}")
    print(f"Train: {n_train}  |  Val: {n_val}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, full.class_to_idx


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in tqdm(loader, desc="  train", leave=False):
        imgs, labels = imgs.to(device), labels.float().to(device)
        optimizer.zero_grad()
        out  = model(imgs).squeeze(1)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(imgs)
        preds = (torch.sigmoid(out) >= 0.5).long()
        correct += (preds == labels.long()).sum().item()
        total   += len(imgs)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in tqdm(loader, desc="  val  ", leave=False):
        imgs, labels = imgs.to(device), labels.float().to(device)
        out  = model(imgs).squeeze(1)
        loss = criterion(out, labels)
        total_loss += loss.item() * len(imgs)
        preds = (torch.sigmoid(out) >= 0.5).long()
        correct += (preds == labels.long()).sum().item()
        total   += len(imgs)
    return total_loss / total, correct / total


@torch.no_grad()
def full_eval(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for imgs, labels in tqdm(loader, desc="  evaluando"):
        imgs = imgs.to(device)
        out  = model(imgs).squeeze(1)
        preds = (torch.sigmoid(out) >= 0.5).long().cpu().tolist()
        all_preds  += preds
        all_labels += labels.tolist()
    print(classification_report(all_labels, all_preds, target_names=CLASSES))
    print("Matriz de confusión:")
    print(confusion_matrix(all_labels, all_preds))


def plot_history(hist):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(hist["train_acc"], label="Train")
    axes[0].plot(hist["val_acc"],   label="Val")
    axes[0].set_title("Accuracy"); axes[0].legend()
    axes[1].plot(hist["train_loss"], label="Train")
    axes[1].plot(hist["val_loss"],   label="Val")
    axes[1].set_title("Loss"); axes[1].legend()
    plt.tight_layout()
    out = BASE_DIR / "training_history.png"
    plt.savefig(out)
    print(f"Gráfica guardada en {out}")


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}  |  Dispositivo: {device}")
    print(f"Épocas: {args.epochs}  |  Batch: {args.batch_size}")

    train_loader, val_loader, _ = make_loaders(args.batch_size, args.val_split)
    model     = build_model(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    print("\n── Fase 1: cabeza de clasificación ──────────────────────")
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc = eval_epoch(model,  val_loader,   criterion, device)
        scheduler.step(vl_loss)
        hist["train_loss"].append(tr_loss); hist["val_loss"].append(vl_loss)
        hist["train_acc"].append(tr_acc);   hist["val_acc"].append(vl_acc)
        print(f"Época {epoch:3d}/{args.epochs}  "
              f"loss={tr_loss:.4f}/{vl_loss:.4f}  "
              f"acc={tr_acc:.3f}/{vl_acc:.3f}")
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  ✓ Mejor modelo guardado (val_acc={vl_acc:.3f})")

    # Fine-tuning: desbloquear todo
    print("\n── Fase 2: fine-tuning completo ─────────────────────────")
    for param in model.parameters():
        param.requires_grad = True
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate / 10)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    for epoch in range(1, 6):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc = eval_epoch(model,  val_loader,   criterion, device)
        scheduler.step(vl_loss)
        print(f"FT {epoch}/5  loss={tr_loss:.4f}/{vl_loss:.4f}  acc={tr_acc:.3f}/{vl_acc:.3f}")
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  ✓ Mejor modelo actualizado (val_acc={vl_acc:.3f})")

    plot_history(hist)
    print(f"\nModelo final en {MODEL_PATH}")

    print("\n── Evaluación final ─────────────────────────────────────")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    full_eval(model, val_loader, device)


if __name__ == "__main__":
    main()
