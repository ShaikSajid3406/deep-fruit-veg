"""
Model training pipeline with validation, learning rate scheduling, and checkpointing.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

# Ensure project root directory is in Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from src.dataset import get_dataloaders
from src.model import FruitVegClassifier
from src.utils import get_device


def train_model(data_dir: str,
                epochs: int = 15,
                batch_size: int = 32,
                learning_rate: float = 0.001,
                output_model_path: str = "models/fruit_veg_model.pth",
                freeze_backbone: bool = False,
                save_plots: bool = True) -> Dict:
    """
    Trains the MobileNetV2 classifier on the given dataset and saves the best model weights.
    """
    device = get_device()
    print(f"🚀 Training on device: {device}")

    # Create output directories
    os.makedirs(os.path.dirname(output_model_path) or ".", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # 1. Load Data
    dataloaders, dataset_sizes, class_names = get_dataloaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=0
    )

    if "train" not in dataloaders:
        raise ValueError(f"No 'train' directory found in {data_dir}. Expected {data_dir}/train/<class_folders>/")

    num_classes = len(class_names)
    print(f"📦 Detected {num_classes} classes: {', '.join(class_names[:5])}{'...' if num_classes > 5 else ''}")
    print(f"📊 Dataset sizes: {dataset_sizes}")

    # 2. Initialize Model, Loss, Optimizer
    model = FruitVegClassifier(num_classes=num_classes, pretrained=True, freeze_features=freeze_backbone)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    # 3. Training Loop
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
        "lr": []
    }

    best_val_acc = 0.0
    best_epoch = 0
    start_time = time.time()

    val_key = "val" if "val" in dataloaders else ("test" if "test" in dataloaders else None)

    for epoch in range(1, epochs + 1):
        print(f"\n--- Epoch {epoch}/{epochs} (lr={scheduler.get_last_lr()[0]:.6f}) ---")

        # Training Phase
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in tqdm(dataloaders["train"], desc=f"Epoch {epoch} [Train]"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data).item()

        epoch_train_loss = running_loss / dataset_sizes["train"]
        epoch_train_acc = (running_corrects / dataset_sizes["train"]) * 100.0
        history["train_loss"].append(round(epoch_train_loss, 4))
        history["train_acc"].append(round(epoch_train_acc, 2))
        history["lr"].append(scheduler.get_last_lr()[0])

        print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}%")

        # Validation Phase
        if val_key:
            model.eval()
            val_loss = 0.0
            val_corrects = 0

            with torch.no_grad():
                for inputs, labels in tqdm(dataloaders[val_key], desc=f"Epoch {epoch} [Val]"):
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    val_loss += loss.item() * inputs.size(0)
                    val_corrects += torch.sum(preds == labels.data).item()

            epoch_val_loss = val_loss / dataset_sizes[val_key]
            epoch_val_acc = (val_corrects / dataset_sizes[val_key]) * 100.0
            history["val_loss"].append(round(epoch_val_loss, 4))
            history["val_acc"].append(round(epoch_val_acc, 2))

            print(f"Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc:.2f}%")

            # Checkpoint Best Model
            if epoch_val_acc > best_val_acc:
                best_val_acc = epoch_val_acc
                best_epoch = epoch
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "class_names": class_names,
                    "val_acc": best_val_acc,
                    "num_classes": num_classes
                }, output_model_path)
                print(f"⭐ Saved new best model checkpoint (Val Acc: {best_val_acc:.2f}%) to {output_model_path}")
        else:
            # If no validation set, save every epoch checkpoint
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": num_classes
            }, output_model_path)

        scheduler.step()

    total_time = time.time() - start_time
    print(f"\n✅ Training completed in {total_time // 60:.0f}m {total_time % 60:.0f}s")
    if val_key:
        print(f"🏆 Best Validation Accuracy: {best_val_acc:.2f}% at Epoch {best_epoch}")

    # 4. Save Summary and Training Curve Plot
    summary = {
        "total_epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "total_time_seconds": round(total_time, 2),
        "num_classes": num_classes,
        "class_names": class_names,
        "history": history
    }

    with open("results/training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if save_plots and history["train_loss"]:
        plot_training_curves(history, "results/training_curves.png")

    return summary


def plot_training_curves(history: Dict, save_path: str = "results/training_curves.png"):
    """Visualizes training and validation loss and accuracy curves."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Curve
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    if history.get("val_loss"):
        ax1.plot(epochs, history["val_loss"], "r--s", label="Val Loss")
    ax1.set_title("Loss over Epochs", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("CrossEntropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    # Accuracy Curve
    ax1_acc = history["train_acc"]
    ax2.plot(epochs, ax1_acc, "b-o", label="Train Accuracy")
    if history.get("val_acc"):
        ax2.plot(epochs, history["val_acc"], "g--s", label="Val Accuracy")
    ax2.set_title("Accuracy over Epochs", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📈 Saved training curve visualization to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Deep Fruit Veg MobileNetV2 Classifier")
    parser.add_argument("--data-dir", type=str, default="data/sample", help="Root directory of dataset with train/val/test splits")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for DataLoaders")
    parser.add_argument("--lr", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--output", type=str, default="models/fruit_veg_model.pth", help="Path to save best weights")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze MobileNetV2 feature extractor layers")

    args = parser.parse_args()
    train_model(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        output_model_path=args.output,
        freeze_backbone=args.freeze_backbone
    )
