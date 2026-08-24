"""
Evaluation script: Confusion Matrix, Classification Report, and Top-K Accuracy.
"""

import argparse
import json
import os
import sys
from typing import Dict, List

# Ensure project root directory is in Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import torch
from tqdm import tqdm

from src.dataset import get_dataloaders
from src.model import FruitVegClassifier, load_model
from src.utils import CLASS_NAMES, get_device


def evaluate_model(data_dir: str = "data/sample",
                   model_path: str = "models/fruit_veg_model.pth",
                   batch_size: int = 16,
                   output_dir: str = "results") -> Dict:
    """
    Evaluates the trained model on test data and saves confusion matrix & metrics.
    """
    device = get_device()
    os.makedirs(output_dir, exist_ok=True)

    dataloaders, dataset_sizes, class_names = get_dataloaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=0
    )

    test_key = "test" if "test" in dataloaders else ("val" if "val" in dataloaders else None)
    if not test_key:
        raise ValueError(f"No 'test' or 'val' directory found in {data_dir}")

    num_classes = len(class_names)
    print(f"[INFO] Evaluating on {dataset_sizes[test_key]} test images across {num_classes} classes...")

    # Load Model
    model = load_model(weights_path=model_path, num_classes=num_classes, device=device)
    model.eval()

    all_preds: List[int] = []
    all_labels: List[int] = []
    top3_correct = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in tqdm(dataloaders[test_key], desc="Evaluating"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            # Top-3 Accuracy
            k = min(3, num_classes)
            _, top_k_preds = torch.topk(outputs, k=k, dim=1)
            for i in range(labels.size(0)):
                if labels[i] in top_k_preds[i]:
                    top3_correct += 1

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total_samples += labels.size(0)

    # Metrics
    all_preds_arr = np.array(all_preds)
    all_labels_arr = np.array(all_labels)

    top1_acc = float(np.mean(all_preds_arr == all_labels_arr) * 100.0)
    top3_acc = float((top3_correct / total_samples) * 100.0) if total_samples > 0 else 0.0

    print(f"\n[METRICS] --- Evaluation Results ---")
    print(f"Top-1 Accuracy: {top1_acc:.2f}%")
    print(f"Top-3 Accuracy: {top3_acc:.2f}%")

    # Classification Report
    target_names = [class_names[i] if i < len(class_names) else f"class_{i}" for i in range(num_classes)]
    report_dict = classification_report(all_labels_arr, all_preds_arr, target_names=target_names, output_dict=True, zero_division=0)
    report_str = classification_report(all_labels_arr, all_preds_arr, target_names=target_names, zero_division=0)
    print("\nClassification Report:\n", report_str)

    # Confusion Matrix
    cm = confusion_matrix(all_labels_arr, all_preds_arr)
    plot_confusion_matrix(cm, target_names, os.path.join(output_dir, "confusion_matrix.png"))

    metrics = {
        "top1_accuracy": round(top1_acc, 2),
        "top3_accuracy": round(top3_acc, 2),
        "total_test_samples": total_samples,
        "classification_report": report_dict
    }

    metrics_file = os.path.join(output_dir, "evaluation_metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[SUCCESS] Metrics saved to {metrics_file}")
    return metrics


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], save_path: str):
    """Plots and saves a styled Confusion Matrix heatmap."""
    plt.figure(figsize=(max(8, len(class_names) * 0.8), max(6, len(class_names) * 0.6)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, cbar=True)
    plt.title("Confusion Matrix - Fruit & Vegetable Classification", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Predicted Class", fontweight="bold")
    plt.ylabel("True Class", fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[PLOT] Confusion matrix saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Deep Fruit Veg Classifier")
    parser.add_argument("--data-dir", type=str, default="data/sample", help="Dataset directory containing test/ or val/")
    parser.add_argument("--model", type=str, default="models/fruit_veg_model.pth", help="Trained model path")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=str, default="results")

    args = parser.parse_args()
    evaluate_model(
        data_dir=args.data_dir,
        model_path=args.model,
        batch_size=args.batch_size,
        output_dir=args.output_dir
    )
