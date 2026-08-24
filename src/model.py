"""
PyTorch Deep Learning Model Architecture using Transfer Learning (MobileNetV2).
"""

import os
from typing import Dict, List, Optional, Tuple, Union
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models

from src.utils import CLASS_NAMES, NUTRITION_DATA, get_device, preprocess_image


class FruitVegClassifier(nn.Module):
    """
    MobileNetV2-based transfer learning classifier for fruits and vegetables.
    """

    def __init__(self, num_classes: int = len(CLASS_NAMES), pretrained: bool = True, freeze_features: bool = False):
        super(FruitVegClassifier, self).__init__()
        self.num_classes = num_classes

        # Load MobileNetV2 backbone
        try:
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v2(weights=weights)
        except AttributeError:
            self.backbone = models.mobilenet_v2(pretrained=pretrained)

        # Optionally freeze backbone feature extractor layers
        if freeze_features:
            for param in self.backbone.features.parameters():
                param.requires_grad = False

        # Replace classification head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def load_model(weights_path: Optional[str] = None,
               num_classes: int = len(CLASS_NAMES),
               device: Optional[torch.device] = None) -> FruitVegClassifier:
    """
    Instantiate model and optionally load pre-trained weights file (.pth).
    """
    if device is None:
        device = get_device()

    model = FruitVegClassifier(num_classes=num_classes, pretrained=(weights_path is None))

    if weights_path and os.path.exists(weights_path):
        checkpoint = torch.load(weights_path, map_location=device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded trained weights from: {weights_path}")
    elif weights_path:
        print(f"Warning: Weights path '{weights_path}' not found. Initialized with default weights.")

    model.to(device)
    model.eval()
    return model


def predict(model: FruitVegClassifier,
            image_input: Union[str, Image.Image],
            class_names: List[str] = CLASS_NAMES,
            top_k: int = 3,
            device: Optional[torch.device] = None) -> Dict:
    """
    Run prediction on a single image and return class, confidence, top-k predictions, and nutritional metadata.
    """
    if device is None:
        device = next(model.parameters()).device

    tensor = preprocess_image(image_input).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        top_probs, top_indices = torch.topk(probabilities, k=min(top_k, len(class_names)))

    top_predictions = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        class_name = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        top_predictions.append({
            "class": class_name,
            "confidence": round(prob * 100.0, 2),
            "probability": round(prob, 4)
        })

    best_class = top_predictions[0]["class"]
    best_confidence = top_predictions[0]["confidence"]
    nutrition = NUTRITION_DATA.get(best_class.lower(), {
        "type": "Produce",
        "calories": "N/A",
        "vitamins": "Essential nutrients",
        "benefits": "Promotes healthy diet"
    })

    return {
        "predicted_class": best_class,
        "confidence_percentage": best_confidence,
        "nutrition": nutrition,
        "top_predictions": top_predictions
    }
