"""
Unit tests for model architecture, dataset transforms, and prediction pipeline.
"""

import os
import unittest
from PIL import Image
import torch

from src.dataset import get_data_transforms
from src.model import FruitVegClassifier, load_model, predict
from src.utils import CLASS_NAMES, NUTRITION_DATA, preprocess_image


class TestFruitVegPipeline(unittest.TestCase):

    def setUp(self):
        self.num_classes = len(CLASS_NAMES)
        self.dummy_image = Image.new("RGB", (224, 224), color=(255, 0, 0))

    def test_class_names_and_nutrition(self):
        """Verify 36 classes are defined and nutrition dictionary covers classes."""
        self.assertEqual(len(CLASS_NAMES), 36)
        self.assertIn("apple", CLASS_NAMES)
        self.assertIn("banana", CLASS_NAMES)
        self.assertIn("tomato", CLASS_NAMES)

        for name in CLASS_NAMES:
            self.assertIn(name.lower(), NUTRITION_DATA, f"Missing nutrition data for class: {name}")

    def test_model_forward_pass(self):
        """Verify model output shape matches (batch_size, num_classes)."""
        model = FruitVegClassifier(num_classes=self.num_classes, pretrained=False)
        dummy_input = torch.randn(2, 3, 224, 224)
        output = model(dummy_input)

        self.assertEqual(output.shape, (2, self.num_classes))

    def test_preprocess_image(self):
        """Verify image preprocessing produces normalized 4D tensor (1, 3, 224, 224)."""
        tensor = preprocess_image(self.dummy_image, image_size=224)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertIsInstance(tensor, torch.Tensor)

    def test_data_transforms(self):
        """Verify transforms dictionary contains train, val, and test keys."""
        transforms_dict = get_data_transforms(image_size=224)
        self.assertIn("train", transforms_dict)
        self.assertIn("val", transforms_dict)
        self.assertIn("test", transforms_dict)

    def test_predict_function(self):
        """Verify predict function returns expected dictionary schema."""
        model = FruitVegClassifier(num_classes=self.num_classes, pretrained=False)
        result = predict(model, self.dummy_image, class_names=CLASS_NAMES, top_k=3)

        self.assertIn("predicted_class", result)
        self.assertIn("confidence_percentage", result)
        self.assertIn("nutrition", result)
        self.assertIn("top_predictions", result)
        self.assertEqual(len(result["top_predictions"]), 3)


if __name__ == "__main__":
    unittest.main()
