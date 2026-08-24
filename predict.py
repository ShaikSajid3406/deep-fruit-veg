"""
Command-Line Interface (CLI) for single image classification.
Usage: python predict.py path/to/image.jpg [--model models/fruit_veg_model.pth]
"""

import argparse
import json
import os
import sys

# Ensure project root directory is in Python path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model import load_model, predict
from src.utils import CLASS_NAMES, get_device


def main():
    parser = argparse.ArgumentParser(description="Classify a fruit or vegetable image using MobileNetV2")
    parser.add_argument("image", type=str, help="Path to input image file (.jpg, .png, etc.)")
    parser.add_argument("--model", type=str, default="models/fruit_veg_model.pth", help="Path to model weights checkpoint (.pth)")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top candidates to display")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")

    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"❌ Error: Image file '{args.image}' not found.", file=sys.stderr)
        sys.exit(1)

    device = get_device()
    weights_path = args.model if os.path.exists(args.model) else None

    # Load Model
    model = load_model(weights_path=weights_path, num_classes=len(CLASS_NAMES), device=device)

    # Predict
    result = predict(model=model, image_input=args.image, class_names=CLASS_NAMES, top_k=args.top_k, device=device)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("\n" + "=" * 50)
        print("  🍏 DEEP FRUIT VEG - PREDICTION RESULT  ")
        print("=" * 50)
        print(f"🎯 Predicted Class : {result['predicted_class'].upper()}")
        print(f"📊 Confidence Score : {result['confidence_percentage']}%")
        print("-" * 50)
        print("🏆 Top Candidates:")
        for rank, cand in enumerate(result["top_predictions"], 1):
            bar = "█" * int(cand["confidence"] // 5)
            print(f"  {rank}. {cand['class']:<15} {cand['confidence']:>5.1f}%  {bar}")
        print("-" * 50)
        nutr = result.get("nutrition", {})
        print("🥗 Nutritional Facts:")
        print(f"  • Category : {nutr.get('type', 'Produce')}")
        print(f"  • Calories : {nutr.get('calories', 'N/A')}")
        print(f"  • Vitamins : {nutr.get('vitamins', 'N/A')}")
        print(f"  • Benefits : {nutr.get('benefits', 'N/A')}")
        print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
