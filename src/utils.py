"""
Utility functions, label definitions, and image preprocessing helpers.
"""

import os
from typing import Dict, List, Tuple
from PIL import Image
import torch
from torchvision import transforms

# 36 standard fruit and vegetable classes
CLASS_NAMES: List[str] = [
    "apple", "banana", "beetroot", "bell pepper", "cabbage", "capsicum",
    "carrot", "cauliflower", "chilli pepper", "corn", "cucumber", "eggplant",
    "garlic", "ginger", "grapes", "jalapeno", "kiwi", "lemon",
    "lettuce", "mango", "onion", "orange", "paprika", "pear",
    "peas", "pineapple", "pomegranate", "potato", "radish", "soy beans",
    "spinach", "sweetcorn", "sweetpotato", "tomato", "turnip", "watermelon"
]

# Nutrition & category metadata for rich predictions
NUTRITION_DATA: Dict[str, Dict[str, str]] = {
    "apple": {"type": "Fruit", "calories": "52 kcal / 100g", "vitamins": "Vitamin C, Fiber", "benefits": "Supports heart health & digestion"},
    "banana": {"type": "Fruit", "calories": "89 kcal / 100g", "vitamins": "Potassium, Vitamin B6", "benefits": "Boosts energy & athletic performance"},
    "beetroot": {"type": "Vegetable", "calories": "43 kcal / 100g", "vitamins": "Folate, Nitrates", "benefits": "Lowers blood pressure & improves stamina"},
    "bell pepper": {"type": "Vegetable", "calories": "31 kcal / 100g", "vitamins": "Vitamin C, Vitamin A", "benefits": "Enhances immunity & eye health"},
    "cabbage": {"type": "Vegetable", "calories": "25 kcal / 100g", "vitamins": "Vitamin K, Vitamin C", "benefits": "Anti-inflammatory & gut health"},
    "capsicum": {"type": "Vegetable", "calories": "26 kcal / 100g", "vitamins": "Vitamin C, B6", "benefits": "Metabolism booster & antioxidant"},
    "carrot": {"type": "Vegetable", "calories": "41 kcal / 100g", "vitamins": "Beta-Carotene, Vitamin A", "benefits": "Promotes excellent eyesight"},
    "cauliflower": {"type": "Vegetable", "calories": "25 kcal / 100g", "vitamins": "Choline, Vitamin C", "benefits": "Brain development & cellular repair"},
    "chilli pepper": {"type": "Vegetable", "calories": "40 kcal / 100g", "vitamins": "Capsaicin, Vitamin C", "benefits": "Metabolic stimulation & pain relief"},
    "corn": {"type": "Vegetable", "calories": "86 kcal / 100g", "vitamins": "Lutein, Zeaxanthin", "benefits": "Protects macular vision"},
    "cucumber": {"type": "Vegetable", "calories": "15 kcal / 100g", "vitamins": "Hydration (96% water), Vitamin K", "benefits": "Super hydrating & cooling"},
    "eggplant": {"type": "Vegetable", "calories": "25 kcal / 100g", "vitamins": "Nasunin, Fiber", "benefits": "Antioxidant brain cell protection"},
    "garlic": {"type": "Vegetable", "calories": "149 kcal / 100g", "vitamins": "Allicin, Manganese", "benefits": "Potent antimicrobial & immune defence"},
    "ginger": {"type": "Vegetable", "calories": "80 kcal / 100g", "vitamins": "Gingerol", "benefits": "Relieves nausea & reduces inflammation"},
    "grapes": {"type": "Fruit", "calories": "69 kcal / 100g", "vitamins": "Resveratrol, Vitamin K", "benefits": "Cardiovascular and longevity support"},
    "jalapeno": {"type": "Vegetable", "calories": "29 kcal / 100g", "vitamins": "Capsaicin, Vitamin C", "benefits": "Burns fat & reduces congestion"},
    "kiwi": {"type": "Fruit", "calories": "61 kcal / 100g", "vitamins": "High Vitamin C, Actinidin", "benefits": "Assists protein digestion & immunity"},
    "lemon": {"type": "Fruit", "calories": "29 kcal / 100g", "vitamins": "Citric Acid, Vitamin C", "benefits": "Aids kidney stone prevention & detox"},
    "lettuce": {"type": "Vegetable", "calories": "15 kcal / 100g", "vitamins": "Folate, Vitamin A", "benefits": "Lightweight hydration & crisp salads"},
    "mango": {"type": "Fruit", "calories": "60 kcal / 100g", "vitamins": "Mangiferin, Vitamin A", "benefits": "King of fruits; glowing skin & energy"},
    "onion": {"type": "Vegetable", "calories": "40 kcal / 100g", "vitamins": "Quercetin, Sulfur", "benefits": "Cardiovascular protection & antibacterial"},
    "orange": {"type": "Fruit", "calories": "47 kcal / 100g", "vitamins": "Vitamin C, Bioflavonoids", "benefits": "Immune resilience & collagen synthesis"},
    "paprika": {"type": "Vegetable", "calories": "282 kcal / 100g", "vitamins": "Carotenoids, Iron", "benefits": "Improves blood circulation & iron uptake"},
    "pear": {"type": "Fruit", "calories": "57 kcal / 100g", "vitamins": "Pectin, Potassium", "benefits": "Low glycemic fruit for steady energy"},
    "peas": {"type": "Vegetable", "calories": "81 kcal / 100g", "vitamins": "Plant Protein, Fiber", "benefits": "High vegetarian protein source"},
    "pineapple": {"type": "Fruit", "calories": "50 kcal / 100g", "vitamins": "Bromelain, Vitamin C", "benefits": "Digestive enzyme that digests proteins"},
    "pomegranate": {"type": "Fruit", "calories": "83 kcal / 100g", "vitamins": "Punicalagins, Antioxidants", "benefits": "Superior antioxidant potency"},
    "potato": {"type": "Vegetable", "calories": "77 kcal / 100g", "vitamins": "Potassium, Vitamin C", "benefits": "Wholesome complex carbohydrate fuel"},
    "radish": {"type": "Vegetable", "calories": "16 kcal / 100g", "vitamins": "Isothiocyanates", "benefits": "Liver detoxification & sharp crunch"},
    "soy beans": {"type": "Vegetable", "calories": "173 kcal / 100g", "vitamins": "Isoflavones, Complete Protein", "benefits": "High protein & hormone balance"},
    "spinach": {"type": "Vegetable", "calories": "23 kcal / 100g", "vitamins": "Iron, Lutein, Folate", "benefits": "Popeye energy & cellular health"},
    "sweetcorn": {"type": "Vegetable", "calories": "86 kcal / 100g", "vitamins": "B-complex, Fiber", "benefits": "Nourishing prebiotic fiber"},
    "sweetpotato": {"type": "Vegetable", "calories": "86 kcal / 100g", "vitamins": "Beta-Carotene, Potassium", "benefits": "Low GI slow-release energy source"},
    "tomato": {"type": "Fruit/Vegetable", "calories": "18 kcal / 100g", "vitamins": "Lycopene, Potassium", "benefits": "Protects against UV damage & supports heart"},
    "turnip": {"type": "Vegetable", "calories": "28 kcal / 100g", "vitamins": "Glucosinolates, Vitamin C", "benefits": "Root vegetable with gut protection"},
    "watermelon": {"type": "Fruit", "calories": "30 kcal / 100g", "vitamins": "Citrulline, Lycopene", "benefits": "Hydration (92%) & muscle soreness recovery"}
}


def get_device() -> torch.device:
    """Returns available computation device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_inference_transforms(image_size: int = 224) -> transforms.Compose:
    """Standard image transforms for evaluation and inference."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def preprocess_image(image_input, image_size: int = 224) -> torch.Tensor:
    """
    Preprocess PIL Image or image file path into a batch tensor (1, 3, H, W).
    """
    if isinstance(image_input, str):
        image = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
    else:
        raise ValueError("image_input must be a file path string or PIL Image object.")

    transform = get_inference_transforms(image_size)
    tensor = transform(image).unsqueeze(0)
    return tensor
