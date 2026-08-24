# 🍏 Deep Fruit Veg: Automated Fruit and Vegetable Classification

An end-to-end Deep Learning computer vision system for automated classification of 36 fruit and vegetable varieties using **PyTorch**, **Transfer Learning (MobileNetV2)**, a **Flask REST API & Web UI**, and an interactive **Jupyter Training Notebook**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)
![Torchvision](https://img.shields.io/badge/Torchvision-0.15%2B-red.svg)
![Flask](https://img.shields.io/badge/Flask-3.0%2B-black.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Build](https://img.shields.io/badge/Build-Passing-brightgreen.svg)

---

## 🌟 Key Features

- 🧠 **Transfer Learning Backbone**: Fine-tuned **MobileNetV2** pretrained on ImageNet for rapid convergence and lightweight inference.
- 🥗 **36 Produce Classes**: Covers apples, bananas, bell peppers, carrots, cauliflower, chilli peppers, cucumbers, mangoes, potatoes, tomatoes, watermelons, and more.
- ⚡ **Interactive Web Interface**: Drag-and-drop image upload with real-time classification, confidence meter, top-3 candidates, and nutritional insights.
- 🔌 **REST API Endpoint**: `POST /predict` endpoint ready for integration into mobile apps, IoT grocery scales, and edge devices.
- 📊 **Comprehensive ML Evaluation**: Automated generation of Confusion Matrices (Seaborn heatmap), Precision/Recall/F1 Classification Reports, and Loss/Accuracy curves.
- 📓 **Jupyter Training Pipeline**: Step-by-step interactive notebook (`notebooks/training_pipeline.ipynb`) with data exploration, augmentation previews, training loops, and predictions.
- 💻 **CLI Inference Utility**: Instant command-line classification (`python predict.py path/to/image.jpg`).

---

## 🏗️ System Architecture

```
                          +-----------------------------------+
                          |      Input Produce Image          |
                          +-----------------+-----------------+
                                            |
                                            v
                          +-----------------------------------+
                          |   Preprocessing & Normalization   |
                          |      (Resize 224x224, RGB)        |
                          +-----------------+-----------------+
                                            |
                                            v
                          +-----------------------------------+
                          |   MobileNetV2 Feature Extractor   |
                          |     (Pretrained on ImageNet)      |
                          +-----------------+-----------------+
                                            |
                                            v
                          +-----------------------------------+
                          |   Custom Multi-Class Classifier   |
                          |   (Dropout -> Linear -> ReLU)     |
                          +-----------------+-----------------+
                                            |
                         +------------------+------------------+
                         |                                     |
                         v                                     v
              +----------------------+              +----------------------+
              |    Flask Web UI      |              |   CLI Prediction     |
              | (Confidence & Nutri) |              |   (Terminal Output)  |
              +----------------------+              +----------------------+
```

---

## 📦 Supported 36 Classes

`apple`, `banana`, `beetroot`, `bell pepper`, `cabbage`, `capsicum`, `carrot`, `cauliflower`, `chilli pepper`, `corn`, `cucumber`, `eggplant`, `garlic`, `ginger`, `grapes`, `jalapeno`, `kiwi`, `lemon`, `lettuce`, `mango`, `onion`, `orange`, `paprika`, `pear`, `peas`, `pineapple`, `pomegranate`, `potato`, `radish`, `soy beans`, `spinach`, `sweetcorn`, `sweetpotato`, `tomato`, `turnip`, `watermelon`.

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/ShaikSajid3406/deep-fruit-veg.git
cd deep-fruit-veg
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 🎯 Usage

### 1. Launch the Web Application
```bash
python api/app.py
```
Open **[http://localhost:5000](http://localhost:5000)** in your web browser to upload and classify images.

---

### 2. Single Image Prediction via CLI
```bash
# Classify an image
python predict.py data/sample/test/apple/apple_001.jpg

# Output results as JSON
python predict.py data/sample/test/tomato/tomato_001.jpg --json
```

**Example CLI Output:**
```
==================================================
  🍏 DEEP FRUIT VEG - PREDICTION RESULT  
==================================================
🎯 Predicted Class  : APPLE
📊 Confidence Score : 98.4%
--------------------------------------------------
🏆 Top Candidates:
  1. apple            98.4%  ███████████████████
  2. tomato            1.2%  
  3. orange            0.4%  
--------------------------------------------------
🥗 Nutritional Facts:
  • Category : Fruit
  • Calories : 52 kcal / 100g
  • Vitamins : Vitamin C, Fiber
  • Benefits : Supports heart health & digestion
==================================================
```

---

### 3. Model Training
Train the model on the sample dataset or your custom dataset:
```bash
python src/train.py --data-dir data/sample --epochs 10 --batch-size 16 --lr 0.001
```

*Trained weights are automatically saved to `models/fruit_veg_model.pth` and training curves to `results/training_curves.png`.*

---

### 4. Model Evaluation
Compute accuracy, generate classification reports, and plot the confusion matrix:
```bash
python src/evaluate.py --data-dir data/sample --model models/fruit_veg_model.pth
```

*Confusion matrix is saved to `results/confusion_matrix.png` and metrics to `results/evaluation_metrics.json`.*

---

## 🌐 REST API Reference

### `POST /predict`
Submit an image for classification.

**Request:**
```bash
curl -X POST -F "file=@path/to/image.jpg" http://localhost:5000/predict
```

**Response (JSON):**
```json
{
  "status": "success",
  "prediction": "banana",
  "confidence": "97.8%",
  "confidence_raw": 97.8,
  "nutrition": {
    "type": "Fruit",
    "calories": "89 kcal / 100g",
    "vitamins": "Potassium, Vitamin B6",
    "benefits": "Boosts energy & athletic performance"
  },
  "top_candidates": [
    { "class": "banana", "confidence": 97.8, "probability": 0.978 },
    { "class": "lemon", "confidence": 1.5, "probability": 0.015 },
    { "class": "mango", "confidence": 0.7, "probability": 0.007 }
  ]
}
```

### `GET /classes`
Returns the complete list of 36 supported classes and nutritional metadata catalog.

### `GET /health`
Returns service status and active hardware acceleration device (CUDA/MPS/CPU).

---

## 📂 Project Structure

```
deep-fruit-veg/
├── .github/
│   └── workflows/
│       └── python-app.yml           # GitHub Actions CI workflow
├── api/
│   ├── app.py                       # Flask REST API server
│   └── templates/
│       └── index.html               # Modern drag-and-drop web UI
├── data/
│   └── sample/                      # Sample dataset for testing & demo
│       ├── train/
│       └── test/
├── models/                          # Saved PyTorch model checkpoints (.pth)
├── notebooks/
│   └── training_pipeline.ipynb      # Complete Jupyter training notebook
├── results/                         # Evaluation curves & confusion matrix
├── src/
│   ├── dataset.py                   # Data augmentation & DataLoaders
│   ├── evaluate.py                  # Evaluation & confusion matrix generator
│   ├── model.py                     # MobileNetV2 architecture & inference
│   ├── train.py                     # Training loop with scheduler & checkpoints
│   └── utils.py                     # Class labels & nutrition metadata
├── tests/
│   └── test_model.py                # Unit test suite
├── predict.py                       # CLI inference script
├── requirements.txt                 # Dependencies
├── setup.py                         # Package setup
├── LICENSE                          # MIT License
└── README.md
```

---

## 🧪 Running Unit Tests

```bash
pytest tests/
```

---

## 📤 Push to GitHub

To publish this project to your GitHub account:

1. Create a new repository on [GitHub](https://github.com/new) named **`deep-fruit-veg`**.
2. Run:
```bash
git remote add origin https://github.com/ShaikSajid3406/deep-fruit-veg.git
git branch -M main
git push -u origin main
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
