---
title: FoodVision Mini Multi-Model Classifier
emoji: 🍕
colorFrom: orange
colorTo: red
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
license: mit
---

# 🍕🥩🍣 FoodVision Mini — Multi-Model PyTorch Classifier

A Gradio demo deployed on Hugging Face Spaces comparing three fine-tuned PyTorch image classifiers trained on the **Pizza, Steak, and Sushi** dataset:

| Model | Architecture | Checkpoint Size | Parameters | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **EfficientNet-B2** | CNN (Transfer Learning) | ~30 MB | ~7.7M | Best speed-to-accuracy trade-off |
| **EfficientNet-B0** | CNN (Transfer Learning) | ~16 MB | ~4.0M | Smallest footprint & fastest CPU latency |
| **ViT-B/16** | Vision Transformer | ~328 MB | ~85.8M | Highest capacity transformer backbone |

## Features
- **Single Model Prediction:** Pick any of the 3 models to classify an uploaded image or test example with inference timing.
- **Compare All 3 Models:** Run EfficientNet-B2, EfficientNet-B0, and ViT-B/16 side-by-side on the same image to inspect accuracy, confidence, and latency trade-offs.
- **Fast Cold Start:** Uses `weights=None` + lazy cached loading of local `.pth` checkpoints (stored via Git LFS) to avoid downloading ImageNet weights at startup.
