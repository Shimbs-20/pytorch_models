"""Model definitions and loader for EfficientNet-B2, EfficientNet-B0, and ViT-B/16."""
from pathlib import Path

import torch
import torchvision
from torch import nn

# Folder containing the saved .pth model weights
MODELS_DIR = Path(__file__).resolve().parent / "models"

# Classes the models were trained to predict (alphabetical order from ImageFolder)
CLASS_NAMES = ["pizza", "steak", "sushi"]

# Use GPU if available, otherwise CPU (Hugging Face free tier uses CPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_effnetb2(num_classes: int = 3):
    """Build EfficientNet-B2 architecture and its image transforms."""
    transforms = torchvision.models.EfficientNet_B2_Weights.DEFAULT.transforms()
    model = torchvision.models.efficientnet_b2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features=1408, out_features=num_classes),
    )
    return model, transforms


def create_effnetb0(num_classes: int = 3):
    """Build EfficientNet-B0 architecture and its image transforms."""
    transforms = torchvision.models.EfficientNet_B0_Weights.DEFAULT.transforms()
    model = torchvision.models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features=1280, out_features=num_classes),
    )
    return model, transforms


def create_vit_b16(num_classes: int = 3):
    """Build ViT-B/16 architecture and its image transforms."""
    transforms = torchvision.models.ViT_B_16_Weights.DEFAULT.transforms()
    model = torchvision.models.vit_b_16(weights=None)
    model.heads.head = nn.Linear(
        in_features=model.heads.head.in_features,
        out_features=num_classes,
    )
    return model, transforms


# Map each display name to its (builder_function, checkpoint_filename)
MODEL_CONFIG = {
    "EfficientNet-B2": (create_effnetb2, "efficientnet_b2_model.pth"),
    "EfficientNet-B0": (create_effnetb0, "efficientnet_model.pth"),
    "ViT-B/16": (create_vit_b16, "vit_model.pth"),
}

MODEL_NAMES = list(MODEL_CONFIG.keys())

# Simple cache so each model is loaded from disk only once
_MODEL_CACHE = {}


def load_model(model_name: str):
    """Load a trained model + its transforms (cached after first use)."""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    builder_fn, filename = MODEL_CONFIG[model_name]
    model, transforms = builder_fn(num_classes=len(CLASS_NAMES))

    # Load the trained weights onto CPU or GPU
    weights_path = MODELS_DIR / filename
    model.load_state_dict(
        torch.load(weights_path, map_location=DEVICE, weights_only=True)
    )
    model.to(DEVICE)
    model.eval()

    _MODEL_CACHE[model_name] = (model, transforms)
    return model, transforms
