"""Model registry, lazy cached loaders, and inference helpers for Hugging Face Spaces."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from timeit import default_timer as timer
from typing import Callable

import torch
import torchvision
from PIL import Image
from torch import nn

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CLASS_NAMES = ["pizza", "steak", "sushi"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and builder function for a deployable classifier."""

    name: str
    filename: str
    description: str
    builder: Callable[[int], tuple[nn.Module, Callable]]


def _build_effnetb0(num_classes: int = 3) -> tuple[nn.Module, Callable]:
    weights_enum = torchvision.models.EfficientNet_B0_Weights.DEFAULT
    transforms = weights_enum.transforms()
    model = torchvision.models.efficientnet_b0(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features=1280, out_features=num_classes, bias=True),
    )
    return model, transforms


def _build_effnetb2(num_classes: int = 3) -> tuple[nn.Module, Callable]:
    weights_enum = torchvision.models.EfficientNet_B2_Weights.DEFAULT
    transforms = weights_enum.transforms()
    model = torchvision.models.efficientnet_b2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features=1408, out_features=num_classes),
    )
    return model, transforms


def _build_vit_b16(num_classes: int = 3) -> tuple[nn.Module, Callable]:
    weights_enum = torchvision.models.ViT_B_16_Weights.DEFAULT
    transforms = weights_enum.transforms()
    model = torchvision.models.vit_b_16(weights=None)
    model.heads.head = nn.Linear(
        in_features=model.heads.head.in_features,
        out_features=num_classes,
    )
    return model, transforms


MODEL_SPECS: dict[str, ModelSpec] = {
    "EfficientNet-B2": ModelSpec(
        name="EfficientNet-B2",
        filename="efficientnet_b2_model.pth",
        description="Balanced accuracy and fast CPU inference (~30 MB).",
        builder=_build_effnetb2,
    ),
    "EfficientNet-B0": ModelSpec(
        name="EfficientNet-B0",
        filename="efficientnet_model.pth",
        description="Ultra-lightweight CNN for lowest latency (~16 MB).",
        builder=_build_effnetb0,
    ),
    "ViT-B/16": ModelSpec(
        name="ViT-B/16",
        filename="vit_model.pth",
        description="Vision Transformer backbone with highest capacity (~328 MB).",
        builder=_build_vit_b16,
    ),
}

MODEL_NAMES = list(MODEL_SPECS.keys())

_CACHE_LOCK = threading.Lock()
_LOADED_MODELS: dict[str, tuple[nn.Module, Callable, dict[str, float | int | str]]] = {}


def load_model(model_name: str) -> tuple[nn.Module, Callable, dict[str, float | int | str]]:
    """Lazily load and cache a trained model, its transforms, and metadata."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {MODEL_NAMES}")

    with _CACHE_LOCK:
        if model_name in _LOADED_MODELS:
            return _LOADED_MODELS[model_name]

        spec = MODEL_SPECS[model_name]
        checkpoint_path = MODELS_DIR / spec.filename
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. "
                "Make sure Git LFS pulled the .pth files."
            )

        model, transforms = spec.builder(len(CLASS_NAMES))
        state_dict = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()

        metadata: dict[str, float | int | str] = {
            "name": spec.name,
            "description": spec.description,
            "size_mb": round(checkpoint_path.stat().st_size / (1024 * 1024), 2),
            "params": sum(p.numel() for p in model.parameters()),
            "device": str(DEVICE),
        }
        _LOADED_MODELS[model_name] = (model, transforms, metadata)
        return _LOADED_MODELS[model_name]


def predict_single(
    image: Image.Image | None,
    model_name: str = "EfficientNet-B2",
) -> tuple[dict[str, float], float, str]:
    """Run inference with one model and return `(label_probs, seconds, info_markdown)`."""
    if image is None:
        return {}, 0.0, "Upload an image or click an example below to run inference."

    model, transforms, metadata = load_model(model_name)

    start_time = timer()
    rgb_image = image.convert("RGB")
    tensor = transforms(rgb_image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)[0]

    elapsed = round(timer() - start_time, 4)
    label_probs = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    params_m = float(metadata["params"]) / 1e6
    info_md = (
        f"**Model:** {metadata['name']} | "
        f"**Parameters:** {params_m:.2f}M | "
        f"**Checkpoint:** {metadata['size_mb']} MB | "
        f"**Device:** `{metadata['device']}`\n\n"
        f"{metadata['description']}"
    )
    return label_probs, elapsed, info_md


def compare_all(
    image: Image.Image | None,
) -> tuple[list[list[object]], dict[str, float], dict[str, float], dict[str, float]]:
    """Run all 3 models on the same image and return a summary table plus per-model probs."""
    if image is None:
        return [], {}, {}, {}

    rows: list[list[object]] = []
    outputs: dict[str, dict[str, float]] = {}

    for model_name in MODEL_NAMES:
        _, _, metadata = load_model(model_name)
        label_probs, elapsed, _ = predict_single(image, model_name)
        outputs[model_name] = label_probs

        top_label = max(label_probs, key=label_probs.get)
        top_conf = round(label_probs[top_label] * 100.0, 2)
        params_m = round(float(metadata["params"]) / 1e6, 2)

        rows.append(
            [
                model_name,
                top_label.capitalize(),
                f"{top_conf:.2f}%",
                round(elapsed * 1000.0, 1),
                metadata["size_mb"],
                f"{params_m:.2f}M",
            ]
        )

    return (
        rows,
        outputs["EfficientNet-B2"],
        outputs["EfficientNet-B0"],
        outputs["ViT-B/16"],
    )
