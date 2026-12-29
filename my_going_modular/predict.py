"""CLI script to load a trained TinyVGG model and predict on a single image.

Example:
    python -m my_going_modular.predict --image huggingface_space/examples/pizza_1.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular import model_builder, utils

DEFAULT_CLASS_NAMES = ["pizza", "steak", "sushi"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict pizza/steak/sushi for one image")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image")
    parser.add_argument(
        "--model_path",
        type=Path,
        default=PROJECT_ROOT / "models" / "05_going_modular_tinyvgg.pth",
    )
    parser.add_argument("--hidden_units", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = utils.get_device()

    model = model_builder.TinyVGG(
        input_shape=3,
        hidden_units=args.hidden_units,
        output_shape=len(DEFAULT_CLASS_NAMES),
    )
    utils.load_model(model, args.model_path, device=device)

    transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )

    with Image.open(args.image) as pil_image:
        image_tensor = transform(pil_image.convert("RGB")).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1)

    pred_idx = probs.argmax(dim=1).item()
    print(
        f"[INFO] Predicted: {DEFAULT_CLASS_NAMES[pred_idx]} | "
        f"probability: {probs[0, pred_idx].item():.3f}"
    )


if __name__ == "__main__":
    main()
