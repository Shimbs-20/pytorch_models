"""06 - Transfer Learning with EfficientNet-B0 (optimized from Practice6.py / ZTM Section 06).

Uses `my_going_modular` to fine-tune a frozen EfficientNet-B0 feature extractor on
pizza/steak/sushi and visualize predictions on random test images.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from timeit import default_timer as timer
from typing import Callable

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular import data_setup, engine, model_builder, utils

PIZZA_STEAK_SUSHI_URL = (
    "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip"
)


def pred_and_plot_image(
    model: nn.Module,
    image_path: str | Path,
    class_names: list[str],
    transform: Callable,
    device: torch.device,
) -> None:
    """Predict on one image and display it with its predicted label and confidence."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        transformed = transform(rgb_img).unsqueeze(dim=0).to(device)

    model.to(device)
    model.eval()
    with torch.inference_mode():
        probs = torch.softmax(model(transformed), dim=1)

    pred_idx = probs.argmax(dim=1).item()
    plt.figure()
    plt.imshow(rgb_img)
    plt.title(f"Pred: {class_names[pred_idx]} | Prob: {probs[0, pred_idx].item():.3f}")
    plt.axis(False)
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transfer learning with EfficientNet-B0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=5, help="Random test images to plot")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = utils.get_device()
    utils.set_seeds(args.seed)
    print(f"[INFO] Device: {device}")

    image_path = utils.download_data(
        source=PIZZA_STEAK_SUSHI_URL,
        destination="pizza_steak_sushi",
        data_dir=args.data_dir,
    )
    train_dir = image_path / "train"
    test_dir = image_path / "test"

    model, auto_transforms = model_builder.create_effnetb0_model(
        num_classes=3, seed=args.seed, pretrained=True, dropout=0.2
    )
    model = model.to(device)

    train_loader, test_loader, class_names = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        transform=auto_transforms,
        batch_size=args.batch_size,
    )

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
    )

    start_time = timer()
    results = engine.train(
        model=model,
        train_dataloader=train_loader,
        test_dataloader=test_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        epochs=args.epochs,
        device=device,
    )
    print(f"[INFO] Total training time: {timer() - start_time:.2f}s")

    engine.eval_model(
        model=model,
        dataloader=test_loader,
        loss_fn=loss_fn,
        device=device,
        class_names=class_names,
    )
    utils.save_model(model, args.output_dir, "06_effnetb0_transfer_learning.pth")

    if not args.no_plot:
        utils.plot_loss_curves(results)
        test_samples = random.sample(
            list(test_loader.dataset.imgs),
            k=min(args.num_samples, len(test_loader.dataset.imgs)),
        )
        for sample_path, _ in test_samples:
            pred_and_plot_image(model, sample_path, class_names, auto_transforms, device)


if __name__ == "__main__":
    main()
