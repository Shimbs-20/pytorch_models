"""05 - Custom Datasets & Data Augmentation (optimized from Practice5.py / ZTM Section 04).

Covers:
- Downloading pizza/steak/sushi dataset on demand.
- Building a custom PyTorch `Dataset` (`ImageFolderDataset`) alongside `ImageFolder`.
- Training `TinyVGG` with `TrivialAugmentWide` + flips/rotations and optional W&B logging.
- Single-image inference on a custom image.

Fixes from original script:
- Sets `shuffle=False` on custom test DataLoader.
- Calls `engine.eval_model` with the matching signature.
- Makes Weights & Biases logging opt-in via `--wandb`.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from timeit import default_timer as timer
from typing import Callable

import requests
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular import engine, model_builder, utils

PIZZA_STEAK_SUSHI_URL = (
    "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip"
)
CUSTOM_IMAGE_URL = (
    "https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/images/04-pizza-dad.jpeg"
)


def find_classes(directory: str | Path) -> tuple[list[str], dict[str, int]]:
    """Find sorted class subdirectory names and their integer index mapping."""
    classes = sorted(entry.name for entry in os.scandir(directory) if entry.is_dir())
    if not classes:
        raise FileNotFoundError(f"Couldn't find any class folders in {directory}.")
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    return classes, class_to_idx


class ImageFolderDataset(Dataset):
    """Custom Dataset replicating torchvision.datasets.ImageFolder for .jpg images."""

    def __init__(self, target_dir: str | Path, transform: Callable | None = None) -> None:
        self.paths = sorted(Path(target_dir).glob("*/*.jpg"))
        self.transform = transform
        self.classes, self.class_to_idx = find_classes(target_dir)

    def load_image(self, index: int) -> Image.Image:
        with Image.open(self.paths[index]) as img:
            return img.convert("RGB")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor | Image.Image, int]:
        img = self.load_image(index)
        class_name = self.paths[index].parent.name
        class_idx = self.class_to_idx[class_name]
        if self.transform is not None:
            img = self.transform(img)
        return img, class_idx


def predict_custom_image(
    model: nn.Module,
    image_path: Path,
    class_names: list[str],
    transform: Callable,
    device: torch.device,
) -> tuple[str, float]:
    """Predict class label and confidence for a single image file."""
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)

    model.to(device)
    model.eval()
    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1)

    pred_idx = probs.argmax(dim=1).item()
    return class_names[pred_idx], probs[0, pred_idx].item()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Custom Dataset + TinyVGG with augmentation")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-units", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--wandb", action="store_true", help="Log metrics to Weights & Biases")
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

    train_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.TrivialAugmentWide(num_magnitude_bins=31),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )

    train_dataset = ImageFolderDataset(train_dir, transform=train_transform)
    test_dataset = ImageFolderDataset(test_dir, transform=test_transform)
    print(f"[INFO] Train samples: {len(train_dataset)} | Test samples: {len(test_dataset)}")

    num_workers = min(os.cpu_count() or 0, 2)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers
    )

    model = model_builder.TinyVGG(
        input_shape=3,
        hidden_units=args.hidden_units,
        output_shape=len(train_dataset.classes),
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(
            project="pizza-steak-sushi",
            name="tinyvgg-augmented",
            config={
                "epochs": args.epochs,
                "lr": args.lr,
                "hidden_units": args.hidden_units,
                "batch_size": args.batch_size,
            },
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
        wandb_run=wandb_run,
    )
    print(f"[INFO] Training time: {timer() - start_time:.2f}s")

    if wandb_run is not None:
        wandb_run.finish()

    engine.eval_model(
        model=model,
        dataloader=test_loader,
        loss_fn=loss_fn,
        device=device,
        class_names=train_dataset.classes,
    )
    utils.save_model(model, args.output_dir, "05_tinyvgg_augmented.pth")

    # Predict on custom image (download if missing)
    custom_image_path = args.data_dir / "04-pizza-dad.jpeg"
    if not custom_image_path.is_file():
        args.data_dir.mkdir(parents=True, exist_ok=True)
        resp = requests.get(CUSTOM_IMAGE_URL, timeout=30)
        resp.raise_for_status()
        custom_image_path.write_bytes(resp.content)

    pred_label, pred_prob = predict_custom_image(
        model=model,
        image_path=custom_image_path,
        class_names=train_dataset.classes,
        transform=test_transform,
        device=device,
    )
    print(f"[INFO] Custom image prediction: {pred_label} ({pred_prob * 100:.2f}%)")

    if not args.no_plot:
        utils.plot_loss_curves(results)


if __name__ == "__main__":
    main()
