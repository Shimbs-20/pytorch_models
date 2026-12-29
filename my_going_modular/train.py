"""CLI script to train TinyVGG on an ImageFolder dataset.

Example:
    python -m my_going_modular.train --epochs 10 --hidden_units 32 --lr 0.001
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular import data_setup, engine, model_builder, utils

PIZZA_STEAK_SUSHI_URL = (
    "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TinyVGG on pizza/steak/sushi")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden_units", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--train_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "pizza_steak_sushi" / "train",
    )
    parser.add_argument(
        "--test_dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "pizza_steak_sushi" / "test",
    )
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--model_name", type=str, default="05_going_modular_tinyvgg.pth")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true", help="Show loss curves after training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = utils.get_device()

    if not args.train_dir.is_dir() or not args.test_dir.is_dir():
        dataset_root = utils.download_data(
            source=PIZZA_STEAK_SUSHI_URL,
            destination="pizza_steak_sushi",
            data_dir=PROJECT_ROOT / "data",
        )
        args.train_dir = dataset_root / "train"
        args.test_dir = dataset_root / "test"

    print(
        f"[INFO] Device: {device} | epochs: {args.epochs} | batch_size: {args.batch_size} | "
        f"hidden_units: {args.hidden_units} | lr: {args.lr}"
    )

    data_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )

    train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        transform=data_transform,
        batch_size=args.batch_size,
    )

    utils.set_seeds(args.seed)
    model = model_builder.TinyVGG(
        input_shape=3,
        hidden_units=args.hidden_units,
        output_shape=len(class_names),
    ).to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    results = engine.train(
        model=model,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        epochs=args.epochs,
        device=device,
    )

    utils.save_model(model=model, target_dir=args.output_dir, model_name=args.model_name)

    if args.plot:
        utils.plot_loss_curves(results)


if __name__ == "__main__":
    main()
