"""08 - Model Comparison & Deployment Pipeline (optimized from Practice9.py / ZTM Section 09).

Trains or loads EfficientNet-B0, EfficientNet-B2, and ViT-B/16 on pizza/steak/sushi,
benchmarks accuracy, inference latency, parameter count, and checkpoint size,
and optionally launches the Hugging Face Space Gradio app.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from timeit import default_timer as timer
from typing import Callable

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular import engine, model_builder, utils

PIZZA_STEAK_SUSHI_URL = (
    "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip"
)


def pred_and_store(
    paths: list[Path],
    model: nn.Module,
    transform: Callable[[Image.Image], torch.Tensor],
    class_names: list[str],
    device: torch.device,
) -> list[dict[str, object]]:
    """Run single-image timed inference across all test paths and return prediction dicts."""
    predictions: list[dict[str, object]] = []
    model.to(device)
    model.eval()

    for path in tqdm(paths, desc="Benchmarking"):
        true_class = path.parent.name
        start_time = timer()

        with Image.open(path) as img:
            tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)

        with torch.inference_mode():
            probs = torch.softmax(model(tensor), dim=1)
            pred_idx = probs.argmax(dim=1).item()

        elapsed = timer() - start_time
        pred_class = class_names[pred_idx]
        predictions.append(
            {
                "image_path": str(path),
                "true_class": true_class,
                "predicted_class": pred_class,
                "prediction_probability": probs[0, pred_idx].item(),
                "prediction_time": elapsed,
                "correct": pred_class == true_class,
            }
        )

    return predictions


def train_or_load_and_benchmark(
    name: str,
    model_factory: Callable[..., tuple[nn.Module, Callable]],
    checkpoint_path: Path,
    train_dir: Path,
    test_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    force_retrain: bool = False,
) -> dict[str, float]:
    """Load an existing checkpoint (or train from scratch), then benchmark it on the test set."""
    checkpoint_exists = checkpoint_path.is_file() and not force_retrain
    model, model_transforms = model_factory(
        num_classes=3,
        seed=seed,
        pretrained=not checkpoint_exists,
    )
    model = model.to(device)

    train_dataset = datasets.ImageFolder(str(train_dir), transform=model_transforms)
    test_dataset = datasets.ImageFolder(str(test_dir), transform=model_transforms)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    loss_fn = nn.CrossEntropyLoss()

    if checkpoint_exists:
        print(f"[INFO] Loading cached {name} checkpoint from {checkpoint_path}")
        utils.load_model(model, checkpoint_path, device=device)
    else:
        print(f"[INFO] Training {name} for {epochs} epochs...")
        optimizer = optim.Adam(
            (p for p in model.parameters() if p.requires_grad),
            lr=lr,
        )
        engine.train(
            model=model,
            train_dataloader=train_loader,
            test_dataloader=test_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            epochs=epochs,
            device=device,
        )
        utils.save_model(model, checkpoint_path.parent, checkpoint_path.name)

    test_loss, test_acc = engine.test_step(model, test_loader, loss_fn, device)
    test_paths = [Path(p) for p, _ in test_dataset.samples]
    preds = pred_and_store(
        paths=test_paths,
        model=model,
        transform=model_transforms,
        class_names=train_dataset.classes,
        device=device,
    )
    df = pd.DataFrame(preds)

    return {
        "accuracy_pct": float(df["correct"].mean() * 100.0),
        "test_loss": float(test_loss),
        "test_accuracy_pct": float(test_acc * 100.0),
        "parameters": float(sum(p.numel() for p in model.parameters())),
        "model_size_MB": checkpoint_path.stat().st_size / (1024 * 1024),
        "avg_prediction_time_s": float(df["prediction_time"].mean()),
    }


def plot_model_comparison(df_stats: pd.DataFrame) -> None:
    """Bubble chart comparing accuracy, inference speed, and model size."""
    colors = ["#2563eb", "#10b981", "#f97316"][: len(df_stats)]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        x=df_stats["avg_prediction_time_s"],
        y=df_stats["accuracy_pct"],
        s=df_stats["model_size_MB"] * 8,
        c=colors,
        alpha=0.75,
    )
    ax.set_xlabel("Average Prediction Time (s)", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Model Trade-Offs: EfficientNet-B0 vs EfficientNet-B2 vs ViT-B/16", fontsize=14)
    ax.grid(True, linestyle="--", alpha=0.5)

    for model_name, row in df_stats.iterrows():
        ax.annotate(
            f"{model_name} ({row['model_size_MB']:.1f} MB)",
            (row["avg_prediction_time_s"], row["accuracy_pct"]),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontsize=10,
        )
    fig.tight_layout()
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark EffNet-B0, EffNet-B2, and ViT-B/16")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "huggingface_space" / "models",
        help="Directory to load/save trained checkpoints",
    )
    parser.add_argument("--retrain", action="store_true", help="Retrain even if checkpoints exist")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument(
        "--launch-gradio",
        action="store_true",
        help="Launch the multi-model Hugging Face Gradio app after benchmarking",
    )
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

    specs = [
        ("EfficientNet-B0", model_builder.create_effnetb0_model, "efficientnet_model.pth"),
        ("EfficientNet-B2", model_builder.create_effnetb2_model, "efficientnet_b2_model.pth"),
        ("ViT-B/16", model_builder.create_vit_b16_model, "vit_model.pth"),
    ]

    stats: dict[str, dict[str, float]] = {}
    for name, factory, filename in specs:
        stats[name] = train_or_load_and_benchmark(
            name=name,
            model_factory=factory,
            checkpoint_path=args.models_dir / filename,
            train_dir=train_dir,
            test_dir=test_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=device,
            force_retrain=args.retrain,
        )

    df_stats = pd.DataFrame.from_dict(stats, orient="index")
    print("\n=== Model Comparison Summary ===")
    print(df_stats.to_string(float_format=lambda x: f"{x:.4f}"))

    if not args.no_plot:
        plot_model_comparison(df_stats)

    if args.launch_gradio:
        sys.path.insert(0, str(PROJECT_ROOT / "huggingface_space"))
        from app import build_demo

        build_demo().launch()


if __name__ == "__main__":
    main()
