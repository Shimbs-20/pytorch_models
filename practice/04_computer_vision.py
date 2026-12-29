"""04 - Computer Vision on FashionMNIST (optimized from Practice4.py & Practice4_2.py / ZTM Section 03).

Fixes from original script:
- Evaluates on test_dataloader (instead of accidentally passing training data_loader).
- Fixes `make_predictions()` list-shadowing bug and uses softmax over dim=1.
- Saves checkpoint as a clean file (`models/04_fashionmnist_<model>.pth`) rather than a nested folder.
- Reuses `my_going_modular.engine` for training and detailed evaluation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from timeit import default_timer as timer

import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular import engine, utils


class FashionMNISTMLP(nn.Module):
    """Baseline MLP classifier for 28x28 grayscale images."""

    def __init__(self, input_shape: int, hidden_units: int, output_shape: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_shape, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, output_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FashionMNISTCNN(nn.Module):
    """TinyVGG-style 2-block CNN for 28x28 FashionMNIST images."""

    def __init__(self, input_channels: int = 1, hidden_units: int = 32, output_shape: int = 10) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_channels, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 7 * 7, out_features=output_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))


def make_predictions(
    model: nn.Module,
    samples: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Return stacked softmax probability vectors for a list of single-image tensors."""
    pred_probs: list[torch.Tensor] = []
    model.to(device)
    model.eval()
    with torch.inference_mode():
        for sample in samples:
            logits = model(sample.unsqueeze(dim=0).to(device))
            probs = torch.softmax(logits, dim=1).squeeze(dim=0)
            pred_probs.append(probs.cpu())
    return torch.stack(pred_probs)


def plot_sample_predictions(
    model: nn.Module,
    dataset: datasets.FashionMNIST,
    device: torch.device,
    grid_size: int = 4,
) -> None:
    """Plot a grid of random test samples with ground truth and predicted labels."""
    indices = torch.randint(len(dataset), size=(grid_size * grid_size,)).tolist()
    samples = [dataset[idx][0] for idx in indices]
    labels = [dataset[idx][1] for idx in indices]
    probs = make_predictions(model, samples, device)
    pred_labels = probs.argmax(dim=1).tolist()

    plt.figure(figsize=(10, 10))
    for i, (img, true_idx, pred_idx) in enumerate(zip(samples, labels, pred_labels), start=1):
        plt.subplot(grid_size, grid_size, i)
        plt.imshow(img.squeeze(), cmap="gray")
        color = "green" if true_idx == pred_idx else "red"
        plt.title(
            f"True: {dataset.classes[true_idx]}\nPred: {dataset.classes[pred_idx]}",
            color=color,
            fontsize=9,
        )
        plt.axis(False)
    plt.tight_layout()
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MLP or CNN on FashionMNIST")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-units", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = utils.get_device()
    utils.set_seeds(args.seed)
    print(f"[INFO] Device: {device} | Model: {args.model}")

    train_data = datasets.FashionMNIST(
        root=str(args.data_dir), train=True, download=True, transform=ToTensor()
    )
    test_data = datasets.FashionMNIST(
        root=str(args.data_dir), train=False, download=True, transform=ToTensor()
    )

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    num_classes = len(train_data.classes)
    if args.model == "mlp":
        model: nn.Module = FashionMNISTMLP(28 * 28, args.hidden_units, num_classes)
    else:
        model = FashionMNISTCNN(1, args.hidden_units, num_classes)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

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
    print(f"[INFO] Total training time on {device}: {timer() - start_time:.2f}s")

    eval_metrics = engine.eval_model(
        model=model,
        dataloader=test_loader,
        loss_fn=loss_fn,
        device=device,
        class_names=train_data.classes,
    )
    print(
        f"[INFO] Final Test Accuracy: {eval_metrics['accuracy'] * 100:.2f}% | "
        f"Weighted F1: {eval_metrics['f1']:.4f}"
    )

    utils.save_model(model, args.output_dir, f"04_fashionmnist_{args.model}.pth")

    if not args.no_plot:
        utils.plot_loss_curves(results)
        plot_sample_predictions(model, test_data, device)


if __name__ == "__main__":
    main()
