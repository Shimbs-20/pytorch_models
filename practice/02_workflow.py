"""02 - PyTorch Workflow: Linear Regression (optimized from Practice2.py / ZTM Section 01).

Builds a linear regression dataset, trains a custom nn.Parameter model (and includes
an nn.Linear variant), evaluates loss curves, and verifies checkpoint save/load.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular.utils import get_device, load_model, save_model, set_seeds


class LinearRegressionManual(nn.Module):
    """Linear regression implemented explicitly with learnable nn.Parameter weights."""

    def __init__(self) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.randn(1, dtype=torch.float32), requires_grad=True)
        self.bias = nn.Parameter(torch.randn(1, dtype=torch.float32), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights * x + self.bias


class LinearRegressionBuiltIn(nn.Module):
    """Linear regression implemented with nn.Linear."""

    def __init__(self) -> None:
        super().__init__()
        self.linear_layer = nn.Linear(in_features=1, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)


def plot_predictions(
    train_data: torch.Tensor,
    train_labels: torch.Tensor,
    test_data: torch.Tensor,
    test_labels: torch.Tensor,
    predictions: torch.Tensor | None = None,
) -> None:
    """Scatter plot of train data, test data, and optional model predictions."""
    plt.figure(figsize=(10, 6))
    plt.scatter(train_data.cpu(), train_labels.cpu(), c="b", s=8, label="Training data")
    plt.scatter(test_data.cpu(), test_labels.cpu(), c="g", s=8, label="Test data")
    if predictions is not None:
        plt.scatter(test_data.cpu(), predictions.cpu(), c="r", s=8, label="Predictions")
    plt.legend(prop={"size": 12})
    plt.title("Linear Regression Fit")
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTorch linear regression workflow")
    parser.add_argument("--model", choices=["manual", "builtin"], default="manual")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--no-plot", action="store_true", help="Disable matplotlib windows")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    set_seeds(args.seed)
    print(f"[INFO] PyTorch {torch.__version__} | Device: {device}")

    # 1. Create synthetic linear data: y = 0.7 * X + 0.3
    weight, bias = 0.7, 0.3
    X = torch.arange(0, 1, 0.02).unsqueeze(dim=1)
    y = weight * X + bias

    train_split = int(0.8 * len(X))
    X_train, y_train = X[:train_split].to(device), y[:train_split].to(device)
    X_test, y_test = X[train_split:].to(device), y[train_split:].to(device)

    # 2. Initialize model, loss, and optimizer
    model_cls = LinearRegressionManual if args.model == "manual" else LinearRegressionBuiltIn
    model = model_cls().to(device)
    loss_fn = nn.L1Loss()
    optimizer = torch.optim.SGD(params=model.parameters(), lr=args.lr)

    # 3. Training & evaluation loop
    epoch_counts: list[int] = []
    train_losses: list[float] = []
    test_losses: list[float] = []

    for epoch in range(args.epochs):
        model.train()
        y_pred = model(X_train)
        loss = loss_fn(y_pred, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            test_pred = model(X_test)
            test_loss = loss_fn(test_pred, y_test)

        if epoch % 50 == 0 or epoch == args.epochs - 1:
            epoch_counts.append(epoch)
            train_losses.append(loss.item())
            test_losses.append(test_loss.item())
            print(
                f"Epoch {epoch:03d} | Train L1 Loss: {loss.item():.5f} | "
                f"Test L1 Loss: {test_loss.item():.5f}"
            )

    print(f"[INFO] Learned parameters: {model.state_dict()}")

    # 4. Save and verify reload
    model_path = save_model(model, args.output_dir, f"02_linear_regression_{args.model}.pth")
    reloaded = load_model(model_cls(), model_path, device=device)
    reloaded.eval()
    with torch.inference_mode():
        reloaded_preds = reloaded(X_test)

    matches = torch.allclose(reloaded_preds, test_pred)
    print(f"[INFO] Reloaded predictions match exactly: {matches}")

    if not args.no_plot:
        plot_predictions(X_train, y_train, X_test, y_test, predictions=test_pred)
        plt.figure(figsize=(8, 5))
        plt.plot(epoch_counts, train_losses, label="Train loss")
        plt.plot(epoch_counts, test_losses, label="Test loss")
        plt.title("Training and Test Loss Curves")
        plt.xlabel("Epochs")
        plt.ylabel("L1 Loss")
        plt.legend()
        plt.show()


if __name__ == "__main__":
    main()
