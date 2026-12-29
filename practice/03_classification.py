"""03 - Neural Network Classification (optimized from Practice3.py / ZTM Section 02).

Covers both:
1. Binary non-linear classification on concentric circles (`make_circles`, ReLU MLP).
2. Multi-class classification on Gaussian blobs (`make_blobs`, Tanh MLP + sklearn metrics).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.datasets import make_blobs, make_circles
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular.utils import get_device, plot_decision_boundary, set_seeds


def accuracy_fn(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Compute classification accuracy percentage."""
    correct = torch.eq(y_true, y_pred).sum().item()
    return (correct / len(y_true)) * 100.0


class CircleModel(nn.Module):
    """Non-linear MLP for binary classification on concentric circles."""

    def __init__(self, hidden_units: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BlobsModel(nn.Module):
    """Non-linear MLP for multi-class classification on 2D blobs."""

    def __init__(
        self,
        in_features: int = 2,
        hidden_units: int = 16,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_binary_circles(epochs: int, lr: float, seed: int, show_plots: bool) -> None:
    """Train and evaluate binary non-linear circle classifier."""
    device = get_device()
    set_seeds(seed)
    print(f"\n=== Binary Classification (make_circles) on {device} ===")

    X, y = make_circles(n_samples=1000, factor=0.5, noise=0.05, random_state=seed)
    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).float()

    X_train, X_test, y_train, y_test = train_test_split(
        X_tensor, y_tensor, test_size=0.2, random_state=seed
    )
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)

    model = CircleModel(hidden_units=16).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        logits = model(X_train).squeeze()
        preds = torch.round(torch.sigmoid(logits))
        loss = loss_fn(logits, y_train)
        acc = accuracy_fn(y_train, preds)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.inference_mode():
                test_logits = model(X_test).squeeze()
                test_preds = torch.round(torch.sigmoid(test_logits))
                test_loss = loss_fn(test_logits, y_test)
                test_acc = accuracy_fn(y_test, test_preds)
            print(
                f"Epoch {epoch:04d} | Loss: {loss.item():.4f}, Acc: {acc:.2f}% | "
                f"Test Loss: {test_loss.item():.4f}, Test Acc: {test_acc:.2f}%"
            )

    if show_plots:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.title("Circles - Train")
        plot_decision_boundary(model, X_train, y_train)
        plt.subplot(1, 2, 2)
        plt.title("Circles - Test")
        plot_decision_boundary(model, X_test, y_test)
        plt.show()


def run_multiclass_blobs(epochs: int, lr: float, seed: int, show_plots: bool) -> None:
    """Train and evaluate 4-class Gaussian blobs classifier."""
    device = get_device()
    set_seeds(seed)
    num_classes = 4
    print(f"\n=== Multi-Class Classification (make_blobs) on {device} ===")

    X, y = make_blobs(
        n_samples=1000,
        n_features=2,
        centers=num_classes,
        cluster_std=1.5,
        random_state=seed,
    )
    X_tensor = torch.from_numpy(X).float()
    y_tensor = torch.from_numpy(y).long()

    X_train, X_test, y_train, y_test = train_test_split(
        X_tensor, y_tensor, test_size=0.2, random_state=seed
    )
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_test, y_test = X_test.to(device), y_test.to(device)

    model = BlobsModel(in_features=2, hidden_units=16, num_classes=num_classes).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        logits = model(X_train)
        preds = logits.argmax(dim=1)
        loss = loss_fn(logits, y_train)
        acc = accuracy_fn(y_train, preds)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.inference_mode():
                test_logits = model(X_test)
                test_preds = test_logits.argmax(dim=1)
                test_loss = loss_fn(test_logits, y_test)
                test_acc = accuracy_fn(y_test, test_preds)
            print(
                f"Epoch {epoch:04d} | Loss: {loss.item():.4f}, Acc: {acc:.2f}% | "
                f"Test Loss: {test_loss.item():.4f}, Test Acc: {test_acc:.2f}%"
            )

    model.eval()
    with torch.inference_mode():
        final_preds = model(X_test).argmax(dim=1).cpu().numpy()
    y_test_np = y_test.cpu().numpy()

    print(
        f"Final Test Metrics | "
        f"Precision: {precision_score(y_test_np, final_preds, average='weighted', zero_division=0):.4f} | "
        f"Recall: {recall_score(y_test_np, final_preds, average='weighted', zero_division=0):.4f} | "
        f"F1: {f1_score(y_test_np, final_preds, average='weighted', zero_division=0):.4f}"
    )
    print(classification_report(y_test_np, final_preds, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_test_np, final_preds))

    if show_plots:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.title("Blobs - Train")
        plot_decision_boundary(model, X_train, y_train)
        plt.subplot(1, 2, 2)
        plt.title("Blobs - Test")
        plot_decision_boundary(model, X_test, y_test)
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Binary and multi-class classification practice")
    parser.add_argument("--task", choices=["circles", "blobs", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    show_plots = not args.no_plot
    if args.task in ("circles", "both"):
        run_binary_circles(args.epochs, args.lr, args.seed, show_plots)
    if args.task in ("blobs", "both"):
        run_multiclass_blobs(args.epochs, args.lr, args.seed, show_plots)


if __name__ == "__main__":
    main()
