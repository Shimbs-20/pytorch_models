"""Shared helpers: device selection, seeding, dataset download, checkpoints, and plots."""
from __future__ import annotations

import random
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch


def get_device() -> torch.device:
    """Return the best available accelerator (CUDA -> MPS -> CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seeds(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def download_data(
    source: str,
    destination: str,
    data_dir: str | Path = "data",
    remove_source: bool = True,
) -> Path:
    """Download and extract a zipped dataset if the target folder does not already exist."""
    data_path = Path(data_dir)
    image_path = data_path / destination

    if image_path.is_dir():
        print(f"[INFO] {image_path} already exists, skipping download.")
        return image_path

    print(f"[INFO] Creating {image_path} and downloading {source}...")
    image_path.mkdir(parents=True, exist_ok=True)

    zip_filename = Path(source).name
    zip_path = data_path / zip_filename

    response = requests.get(source, timeout=60)
    response.raise_for_status()
    zip_path.write_bytes(response.content)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(image_path)

    if remove_source and zip_path.exists():
        zip_path.unlink()

    return image_path


def save_model(
    model: torch.nn.Module,
    target_dir: str | Path,
    model_name: str,
) -> Path:
    """Save a model's ``state_dict`` to ``target_dir / model_name``."""
    if not model_name.endswith((".pth", ".pt")):
        raise ValueError("model_name must end with '.pt' or '.pth'")

    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)
    model_save_path = target_dir_path / model_name

    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(), f=model_save_path)
    return model_save_path


def load_model(
    model: torch.nn.Module,
    model_path: str | Path,
    device: torch.device | str = "cpu",
) -> torch.nn.Module:
    """Load saved weights into ``model`` safely across devices."""
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    return model.to(device)


def plot_loss_curves(
    results: dict[str, list[float]],
    show: bool = True,
    save_path: str | Path | None = None,
) -> None:
    """Plot training and test loss/accuracy curves from ``engine.train()``."""
    epochs = range(1, len(results["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, results["train_loss"], label="Train Loss")
    axes[0].plot(epochs, results["test_loss"], label="Test Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(epochs, results["train_acc"], label="Train Accuracy")
    axes[1].plot(epochs, results["test_acc"], label="Test Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_decision_boundary(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
) -> None:
    """Plot 2D classification decision boundaries for binary or multiclass models."""
    model.to("cpu")
    X_cpu, y_cpu = X.to("cpu"), y.to("cpu")

    x_min, x_max = X_cpu[:, 0].min() - 0.1, X_cpu[:, 0].max() + 0.1
    y_min, y_max = X_cpu[:, 1].min() - 0.1, X_cpu[:, 1].max() + 0.1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 101),
        np.linspace(y_min, y_max, 101),
    )

    grid = torch.from_numpy(np.column_stack((xx.ravel(), yy.ravel()))).float()

    model.eval()
    with torch.inference_mode():
        y_logits = model(grid)

    if len(torch.unique(y_cpu)) > 2:
        y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1)
    else:
        y_pred = torch.round(torch.sigmoid(y_logits))

    y_pred_grid = y_pred.reshape(xx.shape).numpy()
    plt.contourf(xx, yy, y_pred_grid, cmap=plt.cm.RdYlBu, alpha=0.7)
    plt.scatter(X_cpu[:, 0], X_cpu[:, 1], c=y_cpu, s=40, cmap=plt.cm.RdYlBu)
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
