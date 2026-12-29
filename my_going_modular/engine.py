"""Training, validation, and detailed evaluation loops for PyTorch models."""
from __future__ import annotations

from typing import Any

import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def train_step(
    model: torch.nn.Module,
    dataloader: DataLoader,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
) -> tuple[float, float]:
    """Run one training epoch and return sample-weighted ``(train_loss, train_acc)``."""
    model.train()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        logits = model(X)
        loss = loss_fn(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = len(y)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == y).sum().item()
        total_samples += batch_size

    return total_loss / total_samples, correct / total_samples


def test_step(
    model: torch.nn.Module,
    dataloader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device | str,
) -> tuple[float, float]:
    """Run one evaluation epoch and return sample-weighted ``(test_loss, test_acc)``."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            logits = model(X)
            loss = loss_fn(logits, y)

            batch_size = len(y)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == y).sum().item()
            total_samples += batch_size

    return total_loss / total_samples, correct / total_samples


def train(
    model: torch.nn.Module,
    train_dataloader: DataLoader,
    test_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    epochs: int,
    device: torch.device | str,
    wandb_run: Any | None = None,
) -> dict[str, list[float]]:
    """Train and evaluate a model for ``epochs`` epochs."""
    model.to(device)
    results: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    }

    for epoch in tqdm(range(epochs), desc="Training"):
        train_loss, train_acc = train_step(
            model=model,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
        )
        test_loss, test_acc = test_step(
            model=model,
            dataloader=test_dataloader,
            loss_fn=loss_fn,
            device=device,
        )

        print(
            f"Epoch: {epoch + 1:02d}/{epochs} | "
            f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
            f"test_loss: {test_loss:.4f} | test_acc: {test_acc:.4f}"
        )

        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)

        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "test_loss": test_loss,
                    "test_acc": test_acc,
                }
            )

    return results


def eval_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device | str,
    class_names: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate a model and compute loss, accuracy, precision, recall, F1, and confusion matrix."""
    model.to(device)
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_preds: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = loss_fn(logits, y)

            batch_size = len(y)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_preds.append(logits.argmax(dim=1).cpu())
            all_labels.append(y.cpu())

    preds_np = torch.cat(all_preds).numpy()
    labels_np = torch.cat(all_labels).numpy()

    if class_names is None and hasattr(dataloader.dataset, "classes"):
        class_names = list(dataloader.dataset.classes)

    label_indices = (
        list(range(len(class_names))) if class_names is not None else sorted(set(labels_np.tolist()))
    )

    avg_loss = total_loss / total_samples
    accuracy = float((preds_np == labels_np).mean())
    precision = float(precision_score(labels_np, preds_np, average="weighted", zero_division=0))
    recall = float(recall_score(labels_np, preds_np, average="weighted", zero_division=0))
    f1 = float(f1_score(labels_np, preds_np, average="weighted", zero_division=0))
    conf_matrix = confusion_matrix(labels_np, preds_np, labels=label_indices)
    report = classification_report(
        labels_np,
        preds_np,
        labels=label_indices,
        target_names=class_names,
        zero_division=0,
    )

    if verbose:
        print(report)
        print("Confusion Matrix:\n", conf_matrix)

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": conf_matrix,
        "classification_report": report,
        "predictions": preds_np,
        "labels": labels_np,
    }
