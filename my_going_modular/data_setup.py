"""Turn image-classification folder trees into PyTorch DataLoaders.

Expected folder layout:
    train/
        pizza/  img1.jpg ...
        steak/  ...
        sushi/  ...
    test/
        pizza/  ...
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

DEFAULT_NUM_WORKERS = min(os.cpu_count() or 0, 4)


def create_dataloaders(
    train_dir: str | Path,
    test_dir: str | Path,
    transform: Callable,
    batch_size: int = 32,
    num_workers: int = DEFAULT_NUM_WORKERS,
    test_transform: Callable | None = None,
) -> tuple[DataLoader, DataLoader, list[str]]:
    """Create training and testing DataLoaders from ImageFolder directories.

    Args:
        train_dir: Path to training directory.
        test_dir: Path to testing directory.
        transform: Transform pipeline applied to training images (and test images
            unless ``test_transform`` is supplied).
        batch_size: Samples per batch.
        num_workers: Worker processes per DataLoader.
        test_transform: Optional separate transform pipeline for evaluation data.

    Returns:
        Tuple of ``(train_dataloader, test_dataloader, class_names)``.
    """
    eval_transform = test_transform if test_transform is not None else transform

    train_data = datasets.ImageFolder(str(train_dir), transform=transform)
    test_data = datasets.ImageFolder(str(test_dir), transform=eval_transform)
    class_names = train_data.classes

    pin_memory = torch.cuda.is_available()

    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_dataloader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_dataloader, test_dataloader, class_names
