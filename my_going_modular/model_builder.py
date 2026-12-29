"""Model architectures and pretrained transfer-learning model factories."""
from __future__ import annotations

from typing import Callable

import torch
import torchvision
from torch import nn


class TinyVGG(nn.Module):
    """TinyVGG architecture inspired by CNN Explainer (2 conv blocks + linear head).

    Expects 64x64 input images by default (two 2x2 max-pool layers reduce 64 -> 16).
    """

    def __init__(
        self,
        input_shape: int = 3,
        hidden_units: int = 10,
        output_shape: int = 3,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        feature_map_size = image_size // 4

        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, stride=1, padding=1),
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
            nn.Linear(
                in_features=hidden_units * feature_map_size * feature_map_size,
                out_features=output_shape,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))


def create_effnetb0_model(
    num_classes: int = 3,
    seed: int = 42,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> tuple[nn.Module, Callable]:
    """Create an EfficientNet-B0 feature extractor and its preprocessing transforms."""
    weights_enum = torchvision.models.EfficientNet_B0_Weights.DEFAULT
    transforms = weights_enum.transforms()
    model = torchvision.models.efficientnet_b0(
        weights=weights_enum if pretrained else None
    )

    for param in model.parameters():
        param.requires_grad = False

    torch.manual_seed(seed)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features=1280, out_features=num_classes, bias=True),
    )
    return model, transforms


def create_effnetb2_model(
    num_classes: int = 3,
    seed: int = 42,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> tuple[nn.Module, Callable]:
    """Create an EfficientNet-B2 feature extractor and its preprocessing transforms."""
    weights_enum = torchvision.models.EfficientNet_B2_Weights.DEFAULT
    transforms = weights_enum.transforms()
    model = torchvision.models.efficientnet_b2(
        weights=weights_enum if pretrained else None
    )

    for param in model.parameters():
        param.requires_grad = False

    torch.manual_seed(seed)
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features=1408, out_features=num_classes),
    )
    return model, transforms


def create_vit_b16_model(
    num_classes: int = 3,
    seed: int = 42,
    pretrained: bool = True,
) -> tuple[nn.Module, Callable]:
    """Create a ViT-B/16 feature extractor and its preprocessing transforms."""
    weights_enum = torchvision.models.ViT_B_16_Weights.DEFAULT
    transforms = weights_enum.transforms()
    model = torchvision.models.vit_b_16(
        weights=weights_enum if pretrained else None
    )

    for param in model.parameters():
        param.requires_grad = False

    torch.manual_seed(seed)
    model.heads.head = nn.Linear(
        in_features=model.heads.head.in_features,
        out_features=num_classes,
    )
    return model, transforms
