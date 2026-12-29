"""07 - Vision Transformer (ViT) Paper Replication (optimized from Practice7.py / ZTM Section 08).

Implements the ViT architecture from "An Image is Worth 16x16 Words" from scratch
(`PatchEmbedding`, `MultiHeadSelfAttentionBlock`, `MLPBlock`, `TransformerEncoderBlock`, `ViT`)
and compares it with fine-tuning torchvision's pretrained `ViT-B/16`.

Fixes from original script:
- Removes double residual additions in `TransformerEncoderBlock` (skip connections live cleanly
  at the encoder block level, matching Equations 2 & 3 of the ViT paper).
- Stores `self.patch_size` on `PatchEmbedding` instead of reading a module global.
- Applies `embedding_dropout` after adding positional embeddings in `ViT.forward()`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular import data_setup, engine, model_builder, utils

PIZZA_STEAK_SUSHI_URL = (
    "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip"
)


class PatchEmbedding(nn.Module):
    """Turn a 2D image `[B, C, H, W]` into a 1D patch sequence `[B, N, D]`."""

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        embedding_dim: int = 768,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.patcher = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embedding_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
        )
        self.flatten = nn.Flatten(start_dim=2, end_dim=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image_resolution = x.shape[-1]
        if image_resolution % self.patch_size != 0:
            raise ValueError(
                f"Input image resolution ({image_resolution}) must be divisible by "
                f"patch_size ({self.patch_size})."
            )
        return self.flatten(self.patcher(x)).permute(0, 2, 1)


class MultiHeadSelfAttentionBlock(nn.Module):
    """Pre-norm Multi-Head Self-Attention sub-block (Equation 2 of ViT paper)."""

    def __init__(
        self,
        embedding_dim: int = 768,
        num_heads: int = 12,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape=embedding_dim)
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.layer_norm(x)
        attn_output, _ = self.multihead_attn(
            query=x_norm, key=x_norm, value=x_norm, need_weights=False
        )
        return attn_output


class MLPBlock(nn.Module):
    """Pre-norm Feed-Forward MLP sub-block (Equation 3 of ViT paper)."""

    def __init__(
        self,
        embedding_dim: int = 768,
        mlp_size: int = 3072,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape=embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_features=embedding_dim, out_features=mlp_size),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=mlp_size, out_features=embedding_dim),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.layer_norm(x))


class TransformerEncoderBlock(nn.Module):
    """Single ViT Transformer Encoder block with clean residual connections."""

    def __init__(
        self,
        embedding_dim: int = 768,
        num_heads: int = 12,
        mlp_size: int = 3072,
        mlp_dropout: float = 0.1,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.msa_block = MultiHeadSelfAttentionBlock(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            attn_dropout=attn_dropout,
        )
        self.mlp_block = MLPBlock(
            embedding_dim=embedding_dim,
            mlp_size=mlp_size,
            dropout=mlp_dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.msa_block(x) + x
        x = self.mlp_block(x) + x
        return x


class ViT(nn.Module):
    """Vision Transformer architecture (ViT-Base defaults from Table 1 of the paper)."""

    def __init__(
        self,
        img_size: int = 224,
        in_channels: int = 3,
        patch_size: int = 16,
        num_transformer_layers: int = 12,
        embedding_dim: int = 768,
        mlp_size: int = 3072,
        num_heads: int = 12,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.1,
        embedding_dropout: float = 0.1,
        num_classes: int = 1000,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(
                f"img_size ({img_size}) must be divisible by patch_size ({patch_size})."
            )

        self.num_patches = (img_size // patch_size) ** 2
        self.class_embedding = nn.Parameter(
            torch.randn(1, 1, embedding_dim) * 0.02, requires_grad=True
        )
        self.position_embedding = nn.Parameter(
            torch.randn(1, self.num_patches + 1, embedding_dim) * 0.02, requires_grad=True
        )
        self.embedding_dropout = nn.Dropout(p=embedding_dropout)
        self.patch_embedding = PatchEmbedding(
            in_channels=in_channels,
            patch_size=patch_size,
            embedding_dim=embedding_dim,
        )
        self.transformer_encoder = nn.Sequential(
            *[
                TransformerEncoderBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_size=mlp_size,
                    mlp_dropout=mlp_dropout,
                    attn_dropout=attn_dropout,
                )
                for _ in range(num_transformer_layers)
            ]
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(normalized_shape=embedding_dim),
            nn.Linear(in_features=embedding_dim, out_features=num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        class_token = self.class_embedding.expand(batch_size, -1, -1)
        x = self.patch_embedding(x)
        x = torch.cat((class_token, x), dim=1)
        x = self.embedding_dropout(x + self.position_embedding)
        x = self.transformer_encoder(x)
        return self.classifier(x[:, 0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom ViT and/or pretrained ViT-B/16")
    parser.add_argument("--mode", choices=["scratch", "pretrained", "both"], default="pretrained")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = utils.get_device()
    utils.set_seeds(args.seed)
    print(f"[INFO] Device: {device} | Mode: {args.mode}")

    image_path = utils.download_data(
        source=PIZZA_STEAK_SUSHI_URL,
        destination="pizza_steak_sushi",
        data_dir=args.data_dir,
    )
    train_dir = image_path / "train"
    test_dir = image_path / "test"
    loss_fn = nn.CrossEntropyLoss()

    if args.mode in ("scratch", "both"):
        print("\n=== Training Custom ViT from Scratch ===")
        manual_transforms = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        )
        train_loader, test_loader, class_names = data_setup.create_dataloaders(
            train_dir=train_dir,
            test_dir=test_dir,
            transform=manual_transforms,
            batch_size=args.batch_size,
        )
        vit_scratch = ViT(
            img_size=224,
            patch_size=16,
            num_transformer_layers=6,
            embedding_dim=384,
            mlp_size=1536,
            num_heads=6,
            attn_dropout=0.1,
            mlp_dropout=0.1,
            embedding_dropout=0.1,
            num_classes=len(class_names),
        ).to(device)
        optimizer = torch.optim.AdamW(vit_scratch.parameters(), lr=args.lr, weight_decay=0.1)
        scratch_results = engine.train(
            model=vit_scratch,
            train_dataloader=train_loader,
            test_dataloader=test_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            epochs=args.epochs,
            device=device,
        )
        utils.save_model(vit_scratch, args.output_dir, "07_vit_scratch.pth")
        if not args.no_plot:
            utils.plot_loss_curves(scratch_results)

    if args.mode in ("pretrained", "both"):
        print("\n=== Fine-Tuning Pretrained ViT-B/16 ===")
        vit_pretrained, vit_transforms = model_builder.create_vit_b16_model(
            num_classes=3, seed=args.seed, pretrained=True
        )
        vit_pretrained = vit_pretrained.to(device)
        train_loader, test_loader, class_names = data_setup.create_dataloaders(
            train_dir=train_dir,
            test_dir=test_dir,
            transform=vit_transforms,
            batch_size=args.batch_size,
        )
        optimizer = torch.optim.AdamW(
            (p for p in vit_pretrained.parameters() if p.requires_grad),
            lr=args.lr,
            weight_decay=0.1,
        )
        pretrained_results = engine.train(
            model=vit_pretrained,
            train_dataloader=train_loader,
            test_dataloader=test_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            epochs=args.epochs,
            device=device,
        )
        saved_path = utils.save_model(vit_pretrained, args.output_dir, "vit_model.pth")
        print(f"[INFO] Pretrained ViT checkpoint size: {saved_path.stat().st_size / 1e6:.2f} MB")
        if not args.no_plot:
            utils.plot_loss_curves(pretrained_results)


if __name__ == "__main__":
    main()
