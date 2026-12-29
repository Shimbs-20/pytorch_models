"""01 - PyTorch Fundamentals (optimized from Practice1.py / ZTM Section 00).

Covers tensor creation, device placement, dtypes, arithmetic/matrix ops,
aggregations, reshaping/stacking/squeezing/permuting, and reproducibility.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_going_modular.utils import get_device, set_seeds


def demo_tensor_basics(device: torch.device) -> None:
    """Demonstrate scalars, vectors, matrices, 3D tensors, dtypes, and devices."""
    print(f"PyTorch version: {torch.__version__} | Device: {device}")

    scalar = torch.tensor(2)
    t1 = torch.tensor([2, 2, 3])
    t2 = torch.tensor([4, 5, 6])
    print(f"Scalar: {scalar} (ndim={scalar.ndim})")
    print(f"t1 + t2 = {t1 + t2} (shape={t1.shape}, ndim={t1.ndim})")

    matrix = torch.tensor(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
        dtype=torch.float32,
        device=device,
    )
    tensor_3d = torch.tensor(
        [[[1, 2, 3], [4, 5, 6], [7, 8, 9]]],
        dtype=torch.float16,
        device=device,
    )
    product = tensor_3d * matrix.to(dtype=tensor_3d.dtype)
    print(f"Matrix shape={matrix.shape}, device={matrix.device}, [0][0]={matrix[0, 0]}")
    print(f"3D tensor shape={tensor_3d.shape}, dtype={tensor_3d.dtype}")
    print(f"Broadcasted element-wise product:\n{product}\n")


def demo_creation_and_math() -> None:
    """Demonstrate random, zeros, ones, arange, and matrix multiplication ops."""
    rand_3d = torch.rand(6, 4, 8)
    rand_img = torch.rand(size=(3, 224, 224))
    zeros = torch.zeros(size=(3, 5, 5))
    ones = torch.ones(size=(3, 5, 5))

    print(f"Random 3D shape: {rand_3d.shape} | Image tensor shape: {rand_img.shape}")
    print(f"Zeros sum: {zeros.sum().item()} | Ones sum: {ones.sum().item()}")

    scaled = torch.mul(ones, 10)
    added = torch.add(ones, ones, alpha=0.5)
    mat_prod = torch.matmul(ones, scaled)
    elem_prod = ones * scaled
    seq = torch.arange(start=0, end=15, step=2)

    print(f"add(alpha=0.5) mean: {added.mean().item():.2f}")
    print(f"matmul shape: {mat_prod.shape} | elementwise shape: {elem_prod.shape}")
    print(f"arange(0, 15, 2): {seq}\n")


def demo_aggregations() -> None:
    """Demonstrate min, max, mean, sum, argmin, and argmax."""
    x = torch.arange(0, 100, 10)
    print(f"Tensor: {x}")
    print(f"Min: {x.min().item()} (idx={x.argmin().item()})")
    print(f"Max: {x.max().item()} (idx={x.argmax().item()})")
    print(f"Mean: {x.float().mean().item():.1f} | Sum: {x.sum().item()}\n")


def demo_shape_manipulation() -> None:
    """Demonstrate reshape, view, stack, unsqueeze, squeeze, and permute."""
    x = torch.arange(1, 10)
    print(f"Reshaped (3x3):\n{x.reshape(3, 3)}")

    z = torch.arange(1, 5).view(2, 2)
    print(f"View (2x2):\n{z}")

    t1 = torch.tensor([1, 2, 3])
    t2 = torch.tensor([4, 5, 6])
    print(f"Stacked dim=0 shape: {torch.stack([t1, t2], dim=0).shape}")
    print(f"Stacked dim=1 shape: {torch.stack([t1, t2], dim=1).shape}")

    img_gray = torch.rand(28, 28)
    img_batched = img_gray.unsqueeze(dim=0)
    print(f"Unsqueezed shape: {img_batched.shape}")

    squeezed = torch.zeros(1, 28, 1, 28).squeeze()
    print(f"Squeezed (1, 28, 1, 28) -> {squeezed.shape}")

    image_hwc = torch.rand(224, 112, 3)
    image_chw = image_hwc.permute(2, 0, 1)
    print(f"Permuted HWC {image_hwc.shape} -> CHW {image_chw.shape}\n")


def demo_reproducibility(seed: int = 42) -> None:
    """Show deterministic tensor generation with manual seeds."""
    a = torch.rand(3, 4)
    b = torch.rand(3, 4)
    print(f"Unseeded equal? {torch.equal(a, b)}")

    set_seeds(seed)
    c = torch.rand(3, 4)
    set_seeds(seed)
    d = torch.rand(3, 4)
    print(f"Seeded ({seed}) equal? {torch.equal(c, d)}")


def main() -> None:
    device = get_device()
    demo_tensor_basics(device)
    demo_creation_and_math()
    demo_aggregations()
    demo_shape_manipulation()
    demo_reproducibility()


if __name__ == "__main__":
    main()
