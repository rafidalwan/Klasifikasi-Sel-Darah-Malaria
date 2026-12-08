"""Shared preprocessing + model definition.

Imported by both training (ml/train.py) and inference (app/inference.py) so the
exact same transform is applied in both places (PRD section 9).
"""
import numpy as np
import torch
from PIL import Image
from torch import nn

CLASSES = ["Uninfected", "Parasitized"]  # index 1 is the positive class
IMAGE_SIZE = 64


def to_square_uint8(img: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    """RGB -> pad to square with black (the dataset background) -> resize. Returns HxWx3 uint8."""
    img = img.convert("RGB")
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return np.array(canvas.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def normalize(batch_uint8: torch.Tensor, mean, std) -> torch.Tensor:
    """NHWC uint8 -> NCHW float32 normalized with per-channel mean/std (computed on train split)."""
    x = batch_uint8.permute(0, 3, 1, 2).float() / 255.0
    m = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - m) / s


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class MalariaCNN(nn.Module):
    """Small VGG-style CNN (~1.2M params); CPU inference is a few milliseconds per image."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, 128), _block(128, 192))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(192, num_classes))

    def forward(self, x):
        return self.head(self.features(x))
