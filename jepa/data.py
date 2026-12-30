"""Loads CIFAR-10 and prepares images for the networks.

What it does: loads the dataset into memory, normalises it, and applies random crops/flips.
How to run: this file is a library, used by train.py, evaluate.py and app.py.
Reads: data/ (downloads CIFAR-10 there on first use, about 170 MB). Writes: only that download.
"""

from pathlib import Path

import torch
from torch.nn import functional
from torchvision.datasets import CIFAR10

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
DATA_DIRECTORY = PROJECT_DIRECTORY / "data"

# Average colour and colour spread (red, green, blue) of the CIFAR-10 training images
CHANNEL_MEAN = (0.4914, 0.4822, 0.4465)
CHANNEL_SPREAD = (0.2470, 0.2435, 0.2616)


def load_cifar10(is_training_split):
    """Return (images, labels, class_names). Images are uint8, shape (count, 3, 32, 32)."""
    dataset = CIFAR10(DATA_DIRECTORY, train=is_training_split, download=True)
    images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor(dataset.targets)
    return images, labels, dataset.classes


def normalise(images):
    """Convert uint8 images (0-255) to floats centred on zero."""
    mean = torch.tensor(CHANNEL_MEAN, device=images.device).view(1, 3, 1, 1)
    spread = torch.tensor(CHANNEL_SPREAD, device=images.device).view(1, 3, 1, 1)
    return (images.float() / 255.0 - mean) / spread


def random_crop_and_flip(images, smallest_area=0.3):
    """Zoom into a random region of each image and mirror half of them."""
    image_count = images.shape[0]
    device = images.device

    area = torch.empty(image_count, device=device).uniform_(smallest_area, 1.0)
    zoom = area.sqrt()
    largest_shift = 1.0 - zoom
    shift_x = (torch.rand(image_count, device=device) * 2 - 1) * largest_shift
    shift_y = (torch.rand(image_count, device=device) * 2 - 1) * largest_shift
    mirror = torch.where(torch.rand(image_count, device=device) < 0.5, -1.0, 1.0)

    # affine_grid expects one 2x3 matrix per image: scale on the diagonal, shift in column 3
    matrices = torch.zeros(image_count, 2, 3, device=device)
    matrices[:, 0, 0] = zoom * mirror
    matrices[:, 1, 1] = zoom
    matrices[:, 0, 2] = shift_x
    matrices[:, 1, 2] = shift_y

    sampling_grid = functional.affine_grid(matrices, images.shape, align_corners=False)
    return functional.grid_sample(
        images, sampling_grid, padding_mode="reflection", align_corners=False
    )
