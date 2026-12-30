"""Chooses which image patches are hidden and which stay visible.

What it does: picks several rectangular target blocks per image. Everything outside the
blocks is the visible context.
How to run: this file is a library, used by train.py, evaluate.py and app.py.
Reads and writes: nothing.
"""

import torch

from jepa.model import GRID_SIZE

BLOCK_COUNT = 4
# (height, width) in patches. Each covers about 14-19% of the 8x8 grid, as in the I-JEPA paper.
BLOCK_SHAPES = [(3, 3), (3, 4), (4, 3), (2, 5), (5, 2)]


def sample_masks(image_count, device="cpu", generator=None):
    """Return (visible, targets) boolean masks.

    visible: (image, patch)         True where the context encoder may look
    targets: (image, block, patch)  True where the predictor must guess
    """
    # One block shape per batch, but an independent position for every block
    shape_index = torch.randint(len(BLOCK_SHAPES), (1,), generator=generator).item()
    height, width = BLOCK_SHAPES[shape_index]

    position_shape = (image_count, BLOCK_COUNT, 1)
    top = torch.randint(GRID_SIZE - height + 1, position_shape, generator=generator)
    left = torch.randint(GRID_SIZE - width + 1, position_shape, generator=generator)

    grid_positions = torch.arange(GRID_SIZE).view(1, 1, GRID_SIZE)
    inside_rows = (grid_positions >= top) & (grid_positions < top + height)
    inside_columns = (grid_positions >= left) & (grid_positions < left + width)

    # A patch is in the block when both its row and its column are inside
    targets = (inside_rows[:, :, :, None] & inside_columns[:, :, None, :]).flatten(2)
    visible = ~targets.any(dim=1)
    return visible.to(device), targets.to(device)
