"""Checks the parts of the JEPA that would silently ruin the experiment if wrong.

How to run:  .venv/bin/python -m pytest -q tests
Reads and writes: nothing. Runs on the CPU in a few seconds.
"""

import torch

from jepa.masking import BLOCK_COUNT, sample_masks
from jepa.model import PATCH_COUNT, PATCH_SIZE, Jepa


def hidden_pixels(visible):
    """Turn a patch mask into a pixel mask that is True on hidden pixels."""
    grid = visible.view(-1, 1, 8, 8)
    pixels = grid.repeat_interleave(PATCH_SIZE, dim=2).repeat_interleave(PATCH_SIZE, dim=3)
    return ~pixels


def test_masks_never_overlap_and_leave_context():
    for _ in range(50):
        visible, targets = sample_masks(64)
        assert targets.shape == (64, BLOCK_COUNT, PATCH_COUNT)
        assert not (visible[:, None] & targets).any()
        assert visible.sum(dim=1).min() >= PATCH_COUNT - 48


def test_hidden_pixels_cannot_influence_predictions():
    torch.manual_seed(0)
    model = Jepa().eval()
    images = torch.randn(4, 3, 32, 32)
    visible, targets = sample_masks(4)
    changed = torch.where(hidden_pixels(visible), torch.randn_like(images) * 5, images)

    original_prediction = model.predict_blocks(images, visible, targets)[targets]
    changed_prediction = model.predict_blocks(changed, visible, targets)[targets]
    assert torch.allclose(original_prediction, changed_prediction, atol=1e-5)


def test_visible_pixels_do_influence_predictions():
    torch.manual_seed(0)
    model = Jepa().eval()
    visible, targets = sample_masks(4)
    first = model.predict_blocks(torch.randn(4, 3, 32, 32), visible, targets)[targets]
    second = model.predict_blocks(torch.randn(4, 3, 32, 32), visible, targets)[targets]
    assert not torch.allclose(first, second, atol=1e-5)


def test_target_encoder_gets_no_gradient_but_follows_slowly():
    model = Jepa()
    visible, targets = sample_masks(4)
    model(torch.randn(4, 3, 32, 32), visible, targets).backward()
    assert all(parameter.grad is None for parameter in model.target_encoder.parameters())

    context_weight = model.context_encoder.blocks[0].mlp[0].weight
    target_weight = model.target_encoder.blocks[0].mlp[0].weight
    with torch.no_grad():
        context_weight.add_(1.0)
    before = target_weight.clone()
    model.update_target_encoder(momentum=0.9)
    assert torch.allclose(target_weight - before, torch.full_like(before, 0.1), atol=1e-5)
