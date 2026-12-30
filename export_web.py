"""Converts the trained and untrained models into small files that run in a web browser.

How to run:  .venv/bin/python export_web.py        (after evaluate.py; runs on the CPU)
Reads:       runs/app_data.pt, runs/results.json and data/ (CIFAR-10)
Writes:      docs/models/ (network files, image features, sample images and settings)

The weights are stored as 8-bit integers, which makes the files about four times smaller. The
browser turns them back into ordinary numbers before calculating. Rounding the calculations too
would be faster, but it cut the untrained copy from 43% to 24% and made the comparison unfair.
check_web.py measures how much accuracy the small files lose.
"""

import json
import tempfile
from pathlib import Path

import numpy
import onnx
import torch
from onnx import helper, numpy_helper
from PIL import Image
from torch import nn
from torch.nn import functional

from jepa.data import CHANNEL_MEAN, CHANNEL_SPREAD, PROJECT_DIRECTORY, load_cifar10, normalise
from jepa.model import PATCH_COUNT, Jepa

OUTPUT_DIRECTORY = PROJECT_DIRECTORY / "docs" / "models"
GALLERY_COUNT = 2000
SAMPLE_COUNT = 120
COMPARISON_COUNT = 99
SHEET_COLUMNS = 50
# Smaller weights stay at full precision, because shrinking them saves almost nothing
SMALLEST_COMPRESSED_WEIGHT = 10_000


class ContextAndPredictor(nn.Module):
    """The visible patches go in; the predicted representation of one hidden block comes out."""

    def __init__(self, jepa):
        super().__init__()
        self.context_encoder = jepa.context_encoder
        self.predictor = jepa.predictor

    def forward(self, images, visible, target):
        return self.predictor(self.context_encoder(images, visible), visible, target)


def compress_weights(network):
    """Replace each large weight matrix with 8-bit integers and a step that restores its size."""
    restore_steps = []
    for weight in list(network.graph.initializer):
        values = numpy_helper.to_array(weight)
        is_large_matrix = values.ndim == 2 and values.size >= SMALLEST_COMPRESSED_WEIGHT
        if not is_large_matrix or values.dtype != numpy.float32:
            continue

        # Each column gets its own scale, so one large value cannot blur the whole matrix
        scale = numpy.maximum(numpy.abs(values).max(axis=0) / 127, 1e-12).astype(numpy.float32)
        integers = numpy.round(values / scale).astype(numpy.int8)

        name = weight.name
        network.graph.initializer.remove(weight)
        network.graph.initializer.append(numpy_helper.from_array(integers, name + "_int8"))
        network.graph.initializer.append(numpy_helper.from_array(scale, name + "_scale"))
        restore_steps.append(
            helper.make_node("DequantizeLinear", [name + "_int8", name + "_scale"], [name], axis=1)
        )

    # ONNX requires each value to be created before it is used, so these steps go first
    original_steps = list(network.graph.node)
    del network.graph.node[:]
    network.graph.node.extend(restore_steps + original_steps)


def export_network(network, example_inputs, input_names, file_name):
    """Write one network as an ONNX file with 8-bit weights."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        full_size_path = Path(temporary_directory) / "full_size.onnx"
        torch.onnx.export(
            network,
            example_inputs,
            str(full_size_path),
            input_names=input_names,
            output_names=["output"],
            opset_version=17,
            dynamo=False,
        )
        compressed = onnx.load(full_size_path)
    compress_weights(compressed)
    onnx.checker.check_model(compressed)
    onnx.save(compressed, OUTPUT_DIRECTORY / file_name)


def save_image_sheet(images, path):
    """Save many 32x32 images as one PNG grid, which loads faster than separate files."""
    row_count = -(-len(images) // SHEET_COLUMNS)
    sheet = numpy.zeros((row_count * 32, SHEET_COLUMNS * 32, 3), dtype=numpy.uint8)
    for index, image in enumerate(images.permute(0, 2, 3, 1).numpy()):
        top = index // SHEET_COLUMNS * 32
        left = index % SHEET_COLUMNS * 32
        sheet[top : top + 32, left : left + 32] = image
    Image.fromarray(sheet).save(path, optimize=True)


def save_as_int8(values, path):
    """Save numbers as 8-bit integers. Return the scale that restores the original size."""
    scale = values.abs().max().item() / 127
    (values / scale).round().to(torch.int8).numpy().tofile(path)
    return scale


@torch.inference_mode()
def export_model(name, saved, gallery_indices, comparison_inputs):
    """Write everything the browser needs for one model. Return its settings."""
    jepa = Jepa().eval()
    jepa.load_state_dict(saved["model"])

    example_image = torch.zeros(1, 3, 32, 32)
    example_mask = torch.ones(1, PATCH_COUNT, dtype=torch.bool)
    export_network(jepa.target_encoder, (example_image,), ["images"], f"{name}_encoder.onnx")
    export_network(
        ContextAndPredictor(jepa),
        (example_image, example_mask, example_mask),
        ["images", "visible", "target"],
        f"{name}_predictor.onnx",
    )

    gallery = functional.normalize(saved["gallery"][gallery_indices].float(), dim=1)
    comparison = jepa.encode_targets(comparison_inputs)
    return {
        "gallery_scale": save_as_int8(gallery, OUTPUT_DIRECTORY / f"{name}_gallery.bin"),
        "comparison_scale": save_as_int8(comparison, OUTPUT_DIRECTORY / f"{name}_comparison.bin"),
        "feature_mean": saved["feature_mean"].tolist(),
        "feature_scale": saved["feature_scale"].tolist(),
        "probe_weight": saved["probe"]["weight"].flatten().tolist(),
        "probe_bias": saved["probe"]["bias"].tolist(),
    }


def main():
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    app_data = torch.load(PROJECT_DIRECTORY / "runs" / "app_data.pt", weights_only=True)
    train_images, train_labels, class_names = load_cifar10(is_training_split=True)
    test_images, test_labels, _ = load_cifar10(is_training_split=False)

    # Random but repeatable choices. Samples and comparison images never overlap.
    generator = torch.Generator().manual_seed(0)
    gallery_indices = torch.randperm(len(train_images), generator=generator)[:GALLERY_COUNT]
    test_order = torch.randperm(len(test_images), generator=generator)
    sample_indices = test_order[:SAMPLE_COUNT]
    comparison_indices = test_order[SAMPLE_COUNT : SAMPLE_COUNT + COMPARISON_COUNT]

    settings = {
        "class_names": class_names,
        "channel_mean": CHANNEL_MEAN,
        "channel_spread": CHANNEL_SPREAD,
        "sheet_columns": SHEET_COLUMNS,
        "gallery_labels": train_labels[gallery_indices].tolist(),
        "sample_labels": test_labels[sample_indices].tolist(),
        "sample_test_indices": sample_indices.tolist(),
        "comparison_test_indices": comparison_indices.tolist(),
        "results": json.loads((PROJECT_DIRECTORY / "runs" / "results.json").read_text()),
        "models": {},
    }
    comparison_inputs = normalise(test_images[comparison_indices])
    for name in ("trained", "untrained"):
        settings["models"][name] = export_model(
            name, app_data[name], gallery_indices, comparison_inputs
        )
    save_image_sheet(train_images[gallery_indices], OUTPUT_DIRECTORY / "gallery.png")
    save_image_sheet(test_images[sample_indices], OUTPUT_DIRECTORY / "samples.png")
    (OUTPUT_DIRECTORY / "settings.json").write_text(json.dumps(settings))


if __name__ == "__main__":
    main()
