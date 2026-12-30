"""Checks that the small browser files behave like the original models.

How to run:  .venv/bin/python check_web.py trained        (after export_web.py; runs on the CPU)
             .venv/bin/python check_web.py untrained
Reads:       docs/models/, runs/app_data.pt and data/ (CIFAR-10)
Writes:      nothing. Prints accuracy and agreement for both versions.
"""

import argparse
import json

import numpy
import onnxruntime
import torch

from jepa.data import PROJECT_DIRECTORY, load_cifar10, normalise
from jepa.masking import sample_masks
from jepa.model import Jepa

MODEL_DIRECTORY = PROJECT_DIRECTORY / "docs" / "models"
CLASSIFIER_IMAGES = 1000
BLOCK_IMAGES = 300


def open_network(file_name):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 8
    path = MODEL_DIRECTORY / file_name
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def classify(representation, settings):
    """Apply the saved linear classifier to one averaged representation."""
    mean = numpy.array(settings["feature_mean"])
    scale = numpy.array(settings["feature_scale"])
    weight = numpy.array(settings["probe_weight"]).reshape(10, -1)
    features = (representation.mean(axis=0) - mean) / scale
    return int((weight @ features + settings["probe_bias"]).argmax())


def block_rank(predicted, actual, comparison, block):
    """Rank the true block among the comparison images. Must match docs/worker.js."""
    candidates = numpy.concatenate([actual[None], comparison])[:, block].reshape(100, -1)
    centre = candidates.mean(axis=0)
    candidates = candidates - centre
    guess = predicted[block].reshape(-1) - centre
    similarity = candidates @ guess / numpy.linalg.norm(candidates, axis=1)
    return int((similarity > similarity[0]).sum()) + 1


@torch.inference_mode()
def check_model(name, all_settings, images, labels, jepa):
    settings = all_settings["models"][name]
    encoder = open_network(f"{name}_encoder.onnx")
    predictor = open_network(f"{name}_predictor.onnx")
    comparison = numpy.fromfile(MODEL_DIRECTORY / f"{name}_comparison.bin", dtype=numpy.int8)
    comparison = comparison.reshape(99, 64, 384) * settings["comparison_scale"]

    original_correct = web_correct = same_answer = 0
    ranks = []
    for index in range(CLASSIFIER_IMAGES):
        inputs = normalise(images[index : index + 1])
        web = encoder.run(None, {"images": inputs.numpy()})[0][0]
        original = jepa.target_encoder(inputs)[0].numpy()
        web_answer = classify(web, settings)
        original_answer = classify(original, settings)
        web_correct += web_answer == labels[index].item()
        original_correct += original_answer == labels[index].item()
        same_answer += web_answer == original_answer

        if index < BLOCK_IMAGES:
            visible, targets = sample_masks(1)
            target = targets[:, 0]
            predictor_inputs = {
                "images": inputs.numpy(),
                "visible": visible.numpy(),
                "target": target.numpy(),
            }
            predicted = predictor.run(None, predictor_inputs)[0][0]
            # The same normalisation as Jepa.encode_targets
            spread = numpy.sqrt(web.var(axis=1, keepdims=True) + 1e-5)
            actual = (web - web.mean(axis=1, keepdims=True)) / spread
            ranks.append(block_rank(predicted, actual, comparison, target[0].numpy()))

    print(f"{name}: original accuracy {original_correct / CLASSIFIER_IMAGES:.1%}, "
          f"browser accuracy {web_correct / CLASSIFIER_IMAGES:.1%}, "
          f"same answer {same_answer / CLASSIFIER_IMAGES:.1%}, "
          f"hidden block ranked first {ranks.count(1) / len(ranks):.1%}, "
          f"average rank {sum(ranks) / len(ranks):.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["trained", "untrained"])
    name = parser.parse_args().model

    torch.manual_seed(0)
    torch.set_num_threads(8)
    settings = json.loads((MODEL_DIRECTORY / "settings.json").read_text())
    app_data = torch.load(PROJECT_DIRECTORY / "runs" / "app_data.pt", weights_only=True)
    images, labels, _ = load_cifar10(is_training_split=False)

    # Leave out the comparison images, so no image is ever compared with itself
    keep = torch.ones(len(images), dtype=torch.bool)
    keep[settings["comparison_test_indices"]] = False
    images, labels = images[keep], labels[keep]

    jepa = Jepa().eval()
    jepa.load_state_dict(app_data[name]["model"])
    check_model(name, settings, images, labels, jepa)


if __name__ == "__main__":
    main()
