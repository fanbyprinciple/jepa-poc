"""Answers the question "did the JEPA learn anything?" and prepares the files the app needs.

How to run:  .venv/bin/python evaluate.py
Reads:       runs/checkpoint.pt and data/ (CIFAR-10)
Writes:      runs/results.json (the scores) and runs/app_data.pt (weights and image features)

The trained encoder is compared with raw pixels and with an identical, untrained encoder.
All three get the same tests. The 10,000 test images were never used during training.
"""

import argparse
import json

import torch

from jepa.data import PROJECT_DIRECTORY, load_cifar10, normalise
from jepa.measure import (
    extract_features,
    feature_spread,
    hidden_block_matching,
    nearest_neighbour_accuracy,
    probe_accuracy,
    standardise,
    train_linear_probe,
)
from jepa.model import Jepa

RUNS_DIRECTORY = PROJECT_DIRECTORY / "runs"
UNTRAINED_SEED = 123


def score_features(train_features, train_labels, test_features, test_labels):
    """Return (scores, probe) for one kind of image feature."""
    train_scaled, test_scaled = standardise(train_features, test_features)
    torch.manual_seed(0)
    probe = train_linear_probe(train_scaled, train_labels)
    scores = {
        "linear_probe_accuracy": probe_accuracy(probe, test_scaled, test_labels),
        "nearest_neighbour_accuracy": nearest_neighbour_accuracy(
            train_scaled, train_labels, test_scaled, test_labels
        ),
        "feature_spread": feature_spread(test_features),
    }
    return scores, probe


def evaluate_model(model, train_images, train_labels, test_images, test_labels, device):
    """Score one JEPA and collect what the app needs to run it."""
    encoder = model.target_encoder
    train_features = extract_features(encoder, train_images, device)
    test_features = extract_features(encoder, test_images, device)
    scores, probe = score_features(train_features, train_labels, test_features, test_labels)
    scores["hidden_block_matching"] = hidden_block_matching(model, test_images, device)

    app_data = {
        "model": {name: value.cpu() for name, value in model.state_dict().items()},
        "probe": {name: value.cpu() for name, value in probe.state_dict().items()},
        "feature_mean": train_features.mean(dim=0).cpu(),
        "feature_scale": (train_features.std(dim=0) + 1e-6).cpu(),
        # Half precision is enough for similarity search and halves the file size
        "gallery": standardise(train_features, train_features)[0].half().cpu(),
    }
    return scores, app_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    device = torch.device(parser.parse_args().device)

    train_images, train_labels, class_names = load_cifar10(is_training_split=True)
    test_images, test_labels, _ = load_cifar10(is_training_split=False)
    train_labels, test_labels = train_labels.to(device), test_labels.to(device)

    checkpoint = torch.load(RUNS_DIRECTORY / "checkpoint.pt", map_location="cpu", weights_only=True)
    trained = Jepa()
    trained.load_state_dict(checkpoint["model"])
    torch.manual_seed(UNTRAINED_SEED)
    untrained = Jepa()

    results = {"epochs": checkpoint["next_epoch"], "scores": {}}
    app_data = {"class_names": class_names}
    for name, model in {"trained": trained, "untrained": untrained}.items():
        model = model.to(device).eval()
        scores, app_data[name] = evaluate_model(
            model, train_images, train_labels, test_images, test_labels, device
        )
        results["scores"][name] = scores

    train_pixels = normalise(train_images.to(device)).flatten(1)
    test_pixels = normalise(test_images.to(device)).flatten(1)
    results["scores"]["raw_pixels"], _ = score_features(
        train_pixels, train_labels, test_pixels, test_labels
    )

    (RUNS_DIRECTORY / "results.json").write_text(json.dumps(results, indent=2))
    torch.save(app_data, RUNS_DIRECTORY / "app_data.pt")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
