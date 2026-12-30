"""Measurements that show whether an encoder learned something useful.

What it does: extracts image features and scores them with nearest neighbours, a linear
classifier, a collapse check and a hidden-block matching test.
How to run: this file is a library, used by train.py, evaluate.py and app.py.
Reads and writes: nothing.
"""

import torch
from torch import nn
from torch.nn import functional

from jepa.data import normalise
from jepa.masking import sample_masks


@torch.no_grad()
def extract_features(encoder, images, device, batch_size=1000):
    """Return one feature vector per image: the average of its patch representations."""
    collected = []
    for batch in images.split(batch_size):
        representations = encoder(normalise(batch.to(device)))
        collected.append(representations.mean(dim=1).float())
    return torch.cat(collected)


def standardise(train_features, other_features):
    """Scale every channel to mean 0 and spread 1, using training statistics only."""
    mean = train_features.mean(dim=0)
    spread = train_features.std(dim=0) + 1e-6
    return (train_features - mean) / spread, (other_features - mean) / spread


def feature_spread(features):
    """Average channel spread of unit-length features, times sqrt(channels).

    About 0 means collapse (all images look the same). Healthy features are well above 0.
    """
    unit_features = functional.normalize(features, dim=1)
    return (unit_features.std(dim=0).mean() * features.shape[1] ** 0.5).item()


@torch.no_grad()
def nearest_neighbour_accuracy(train_features, train_labels, test_features, test_labels):
    """Label each test image by a vote of its 20 most similar training images."""
    neighbour_count = 20
    train_unit = functional.normalize(train_features, dim=1)
    test_unit = functional.normalize(test_features, dim=1)
    correct = 0
    for features, labels in zip(test_unit.split(1000), test_labels.split(1000)):
        neighbours = (features @ train_unit.T).topk(neighbour_count, dim=1).indices
        predictions = train_labels[neighbours].mode(dim=1).values
        correct += (predictions == labels).sum().item()
    return correct / len(test_labels)


def train_linear_probe(features, labels, class_count=10, epochs=40):
    """Train one linear layer on frozen features. Settings are fixed for every encoder."""
    probe = nn.Linear(features.shape[1], class_count).to(features.device)
    batch_size = 1000
    optimiser = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-3)
    total_steps = epochs * (len(features) // batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, total_steps)
    for _ in range(epochs):
        order = torch.randperm(len(features), device=features.device)
        for indices in order.split(batch_size):
            loss = functional.cross_entropy(probe(features[indices]), labels[indices])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
    return probe


@torch.no_grad()
def probe_accuracy(probe, features, labels):
    predictions = probe(features).argmax(dim=1)
    return (predictions == labels).float().mean().item()


@torch.no_grad()
def hidden_block_matching(model, images, device, group_size=100):
    """Test the predictor: can it tell which image a hidden block came from?

    For each image, one block is predicted from the visible patches. The prediction is compared
    with the true block of all images in the group, at the same position. Using the same
    position means that knowing the location alone cannot help. Chance is 1 / group_size.
    """
    generator = torch.Generator().manual_seed(0)
    correct = 0
    for batch in images.split(group_size):
        inputs = normalise(batch.to(device))
        # One mask shared by the whole group, so all compared blocks have the same position
        visible, targets = sample_masks(1, device, generator)
        visible = visible.expand(len(batch), -1)
        targets = targets[:, :1].expand(len(batch), -1, -1)
        block = targets[0, 0]

        predicted = model.predict_blocks(inputs, visible, targets)[:, 0, block].flatten(1)
        actual = model.encode_targets(inputs)[:, block].flatten(1)
        # Remove what all images share, so only image-specific content is compared
        predicted = functional.normalize(predicted - predicted.mean(dim=0), dim=1)
        actual = functional.normalize(actual - actual.mean(dim=0), dim=1)

        best_match = (predicted @ actual.T).argmax(dim=1)
        correct += (best_match == torch.arange(len(batch), device=device)).sum().item()
    return correct / len(images)
