"""Trains the JEPA on CIFAR-10 images without using their labels.

How to run:  .venv/bin/python train.py --epochs 200
             Run the same command again to resume after an interruption.
Reads:       data/ (CIFAR-10)
Writes:      runs/checkpoint.pt (after every 5th epoch) and runs/training_log.csv
"""

import argparse
import math
import os
import time

import torch

from jepa.data import PROJECT_DIRECTORY, load_cifar10, normalise, random_crop_and_flip
from jepa.masking import sample_masks
from jepa.measure import extract_features, feature_spread, nearest_neighbour_accuracy
from jepa.model import Jepa

CHECKPOINT_PATH = PROJECT_DIRECTORY / "runs" / "checkpoint.pt"
LOG_PATH = PROJECT_DIRECTORY / "runs" / "training_log.csv"
SAVE_EVERY_EPOCHS = 5
MEASURE_EVERY_EPOCHS = 10


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def learning_rate_at(progress, peak):
    """Rise linearly for the first 5% of training, then fall along a cosine curve."""
    warmup = 0.05
    if progress < warmup:
        return peak * progress / warmup
    remaining = (progress - warmup) / (1.0 - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * remaining))


def momentum_at(progress):
    """The target encoder follows more and more slowly: 0.996 at the start, 1.0 at the end."""
    return 0.996 + 0.004 * progress


def save_checkpoint(model, optimiser, next_epoch, total_epochs):
    """Write to a temporary file first, so a power cut cannot leave a half-written checkpoint."""
    temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")
    contents = {
        "model": model.state_dict(),
        "optimiser": optimiser.state_dict(),
        "next_epoch": next_epoch,
        "total_epochs": total_epochs,
    }
    with open(temporary_path, "wb") as checkpoint_file:
        torch.save(contents, checkpoint_file)
        checkpoint_file.flush()
        os.fsync(checkpoint_file.fileno())
    temporary_path.replace(CHECKPOINT_PATH)


def load_checkpoint(model, optimiser, total_epochs, device):
    """Return the epoch to start from (0 when there is no checkpoint)."""
    if not CHECKPOINT_PATH.exists():
        return 0
    contents = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    if contents["total_epochs"] != total_epochs:
        raise SystemExit(
            f"{CHECKPOINT_PATH} was made with --epochs {contents['total_epochs']}. "
            "Use the same value to resume, or move that file away to start again."
        )
    model.load_state_dict(contents["model"])
    optimiser.load_state_dict(contents["optimiser"])
    print(f"Resuming at epoch {contents['next_epoch']}", flush=True)
    return contents["next_epoch"]


def train_one_epoch(model, optimiser, images, epoch, arguments):
    """Return the average loss of the epoch."""
    device = images.device
    step_count = len(images) // arguments.batch_size
    order = torch.randperm(len(images), device=device)
    loss_sum = torch.zeros((), device=device)

    for step in range(step_count):
        progress = (epoch + step / step_count) / arguments.epochs
        for group in optimiser.param_groups:
            group["lr"] = learning_rate_at(progress, arguments.learning_rate)

        start = step * arguments.batch_size
        indices = order[start : start + arguments.batch_size]
        batch = random_crop_and_flip(normalise(images[indices]))
        visible, targets = sample_masks(len(batch), device)

        # bfloat16 halves memory use and is faster; it needs no loss scaling
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(batch, visible, targets)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimiser.step()
        model.update_target_encoder(momentum_at(progress))
        loss_sum += loss.detach()

    return loss_sum.item() / step_count


def measure_progress(model, train_images, train_labels, held_out_images, held_out_labels):
    """Labels are used only here, to report progress. They never influence the training."""
    device = train_images.device
    train_features = extract_features(model.target_encoder, train_images, device)
    held_out_features = extract_features(model.target_encoder, held_out_images, device)
    accuracy = nearest_neighbour_accuracy(
        train_features, train_labels, held_out_features, held_out_labels
    )
    return accuracy, feature_spread(held_out_features)


def append_log(line):
    with open(LOG_PATH, "a") as log_file:
        log_file.write(line + "\n")


def main():
    arguments = parse_arguments()
    CHECKPOINT_PATH.parent.mkdir(exist_ok=True)
    torch.manual_seed(0)
    device = torch.device(arguments.device)

    images, labels, _ = load_cifar10(is_training_split=True)
    images = images.to(device)
    labels = labels.to(device)
    # Progress is measured on the last 5,000 training images; the test set stays untouched
    held_out_images, held_out_labels = images[45000:], labels[45000:]
    reference_images, reference_labels = images[:45000], labels[:45000]

    model = Jepa().to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimiser = torch.optim.AdamW(trainable, betas=(0.9, 0.95), weight_decay=0.05)
    first_epoch = load_checkpoint(model, optimiser, arguments.epochs, device)
    if first_epoch == 0:
        LOG_PATH.write_text("epoch,loss,seconds,neighbour_accuracy,feature_spread\n")

    for epoch in range(first_epoch, arguments.epochs):
        start_time = time.time()
        # Training on images 0-44,999 only keeps the progress measurement honest
        loss = train_one_epoch(model, optimiser, reference_images, epoch, arguments)
        seconds = time.time() - start_time

        finished_epochs = epoch + 1
        is_last = finished_epochs == arguments.epochs
        accuracy_text, spread_text = "", ""
        if finished_epochs % MEASURE_EVERY_EPOCHS == 0 or epoch == 0 or is_last:
            accuracy, spread = measure_progress(
                model, reference_images, reference_labels, held_out_images, held_out_labels
            )
            accuracy_text, spread_text = f"{accuracy:.4f}", f"{spread:.4f}"
        line = f"{finished_epochs},{loss:.5f},{seconds:.1f},{accuracy_text},{spread_text}"
        append_log(line)
        print(line, flush=True)

        if finished_epochs % SAVE_EVERY_EPOCHS == 0 or is_last:
            save_checkpoint(model, optimiser, finished_epochs, arguments.epochs)


if __name__ == "__main__":
    main()
