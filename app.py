"""Local web app that shows what the JEPA learned, next to an untrained copy.

How to run:  .venv/bin/python app.py     then open http://127.0.0.1:8110
Reads:       runs/app_data.pt, runs/results.json (made by evaluate.py) and data/ (CIFAR-10)
Serves:      docs/ (the page, shared with the online demo) and static/server_backend.js
Writes:      nothing. Uploaded images stay in memory and are discarded after the reply.

Runs on the CPU, so it does not take GPU memory from other services.
"""

import base64
import io
import json

import numpy
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional

from jepa.data import PROJECT_DIRECTORY, load_cifar10, normalise
from jepa.masking import sample_masks
from jepa.model import GRID_SIZE, IMAGE_SIZE, Jepa

HOST = "127.0.0.1"
PORT = 8110
MATCH_COUNT = 8
COMPARISON_COUNT = 99
LARGEST_UPLOAD_BYTES = 10 * 1024 * 1024
MODEL_NAMES = ("trained", "untrained")


class LoadedModel:
    """One JEPA with its classifier and the features of all training images."""

    def __init__(self, saved):
        self.jepa = Jepa().eval()
        self.jepa.load_state_dict(saved["model"])
        self.feature_mean = saved["feature_mean"]
        self.feature_scale = saved["feature_scale"]
        self.gallery = functional.normalize(saved["gallery"].float(), dim=1)
        self.probe = nn.Linear(len(self.feature_mean), 10)
        self.probe.load_state_dict(saved["probe"])


def image_to_data_url(image):
    """Convert a uint8 tensor (3, height, width) to a PNG the browser can show directly."""
    buffer = io.BytesIO()
    Image.fromarray(image.permute(1, 2, 0).numpy()).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def read_uploaded_image(contents):
    """Crop an uploaded picture to a square and shrink it to the size the model knows."""
    try:
        picture = Image.open(io.BytesIO(contents))
        picture = ImageOps.exif_transpose(picture).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "This file could not be read as an image.") from error
    picture = ImageOps.fit(picture, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    return torch.from_numpy(numpy.array(picture)).permute(2, 0, 1)


def classify_and_search(loaded, inputs):
    """Return class guesses and the most similar training images."""
    representation = loaded.jepa.target_encoder(inputs).mean(dim=1)
    features = (representation - loaded.feature_mean) / loaded.feature_scale
    probabilities = loaded.probe(features).softmax(dim=1)[0]
    best = probabilities.topk(3)
    guesses = []
    for probability, class_index in zip(best.values.tolist(), best.indices.tolist()):
        guesses.append({"label": class_names[class_index], "probability": probability})

    similarity = loaded.gallery @ functional.normalize(features, dim=1)[0]
    matches = []
    for image_index in similarity.topk(MATCH_COUNT).indices.tolist():
        label = class_names[train_labels[image_index]]
        matches.append({"image": image_to_data_url(train_images[image_index]), "label": label})
    return guesses, matches


def rank_hidden_block(loaded, inputs, visible, block_target):
    """Guess the first hidden block, then rank the true block among those of other images.

    inputs[0] is the chosen image and the rest are random test images. Rank 1 is a perfect
    match. A model that knows nothing gets a random rank between 1 and 100.
    """
    count = len(inputs)
    block = block_target[0, 0]
    predictions = loaded.jepa.predict_blocks(
        inputs, visible.expand(count, -1), block_target.expand(count, -1, -1)
    )
    predicted = predictions[:, 0, block].flatten(1)
    actual = loaded.jepa.encode_targets(inputs)[:, block].flatten(1)
    # Remove what all images share, so only image-specific content is compared
    predicted = functional.normalize(predicted - predicted.mean(dim=0), dim=1)
    actual = functional.normalize(actual - actual.mean(dim=0), dim=1)
    similarity = actual @ predicted[0]
    return int((similarity > similarity[0]).sum()) + 1


@torch.inference_mode()
def analyse(image):
    """Run both models on one uint8 image and build the reply for the page."""
    visible, targets = sample_masks(1)
    block_target = targets[:, :1]
    others = torch.randperm(len(test_images))[:COMPARISON_COUNT]
    group = torch.cat([image.unsqueeze(0), test_images[others]])
    inputs = normalise(group)

    reply = {
        "image": image_to_data_url(image),
        "grid_size": GRID_SIZE,
        "hidden_patches": (~visible[0]).nonzero().flatten().tolist(),
        "tested_block": block_target[0, 0].nonzero().flatten().tolist(),
        "models": {},
    }
    for name in MODEL_NAMES:
        guesses, matches = classify_and_search(models[name], inputs[:1])
        rank = rank_hidden_block(models[name], inputs, visible, block_target)
        reply["models"][name] = {"guesses": guesses, "matches": matches, "block_rank": rank}
    return reply


app_data = torch.load(PROJECT_DIRECTORY / "runs" / "app_data.pt", weights_only=True)
class_names = app_data["class_names"]
models = {name: LoadedModel(app_data[name]) for name in MODEL_NAMES}
train_images, train_labels, _ = load_cifar10(is_training_split=True)
test_images, test_labels, _ = load_cifar10(is_training_split=False)
app = FastAPI(title="JEPA proof of concept")


@app.get("/backend.js")
def show_server_backend():
    """Give the shared page the version that asks this server, not the in-browser one."""
    return FileResponse(PROJECT_DIRECTORY / "static" / "server_backend.js")


@app.get("/api/results")
def show_results():
    return json.loads((PROJECT_DIRECTORY / "runs" / "results.json").read_text())


@app.get("/api/samples")
def show_samples():
    """Return 12 random test images, which the model never saw in training."""
    samples = []
    for index in torch.randperm(len(test_images))[:12].tolist():
        label = class_names[test_labels[index]]
        samples.append({"index": index, "image": image_to_data_url(test_images[index]), "label": label})
    return samples


@app.get("/api/analyse/{index}")
def analyse_test_image(index: int):
    if not 0 <= index < len(test_images):
        raise HTTPException(404, "There is no test image with that number.")
    reply = analyse(test_images[index])
    reply["true_label"] = class_names[test_labels[index]]
    return reply


@app.post("/api/analyse")
async def analyse_upload(request: Request):
    """The request body is the image file itself."""
    contents = bytearray()
    async for chunk in request.stream():
        contents.extend(chunk)
        if len(contents) > LARGEST_UPLOAD_BYTES:
            raise HTTPException(413, "Please use an image smaller than 10 MB.")
    return analyse(read_uploaded_image(bytes(contents)))


# The page itself is shared with the online demo. This must come after the routes above,
# because the first match wins and this one matches everything.
app.mount("/", StaticFiles(directory=PROJECT_DIRECTORY / "docs", html=True))


if __name__ == "__main__":
    # Measured on this 24-core CPU: 12 threads is 3x faster than 4, and more does not help
    torch.set_num_threads(12)
    uvicorn.run(app, host=HOST, port=PORT)
