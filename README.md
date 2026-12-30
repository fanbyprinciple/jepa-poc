<div align="center">

# JEPA Proof of Concept

**A small image JEPA that learns to see without labels, and a web app that checks whether it really did.**

[Demo](#demo) ·
[Results](#results) ·
[Quick start](#quick-start) ·
[How it works](#how-it-works) ·
[Limitations](#limitations)

![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab?logo=python&logoColor=white)
![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-ee4c2c?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/app-FastAPI-009688?logo=fastapi&logoColor=white)
![CIFAR-10 linear probe 72.6%](https://img.shields.io/badge/CIFAR--10%20linear%20probe-72.6%25-08705f)

</div>

<!-- explain-full:start -->
## What it does

This project trains a small **JEPA** (Joint-Embedding Predictive Architecture) on pictures. The network
sees an image with parts hidden and predicts what the hidden parts *mean* (their representation), not
their pixels. Training uses no labels.

A local web page then runs the trained network beside an identical copy that was never trained. If both
did equally well, the training would have achieved nothing.

- **Test any image.** Pick one the model has never seen, or upload your own.
- **See what was hidden.** The page shows the masked image and the block the model must identify.
- **Compare fairly.** Class guesses, similar images and the hidden-block test, trained and untrained side by side.
- **Runs locally.** The app uses the CPU, and uploads never leave your computer.

## Demo

![The app scoring three unseen images. The trained JEPA and the untrained copy each show their class guesses, hidden-block rank and most similar training images.](assets/demo.gif)

[Watch the full-quality video](assets/demo.mp4) (33 seconds). It is one unedited session with the running
app, and it includes a mistake: the trained model calls a ship an automobile.

## Results

Scores on the 10,000 CIFAR-10 test images, which were not used in training:

| Test | Trained JEPA | Untrained copy | Raw pixels | Guessing |
|---|:---:|:---:|:---:|:---:|
| Names the object (linear classifier on frozen features) | **72.6%** | 43.6% | 40.3% | 10% |
| Similar images share its class (20 nearest neighbours) | **67.1%** | 32.8% | 43.4% | 10% |
| Matches a hidden block to its image, out of 100 | **99.4%** | 2.0% | - | 1% |

One run of 100 epochs, about 33 minutes on one RTX 3090.

<a name="how-to-run"></a>
## Quick start

You need Linux, an NVIDIA GPU with about 10 GB of free memory for training, and
[uv](https://docs.astral.sh/uv/).

**1. Install**

```sh
git clone https://github.com/fanbyprinciple/jepa-poc.git
cd jepa-poc
uv venv --python 3.11 .venv
UV_HTTP_TIMEOUT=900 uv pip install --index-strategy unsafe-best-match -p .venv/bin/python -r requirements.txt
```

**2. Train and score.** Trained weights are not in this repository. CIFAR-10 (170 MB) downloads by itself.

```sh
.venv/bin/python train.py --epochs 100
.venv/bin/python evaluate.py
```

If training is interrupted, run the same command again to resume. To start over, move
`runs/checkpoint.pt` away first.

**3. Open the app** at <http://127.0.0.1:8110>

```sh
.venv/bin/python app.py
```

**Run the tests**

```sh
.venv/bin/python -m pytest -q tests
```

<a name="architecture"></a>
## How it works

```mermaid
flowchart TD
    cifar[("CIFAR-10 images")]

    subgraph Training["train.py (GPU, no labels)"]
        mask["Hide 4 blocks (masking.py)"]
        context["Context encoder: visible patches only"]
        predictor["Predictor: guesses the hidden blocks"]
        target["Target encoder: whole image"]
        loss["Loss: guess vs target"]
    end

    checkpoint[("runs/checkpoint.pt")]
    evaluate["evaluate.py: trained vs untrained vs raw pixels"]
    results[("runs/results.json + app_data.pt")]
    app["app.py: FastAPI on 127.0.0.1:8110 (CPU)"]
    browser["Browser page (static/index.html)"]

    cifar --> mask
    mask -->|visible patches| context
    context --> predictor
    predictor -->|predicted representations| loss
    cifar -->|full image| target
    target -->|true representations| loss
    loss -->|gradients| context
    loss -->|gradients| predictor
    context -.->|slow moving average| target
    target --> checkpoint
    checkpoint --> evaluate
    cifar --> evaluate
    evaluate --> results
    results --> app
    cifar --> app
    app <-->|JSON| browser
```

- **Masking.** A 32×32 image becomes an 8×8 grid of patches. Four rectangular blocks are hidden. A test
  checks that changing hidden pixels cannot change a prediction.
- **Networks.** The encoders are Vision Transformers with 6 blocks and 384 dimensions (10.7 million
  parameters). The predictor has 4 blocks and 192 dimensions.
- **Avoiding collapse.** If every image got the same representation, prediction would be perfect and
  useless. The target encoder therefore gets no gradients and slowly follows the context encoder. The
  training log records feature spread, which would fall to about 0 in a collapse. It ended at 0.81.
- **The loss is a poor progress signal.** It rose from 0.10 to 0.14 between epochs 10 and 100, while
  nearest-neighbour accuracy on held-out images rose from 45% to 68%.
<!-- explain-full:end -->

## Project structure

```text
jepa/
  model.py       the context encoder, target encoder and predictor
  masking.py     chooses the hidden blocks
  data.py        loads CIFAR-10, crops and flips
  measure.py     classifier, nearest neighbours, collapse and hidden-block tests
train.py         trains without labels, saves checkpoints
evaluate.py      compares trained, untrained and raw pixels
app.py           the local web app
static/          the app's page
tests/           checks for leaks, masks and gradients
```

## Limitations

- This is one run with one random seed on tiny 32×32 images. It shows the method works, not how good it
  can get.
- The JEPA learned without labels, but the small classifier on top of it was trained with labels.
- The hidden-block test is easier than it sounds. Colour and texture near the block help, and the target
  encoder sees the whole image. The first two tests are the stronger evidence.
- The app knows only the 10 CIFAR-10 classes and always picks one, whatever you upload.

## References

- Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (I-JEPA), 2023. This is a small independent implementation of the idea, not the authors' code.
- LeCun, [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf), 2022.
- Krizhevsky, [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), 2009.
