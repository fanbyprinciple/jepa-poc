<div align="center">

# JEPA Proof of Concept

**A small image JEPA that learns to see without labels, and a web app that checks whether it really did.**

**[Try it in your browser](https://fanbyprinciple.github.io/jepa-poc/)** ·
[Demo](#demo) ·
[Results](#results) ·
[How it works](#how-it-works) ·
[Quick start](#quick-start) ·
[Limitations](#limitations)

![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab?logo=python&logoColor=white)
![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-ee4c2c?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/app-FastAPI-009688?logo=fastapi&logoColor=white)
![CIFAR-10 linear probe 72.6%](https://img.shields.io/badge/CIFAR--10%20linear%20probe-72.6%25-08705f)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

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
- **Runs on your device.** The [online demo](https://fanbyprinciple.github.io/jepa-poc/) runs the models inside your browser, and the local app
  uses your CPU. Either way, uploads never leave your computer.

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

## How it works

Imagine a photo of a dog with a sticky note covering its legs. You can't see the legs, but you know
roughly what is under the note: legs, probably standing on grass. You don't know the exact position of
every hair, and you don't need to. You understood the picture.

JEPA learns by playing that game millions of times:

1. **Cover parts of a picture.** Four rectangular blocks are hidden.
2. **Guess what is underneath.** The network describes the *idea* of the hidden part, not its exact colours.
3. **Check the guess.** A second network, which sees the whole picture, gives its own description.
4. **Adjust and repeat.** The closer the two descriptions, the better. Over many pictures, the network
   has to learn what things look like and which parts belong together.

Nobody tells it "this is a dog" while it learns. Afterwards, a very simple classifier is shown labelled
examples and learns to read the network's descriptions. If that works well, the descriptions must contain
something meaningful.

**How do we know it really learned?** The same test is given to an identical network that skipped the
training. It names 43.6% of the images correctly, and the trained one names 72.6%. The difference is what
the guessing game taught it.

<a name="how-to-run"></a>
## Quick start

To just try it, open the [online demo](https://fanbyprinciple.github.io/jepa-poc/). The steps below run it on your own computer.

You need Linux and [uv](https://docs.astral.sh/uv/). Training also needs an NVIDIA GPU with about 10 GB of
free memory. CIFAR-10 (170 MB) downloads by itself.

**1. Install**

```sh
git clone https://github.com/fanbyprinciple/jepa-poc.git
cd jepa-poc
uv venv --python 3.11 .venv
UV_HTTP_TIMEOUT=900 uv pip install --index-strategy unsafe-best-match -p .venv/bin/python -r requirements.txt
```

**2. Get the trained model.** Either download it (264 MB), with no GPU needed:

```sh
mkdir -p runs
curl -L -o runs/app_data.pt https://github.com/fanbyprinciple/jepa-poc/releases/download/v1.0.0/app_data.pt
curl -L -o runs/results.json https://github.com/fanbyprinciple/jepa-poc/releases/download/v1.0.0/results.json
```

or train and score it yourself:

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

**Rebuild the online demo** after training a new model:

```sh
.venv/bin/python export_web.py
.venv/bin/python check_web.py trained
.venv/bin/python check_web.py untrained
```

**Run the tests**

```sh
.venv/bin/python -m pytest -q tests
```

<a name="architecture"></a>
## Technical details

![Architecture. train.py hides four blocks of each CIFAR-10 image. The context encoder sees the visible patches, the predictor guesses the hidden blocks, and the loss compares the guess with the target encoder's view of the whole image. evaluate.py scores the checkpoint, and app.py serves the results to the browser.](assets/architecture.png)

<sub>Diagram source: [architecture.mmd](assets/architecture.mmd) (Mermaid)</sub>

- **Masking.** A 32×32 image becomes an 8×8 grid of patches. Four rectangular blocks are hidden. A test
  checks that changing hidden pixels cannot change a prediction.
- **Networks.** The encoders are Vision Transformers with 6 blocks and 384 dimensions (10.7 million
  parameters). The predictor has 4 blocks and 192 dimensions.
- **Avoiding collapse.** If every image got the same representation, prediction would be perfect and
  useless. The target encoder therefore gets no gradients and slowly follows the context encoder. The
  training log records feature spread, which would fall to about 0 in a collapse. It ended at 0.81.
- **The loss is a poor progress signal.** It rose from 0.10 to 0.14 between epochs 10 and 100, while
  nearest-neighbour accuracy on held-out images rose from 45% to 68%.
- **In the browser.** `export_web.py` converts both models to ONNX with 8-bit weights, and ONNX Runtime
  runs them with WebAssembly. On 1,000 test images, the small models scored within 0.1 points of the
  originals. The browser searches 2,000 training images for similar ones, not all 50,000.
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
export_web.py    converts the models for the browser
check_web.py     compares the browser models with the originals
docs/            the page and the online demo (GitHub Pages)
static/          connects the page to app.py when run locally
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

## License

[MIT](LICENSE). The demo includes [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), also under
the [MIT license](docs/vendor/LICENSE-onnxruntime.txt).
