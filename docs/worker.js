// Runs both networks in the background, using ONNX Runtime (WebAssembly).
//
// Receives: { requestNumber, pixels, hiddenPatches, testedBlock } from backend.js
// Replies:  { requestNumber, models } with class guesses, similar images and the block rank
// Reads:    models/ (made by export_web.py). The calculations match app.py and check_web.py.

import * as runtime from "./vendor/ort.wasm.bundle.min.mjs";

const PIXEL_COUNT = 32 * 32;
const PATCH_COUNT = 64;
const CHANNEL_COUNT = 384;
const COMPARISON_COUNT = 99;
const MATCH_COUNT = 8;
const GUESS_COUNT = 3;
const MODEL_NAMES = ["trained", "untrained"];

// GitHub Pages does not send the headers that browsers require for several threads
runtime.env.wasm.numThreads = 1;
runtime.env.wasm.wasmPaths = {
  wasm: new URL("./vendor/ort-wasm-simd-threaded.wasm", import.meta.url).href,
};

let loadedPromise = null;
// Requests are handled one at a time, because a network cannot run twice at once
let queue = Promise.resolve();

async function download(fileName) {
  const response = await fetch("models/" + fileName);
  if (!response.ok) throw new Error("A model file could not be downloaded. Please try again.");
  return response.arrayBuffer();
}

async function loadModel(name, settings) {
  const [encoderFile, predictorFile, galleryFile, comparisonFile] = await Promise.all([
    download(name + "_encoder.onnx"),
    download(name + "_predictor.onnx"),
    download(name + "_gallery.bin"),
    download(name + "_comparison.bin"),
  ]);
  return {
    encoder: await runtime.InferenceSession.create(encoderFile),
    predictor: await runtime.InferenceSession.create(predictorFile),
    gallery: new Int8Array(galleryFile),
    comparison: new Int8Array(comparisonFile),
    settings: settings.models[name],
  };
}

async function loadEverything(reportProgress) {
  reportProgress("Downloading the models, first image only…");
  const settings = JSON.parse(new TextDecoder().decode(await download("settings.json")));
  const models = {};
  for (const name of MODEL_NAMES) {
    models[name] = await loadModel(name, settings);
    reportProgress(`Loaded the ${name} model…`);
  }
  return { settings, models };
}

/** Turn RGBA bytes into the normalised red, green and blue planes the networks expect. */
function normalisePixels(pixels, settings) {
  const values = new Float32Array(3 * PIXEL_COUNT);
  for (let channel = 0; channel < 3; channel += 1) {
    const mean = settings.channel_mean[channel];
    const spread = settings.channel_spread[channel];
    for (let pixel = 0; pixel < PIXEL_COUNT; pixel += 1) {
      const brightness = pixels[pixel * 4 + channel] / 255;
      values[channel * PIXEL_COUNT + pixel] = (brightness - mean) / spread;
    }
  }
  return new runtime.Tensor("float32", values, [1, 3, 32, 32]);
}

/** Average the 64 patches into one description of the image, on the classifier's scale. */
function describeImage(patches, modelSettings) {
  const features = new Float64Array(CHANNEL_COUNT);
  for (let channel = 0; channel < CHANNEL_COUNT; channel += 1) {
    let sum = 0;
    for (let patch = 0; patch < PATCH_COUNT; patch += 1) {
      sum += patches[patch * CHANNEL_COUNT + channel];
    }
    const mean = modelSettings.feature_mean[channel];
    features[channel] = (sum / PATCH_COUNT - mean) / modelSettings.feature_scale[channel];
  }
  return features;
}

function dotProduct(first, second, secondStart) {
  let sum = 0;
  for (let index = 0; index < first.length; index += 1) {
    sum += first[index] * second[secondStart + index];
  }
  return sum;
}

function indicesOfLargest(values, count) {
  const indices = [...values.keys()];
  indices.sort((first, second) => values[second] - values[first]);
  return indices.slice(0, count);
}

function guessClasses(features, modelSettings, classNames) {
  const scores = classNames.map((_, classIndex) => {
    const start = classIndex * CHANNEL_COUNT;
    return dotProduct(features, modelSettings.probe_weight, start) + modelSettings.probe_bias[classIndex];
  });
  // Softmax. Subtracting the largest score first avoids overflow.
  const largest = Math.max(...scores);
  const powers = scores.map((score) => Math.exp(score - largest));
  const total = powers.reduce((sum, power) => sum + power, 0);
  return indicesOfLargest(scores, GUESS_COUNT).map((classIndex) => ({
    label: classNames[classIndex],
    probability: powers[classIndex] / total,
  }));
}

/** The gallery vectors all have length 1, so the largest dot product is the best match. */
function findSimilarImages(features, gallery) {
  const similarities = [];
  for (let start = 0; start < gallery.length; start += CHANNEL_COUNT) {
    similarities.push(dotProduct(features, gallery, start));
  }
  return indicesOfLargest(similarities, MATCH_COUNT);
}

/** Give each patch an average of 0 and a spread of 1, like Jepa.encode_targets. */
function normalisePatches(patches) {
  const normalised = new Float32Array(patches.length);
  for (let start = 0; start < patches.length; start += CHANNEL_COUNT) {
    const patch = patches.subarray(start, start + CHANNEL_COUNT);
    const mean = patch.reduce((sum, value) => sum + value, 0) / CHANNEL_COUNT;
    const variance = patch.reduce((sum, value) => sum + (value - mean) ** 2, 0) / CHANNEL_COUNT;
    const spread = Math.sqrt(variance + 1e-5);
    patch.forEach((value, index) => {
      normalised[start + index] = (value - mean) / spread;
    });
  }
  return normalised;
}

/** Copy out only the patches of the tested block. */
function selectBlock(patches, block, scale) {
  const selected = new Float32Array(block.length * CHANNEL_COUNT);
  block.forEach((patch, position) => {
    for (let channel = 0; channel < CHANNEL_COUNT; channel += 1) {
      const value = patches[patch * CHANNEL_COUNT + channel];
      selected[position * CHANNEL_COUNT + channel] = value * scale;
    }
  });
  return selected;
}

function averageOf(vectors) {
  const average = new Float32Array(vectors[0].length);
  for (const vector of vectors) {
    vector.forEach((value, index) => {
      average[index] += value / vectors.length;
    });
  }
  return average;
}

/** Rank the true block among 99 blocks from other images. 1 is a perfect match. */
function rankBlock(predicted, actual, model, block) {
  const candidates = [selectBlock(actual, block, 1)];
  const patchValues = PATCH_COUNT * CHANNEL_COUNT;
  for (let image = 0; image < COMPARISON_COUNT; image += 1) {
    const start = image * patchValues;
    const patches = model.comparison.subarray(start, start + patchValues);
    candidates.push(selectBlock(patches, block, model.settings.comparison_scale));
  }

  // Remove what all images share, so only image-specific content is compared
  const centre = averageOf(candidates);
  const guess = selectBlock(predicted, block, 1).map((value, index) => value - centre[index]);
  const similarities = candidates.map((candidate) => {
    const difference = candidate.map((value, index) => value - centre[index]);
    const length = Math.sqrt(dotProduct(difference, difference, 0));
    return dotProduct(guess, difference, 0) / length;
  });
  const betterCount = similarities.filter((similarity) => similarity > similarities[0]).length;
  return betterCount + 1;
}

function createMask(isTrue) {
  const mask = Uint8Array.from({ length: PATCH_COUNT }, (_, patch) => (isTrue(patch) ? 1 : 0));
  return new runtime.Tensor("bool", mask, [1, PATCH_COUNT]);
}

async function analyseWithModel(model, images, request, classNames) {
  const encoded = await model.encoder.run({ images });
  const patches = encoded.output.data;
  const features = describeImage(patches, model.settings);

  const prediction = await model.predictor.run({
    images,
    visible: createMask((patch) => !request.hiddenPatches.includes(patch)),
    target: createMask((patch) => request.testedBlock.includes(patch)),
  });
  return {
    guesses: guessClasses(features, model.settings, classNames),
    matches: findSimilarImages(features, model.gallery),
    block_rank: rankBlock(prediction.output.data, normalisePatches(patches), model, request.testedBlock),
  };
}

async function answer(request) {
  const { requestNumber } = request;
  try {
    if (!loadedPromise) {
      loadedPromise = loadEverything((progress) => self.postMessage({ requestNumber, progress }));
    }
    const { settings, models } = await loadedPromise;
    const images = normalisePixels(request.pixels, settings);
    const replies = {};
    for (const name of MODEL_NAMES) {
      replies[name] = await analyseWithModel(models[name], images, request, settings.class_names);
    }
    self.postMessage({ requestNumber, models: replies });
  } catch (error) {
    // Forget a failed download, so the next click tries again
    loadedPromise = null;
    self.postMessage({ requestNumber, error: error.message });
  }
}

self.onmessage = ({ data }) => {
  queue = queue.then(() => answer(data));
};
