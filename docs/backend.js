// Answers the page's questions inside the browser, with no server.
//
// This file prepares the images. worker.js runs the networks in the background, so the page
// stays responsive. The local app replaces this file with static/server_backend.js.
// Reads: models/ (made by export_web.py). Images the visitor uploads never leave the browser.

export const NOTE =
  "Everything runs in your browser, so uploads never leave your device. The first image " +
  "downloads the models (about 65 MB). Similar images are chosen from 2,000 training images.";

const IMAGE_SIZE = 32;
const GRID_SIZE = 8;
const BLOCK_COUNT = 4;
// [height, width] in patches. The same shapes as jepa/masking.py
const BLOCK_SHAPES = [[3, 3], [3, 4], [4, 3], [2, 5], [5, 2]];
const SAMPLES_SHOWN = 12;

const settingsPromise = fetchSettings();
let galleryPromise = null;
let worker = null;
let nextRequestNumber = 0;
const waitingRequests = new Map();

async function fetchSettings() {
  const response = await fetch("models/settings.json");
  if (!response.ok) throw new Error("The demo's files could not be loaded.");
  return response.json();
}

async function loadSheet(address) {
  const image = new Image();
  image.src = address;
  await image.decode();
  return image;
}

function createCanvas() {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  return canvas;
}

/** Copy one 32x32 picture out of a sheet that holds many. */
function cutFromSheet(sheet, index, columns) {
  const canvas = createCanvas();
  const left = (index % columns) * IMAGE_SIZE;
  const top = Math.floor(index / columns) * IMAGE_SIZE;
  const context = canvas.getContext("2d");
  context.drawImage(sheet, left, top, IMAGE_SIZE, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
  return canvas;
}

function randomInteger(limit) {
  return Math.floor(Math.random() * limit);
}

function pickRandomIndices(count, limit) {
  const chosen = new Set();
  while (chosen.size < count) chosen.add(randomInteger(limit));
  return [...chosen];
}

/** Return the patch numbers inside one randomly placed block. */
function placeBlock(height, width) {
  const top = randomInteger(GRID_SIZE - height + 1);
  const left = randomInteger(GRID_SIZE - width + 1);
  const patches = [];
  for (let row = top; row < top + height; row += 1) {
    for (let column = left; column < left + width; column += 1) {
      patches.push(row * GRID_SIZE + column);
    }
  }
  return patches;
}

/** Hide four blocks. The model is tested on the first one. */
function chooseHiddenPatches() {
  const [height, width] = BLOCK_SHAPES[randomInteger(BLOCK_SHAPES.length)];
  const blocks = [];
  for (let count = 0; count < BLOCK_COUNT; count += 1) blocks.push(placeBlock(height, width));
  return { hiddenPatches: [...new Set(blocks.flat())], testedBlock: blocks[0] };
}

function startWorker() {
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = ({ data }) => {
    const request = waitingRequests.get(data.requestNumber);
    if (data.progress) {
      request.showStatus(data.progress);
      return;
    }
    waitingRequests.delete(data.requestNumber);
    if (data.error) request.reject(new Error(data.error));
    else request.resolve(data.models);
  };
  worker.onerror = () => {
    for (const request of waitingRequests.values()) {
      request.reject(new Error("The models could not start in this browser."));
    }
    waitingRequests.clear();
    worker = null;
  };
}

function askWorker(message, showStatus) {
  if (!worker) startWorker();
  nextRequestNumber += 1;
  const requestNumber = nextRequestNumber;
  return new Promise((resolve, reject) => {
    waitingRequests.set(requestNumber, { resolve, reject, showStatus });
    worker.postMessage({ requestNumber, ...message });
  });
}

async function analyseCanvas(canvas, showStatus) {
  const settings = await settingsPromise;
  if (!galleryPromise) galleryPromise = loadSheet("models/gallery.png");
  const { hiddenPatches, testedBlock } = chooseHiddenPatches();
  const pixels = canvas.getContext("2d").getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data;

  const models = await askWorker({ pixels, hiddenPatches, testedBlock }, showStatus);
  const gallery = await galleryPromise;
  for (const model of Object.values(models)) {
    model.matches = model.matches.map((index) => ({
      image: cutFromSheet(gallery, index, settings.sheet_columns).toDataURL(),
      label: settings.class_names[settings.gallery_labels[index]],
    }));
  }
  return {
    image: canvas.toDataURL(),
    grid_size: GRID_SIZE,
    hidden_patches: hiddenPatches,
    tested_block: testedBlock,
    models,
  };
}

export async function loadResults() {
  return (await settingsPromise).results;
}

export async function loadSamples() {
  const settings = await settingsPromise;
  const sheet = await loadSheet("models/samples.png");
  const indices = pickRandomIndices(SAMPLES_SHOWN, settings.sample_labels.length);
  return indices.map((index) => ({
    index,
    image: cutFromSheet(sheet, index, settings.sheet_columns).toDataURL(),
    label: settings.class_names[settings.sample_labels[index]],
  }));
}

export async function analyseSample(index, showStatus) {
  const settings = await settingsPromise;
  const sheet = await loadSheet("models/samples.png");
  const canvas = cutFromSheet(sheet, index, settings.sheet_columns);
  const reply = await analyseCanvas(canvas, showStatus);
  reply.true_label = settings.class_names[settings.sample_labels[index]];
  return reply;
}

export async function analyseUpload(file, showStatus) {
  let picture;
  try {
    picture = await createImageBitmap(file);
  } catch {
    throw new Error("This file could not be read as an image.");
  }
  // Crop the middle square, then shrink it to the size the model knows
  const side = Math.min(picture.width, picture.height);
  const left = Math.floor((picture.width - side) / 2);
  const top = Math.floor((picture.height - side) / 2);
  const small = await createImageBitmap(picture, left, top, side, side, {
    resizeWidth: IMAGE_SIZE,
    resizeHeight: IMAGE_SIZE,
    resizeQuality: "high",
  });
  const canvas = createCanvas();
  const context = canvas.getContext("2d");
  // Transparent areas would otherwise turn black
  context.fillStyle = "white";
  context.fillRect(0, 0, IMAGE_SIZE, IMAGE_SIZE);
  context.drawImage(small, 0, 0);
  return analyseCanvas(canvas, showStatus);
}
