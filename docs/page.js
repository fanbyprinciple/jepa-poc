// Draws the page. The answers come from backend.js, which has two versions (see index.html).
import * as backend from "./backend.js";

const MODEL_TITLES = { trained: "Trained JEPA", untrained: "Untrained copy" };
let latestRequest = 0;

function createElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  // textContent never interprets HTML, so labels cannot inject markup
  if (text !== undefined) element.textContent = text;
  return element;
}

function createImage(source, description) {
  const image = createElement("img");
  image.src = source;
  image.alt = description;
  return image;
}

function formatPercent(value) {
  if (value === undefined) return "–";
  return (value * 100).toFixed(1) + "%";
}

async function showScores() {
  const results = await backend.loadResults();
  const scores = results.scores;
  const rows = [
    ["Names the object (linear classifier)", "linear_probe_accuracy", "10%"],
    ["Similar images share its class", "nearest_neighbour_accuracy", "10%"],
    ["Matches a hidden block to its image", "hidden_block_matching", "1%"],
  ];
  const table = createElement("table");
  const header = table.insertRow();
  for (const title of ["Test", "Trained JEPA", "Untrained copy", "Raw pixels", "Pure guessing"]) {
    header.append(createElement("th", "", title));
  }
  for (const [title, key, chance] of rows) {
    const row = table.insertRow();
    row.insertCell().textContent = title;
    for (const name of ["trained", "untrained", "raw_pixels"]) {
      row.insertCell().textContent = formatPercent(scores[name][key]);
    }
    row.insertCell().textContent = chance;
  }
  document.getElementById("scores").replaceChildren(table);
}

async function showSamples() {
  const samples = await backend.loadSamples();
  const buttons = samples.map((sample) => {
    const button = createElement("button");
    button.type = "button";
    button.append(createImage(sample.image, "Test image: " + sample.label));
    button.addEventListener("click", () => analyse(() => backend.analyseSample(sample.index, showStatus)));
    return button;
  });
  document.getElementById("samples").replaceChildren(...buttons);
}

function createMaskedPicture(reply) {
  const holder = createElement("div", "masked");
  const patches = createElement("div", "patches");
  patches.style.gridTemplateColumns = `repeat(${reply.grid_size}, 1fr)`;
  for (let index = 0; index < reply.grid_size ** 2; index += 1) {
    let className = "";
    if (reply.hidden_patches.includes(index)) className = "hidden";
    if (reply.tested_block.includes(index)) className = "tested";
    patches.append(createElement("div", className));
  }
  holder.append(createImage(reply.image, "The image with its hidden parts covered"), patches);
  return holder;
}

function createFigure(content, caption) {
  const figure = createElement("figure");
  figure.append(content, createElement("figcaption", "", caption));
  return figure;
}

function createModelPanel(name, result) {
  const panel = createElement("article", "model " + name);
  panel.append(createElement("h3", "", MODEL_TITLES[name]));

  panel.append(createElement("h4", "", "What is it?"));
  for (const guess of result.guesses) {
    const row = createElement("div", "guess");
    const barHolder = createElement("div");
    const bar = createElement("div", "bar");
    bar.style.width = guess.probability * 100 + "%";
    barHolder.append(bar);
    row.append(createElement("span", "", guess.label), barHolder);
    row.append(createElement("span", "", Math.round(guess.probability * 100) + "%"));
    panel.append(row);
  }

  panel.append(createElement("h4", "", "Hidden block test"));
  const rankText = `The true block ranked ${result.block_rank} of 100 (1 is best, about 50 is guessing).`;
  panel.append(createElement("p", "", rankText));

  panel.append(createElement("h4", "", "Most similar training images"));
  const matches = createElement("div", "matches");
  for (const match of result.matches) {
    const item = createElement("div");
    item.append(createImage(match.image, match.label), createElement("span", "", match.label));
    matches.append(item);
  }
  panel.append(matches);
  return panel;
}

function showReply(reply) {
  const pictures = createElement("div", "pictures");
  const label = reply.true_label ? "The image: " + reply.true_label : "Your image, as the model sees it";
  pictures.append(createFigure(createImage(reply.image, label), label));
  const maskCaption = "What the predictor sees. It must identify the content of the amber block.";
  pictures.append(createFigure(createMaskedPicture(reply), maskCaption));

  const comparison = createElement("div", "comparison");
  for (const name of Object.keys(MODEL_TITLES)) {
    comparison.append(createModelPanel(name, reply.models[name]));
  }
  document.getElementById("output").replaceChildren(pictures, comparison);
}

function showStatus(message) {
  document.getElementById("status").textContent = message;
}

async function analyse(askBackend) {
  latestRequest += 1;
  const thisRequest = latestRequest;
  showStatus("Working…");
  try {
    const reply = await askBackend();
    // Ignore a slow reply when another image has been chosen since
    if (thisRequest !== latestRequest) return;
    showReply(reply);
    showStatus("");
  } catch (error) {
    if (thisRequest === latestRequest) showStatus(error.message);
  }
}

function reportProblem(error) {
  showStatus(error.message);
}

document.getElementById("backend-note").textContent = backend.NOTE;
document.getElementById("shuffle").addEventListener("click", () => showSamples().catch(reportProblem));
document.getElementById("upload").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) analyse(() => backend.analyseUpload(file, showStatus));
  // Clearing the field lets the same file be chosen again
  event.target.value = "";
});
showScores().catch(reportProblem);
showSamples().catch(reportProblem);
