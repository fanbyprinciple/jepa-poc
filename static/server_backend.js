// Answers the page's questions by asking app.py, which runs the full-size models.
// app.py serves this file in place of docs/backend.js. Both offer the same functions.

export const NOTE = "Running locally: app.py does the work, and uploads stay on this computer.";

async function fetchJson(address, options) {
  const response = await fetch(address, options);
  const reply = await response.json();
  if (!response.ok) throw new Error(reply.detail || "The app could not answer.");
  return reply;
}

export function loadResults() {
  return fetchJson("/api/results");
}

export function loadSamples() {
  return fetchJson("/api/samples");
}

export function analyseSample(index) {
  return fetchJson("/api/analyse/" + index);
}

export function analyseUpload(file) {
  return fetchJson("/api/analyse", { method: "POST", body: file });
}
