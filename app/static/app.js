const statusEl = document.getElementById("model-status");
const singleJsonEl = document.getElementById("single-json");
const singleThresholdEl = document.getElementById("single-threshold");
const singleResultEl = document.getElementById("single-result");
const singleScoreBtn = document.getElementById("single-score");

const batchFileEl = document.getElementById("batch-file");
const batchThresholdEl = document.getElementById("batch-threshold");
const batchResultEl = document.getElementById("batch-result");
const batchScoreBtn = document.getElementById("batch-score");
const batchDownloadBtn = document.getElementById("batch-download");

let latestBatchCsv = "";

const vizFileEl = document.getElementById("viz-file");
const vizRenderBtn = document.getElementById("viz-render");
const scoreCanvas = document.getElementById("score-chart");
const labelCanvas = document.getElementById("label-chart");
const vizStatusEl = document.getElementById("viz-status");

async function fetchFeatures() {
  try {
    const res = await fetch("/features");
    if (!res.ok) throw new Error("Model not ready");
    const data = await res.json();
    statusEl.textContent = `Ready • ${data.feature_names.length} features`;
    if (!singleJsonEl.value) {
      const sample = Object.fromEntries(
        data.feature_names.map(name => [name, 0])
      );
      singleJsonEl.value = JSON.stringify(sample, null, 2);
    }
  } catch (err) {
    statusEl.textContent = "Model not ready. Train the model first.";
  }
}

function pretty(obj) {
  return JSON.stringify(obj, null, 2);
}

singleScoreBtn.addEventListener("click", async () => {
  singleResultEl.textContent = "Scoring...";
  let payload;
  try {
    payload = JSON.parse(singleJsonEl.value);
  } catch (err) {
    singleResultEl.textContent = "Invalid JSON input.";
    return;
  }
  const threshold = Number(singleThresholdEl.value || 0.5);
  try {
    const res = await fetch(`/predict?threshold=${threshold}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features: payload }),
    });
    const data = await res.json();
    if (!res.ok) {
      singleResultEl.textContent = data.detail || "Request failed.";
      return;
    }
    singleResultEl.textContent = pretty(data);
  } catch (err) {
    singleResultEl.textContent = "Request failed.";
  }
});

batchScoreBtn.addEventListener("click", async () => {
  batchResultEl.textContent = "Scoring...";
  batchDownloadBtn.disabled = true;
  latestBatchCsv = "";
  const file = batchFileEl.files[0];
  if (!file) {
    batchResultEl.textContent = "Select a CSV file first.";
    return;
  }
  const threshold = Number(batchThresholdEl.value || 0.5);
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await fetch(`/predict/batch?threshold=${threshold}`, {
      method: "POST",
      body: form,
    });
    const data = await res.json();
    if (!res.ok) {
      batchResultEl.textContent = data.detail || "Request failed.";
      return;
    }
    batchResultEl.textContent = pretty(data);
    latestBatchCsv = [
      "index,score,label",
      ...data.results.map(r => `${r.index},${r.score},${r.label}`),
    ].join("\n");
    batchDownloadBtn.disabled = false;
    renderChartsFromCsv(latestBatchCsv);
  } catch (err) {
    batchResultEl.textContent = "Request failed.";
  }
});

batchDownloadBtn.addEventListener("click", () => {
  if (!latestBatchCsv) return;
  const blob = new Blob([latestBatchCsv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "fraud_scores.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
});

vizRenderBtn.addEventListener("click", async () => {
  const file = vizFileEl.files[0];
  if (!file) return;
  const text = await file.text();
  renderChartsFromCsv(text);
});

function renderChartsFromCsv(csvText) {
  const { rows, hasScore, hasLabel } = parseCsv(csvText);
  if (!rows.length) {
    vizStatusEl.textContent =
      "Could not find usable columns. Need score/label (or Class for label).";
    clearCanvas(scoreCanvas);
    clearCanvas(labelCanvas);
    return;
  }
  const scores = rows
    .map(r => Number(r.score))
    .filter(v => Number.isFinite(v));
  const labels = rows
    .map(r => Number(r.label))
    .filter(v => Number.isFinite(v));

  const messages = [];
  if (hasScore && scores.length) {
    drawHistogram(scoreCanvas, scores, 20, "Score");
  } else {
    clearCanvas(scoreCanvas);
    messages.push("No score column found (try fraud_scores.csv).");
  }
  if (hasLabel && labels.length) {
    drawLabelBar(labelCanvas, labels);
  } else {
    clearCanvas(labelCanvas);
    messages.push("No label column found.");
  }
  vizStatusEl.textContent = messages.length
    ? messages.join(" ")
    : `Loaded ${rows.length} rows.`;
}

function parseCsv(text) {
  const cleaned = text.replace(/^\uFEFF/, "");
  const lines = cleaned.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const delimiter = detectDelimiter(lines[0]);
  const header = lines[0]
    .split(delimiter)
    .map(h => h.replace(/"/g, "").trim().toLowerCase());
  const scoreIdx = findHeaderIndex(header, ["score", "probability", "fraud_score"]);
  const labelIdx = findHeaderIndex(header, ["label", "class", "fraud_label"]);
  if (scoreIdx === -1 && labelIdx === -1) {
    return { rows: [], hasScore: false, hasLabel: false };
  }
  const rows = lines.slice(1).map(line => {
    const cols = line.split(delimiter);
    return {
      score: scoreIdx === -1 ? "" : cols[scoreIdx],
      label: labelIdx === -1 ? "" : cols[labelIdx],
    };
  });
  return { rows, hasScore: scoreIdx !== -1, hasLabel: labelIdx !== -1 };
}

function detectDelimiter(line) {
  const commas = (line.match(/,/g) || []).length;
  const semis = (line.match(/;/g) || []).length;
  return semis > commas ? ";" : ",";
}

function findHeaderIndex(header, names) {
  for (const name of names) {
    const idx = header.indexOf(name);
    if (idx !== -1) return idx;
  }
  return -1;
}

function clearCanvas(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function drawHistogram(canvas, values, bins, label) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  if (!values.length) return;
  const min = 0;
  const max = 1;
  const bucket = new Array(bins).fill(0);
  values.forEach(v => {
    const idx = Math.min(bins - 1, Math.max(0, Math.floor((v - min) / (max - min) * bins)));
    bucket[idx] += 1;
  });
  const maxCount = Math.max(...bucket);
  const padding = 30;
  const barWidth = (width - padding * 2) / bins;
  ctx.fillStyle = "#f4e7d7";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#d46a2d";
  bucket.forEach((count, i) => {
    const barHeight = (count / maxCount) * (height - padding * 2);
    const x = padding + i * barWidth;
    const y = height - padding - barHeight;
    ctx.fillRect(x, y, barWidth - 2, barHeight);
  });
  ctx.fillStyle = "#1b1b1f";
  ctx.font = "12px Segoe UI";
  ctx.fillText(label, 8, 16);
}

function drawLabelBar(canvas, labels) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  if (!labels.length) return;
  const counts = labels.reduce(
    (acc, v) => {
      acc[v === 1 ? "fraud" : "non"] += 1;
      return acc;
    },
    { fraud: 0, non: 0 }
  );
  const maxCount = Math.max(counts.fraud, counts.non);
  const padding = 40;
  const barWidth = 140;
  ctx.fillStyle = "#f4e7d7";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#1b1b1f";
  ctx.font = "12px Segoe UI";
  ctx.fillText("Non‑Fraud", padding, height - 10);
  ctx.fillText("Fraud", padding + barWidth + 40, height - 10);
  const nonHeight = (counts.non / maxCount) * (height - padding * 2);
  const fraudHeight = (counts.fraud / maxCount) * (height - padding * 2);
  ctx.fillStyle = "#1f6f8b";
  ctx.fillRect(padding, height - padding - nonHeight, barWidth, nonHeight);
  ctx.fillStyle = "#d46a2d";
  ctx.fillRect(padding + barWidth + 40, height - padding - fraudHeight, barWidth, fraudHeight);
}

fetchFeatures();
