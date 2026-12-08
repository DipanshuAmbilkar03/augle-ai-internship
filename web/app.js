/* Augle Vision front-end: no framework, no build step. */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

const state = {
  file: null,
  image: null,
  imageUrl: null,
  result: null,
  threshold: 0.10,
  nms: 0.5,
  busy: false,
  pendingDetect: false,
  generation: 0,
  activeDetection: -1,
  detectTimer: null,
  camera: {
    stream: null,
    live: false,
    timer: null,
    busy: false,
    generation: 0,
  },
  auditorBusy: false,
};

const els = {
  statusPill: $("#status-pill"),
  statusText: $("#status-text"),
  statusDot: $("#status-dot"),
  modelChip: $("#model-chip"),
  providerChip: $("#provider-chip"),
  providerNote: $("#provider-note"),
  dropzone: $("#dropzone"),
  fileInput: $("#file-input"),
  viewer: $("#viewer"),
  canvas: $("#preview-canvas"),
  canvasWrap: $("#canvas-wrap"),
  badge: $("#viewer-badge"),
  imageMeta: $("#image-meta"),
  inferenceMeta: $("#inference-meta"),
  controls: $("#controls"),
  scoreSlider: $("#score-slider"),
  nmsSlider: $("#nms-slider"),
  scoreOutput: $("#score-output"),
  nmsOutput: $("#nms-output"),
  detections: $("#detections"),
  detectionList: $("#detection-list"),
  detectionCount: $("#detection-count"),
  panelActions: $("#panel-actions"),
  emptyState: $("#empty-state"),
  chat: $("#chat"),
  question: $("#question"),
  auditForm: $("#audit-form"),
  sendBtn: $("#send-btn"),
  suggestions: $("#suggestions"),
  samples: $("#samples"),
  cameraModal: $("#camera-modal"),
  cameraVideo: $("#camera-video"),
  cameraOverlay: $("#camera-overlay"),
  cameraHud: $("#camera-hud"),
  cameraError: $("#camera-error"),
  liveToggle: $("#live-toggle"),
  capturePhoto: $("#capture-photo"),
  toast: $("#toast"),
};

/* ------------------------------------------------------------------ */
/* helpers                                                             */
/* ------------------------------------------------------------------ */

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtNumber(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  });
}

function fmtSeconds(value) {
  if (!value) return "—";
  if (value < 90) return `${value.toFixed(1)} s`;
  return `${(value / 60).toFixed(1)} min`;
}

function toast(message, kind = "") {
  els.toast.textContent = message;
  els.toast.className = "toast show" + (kind ? ` ${kind}` : "");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => {
    els.toast.className = "toast";
  }, 4200);
}

async function jsonRequest(url, options = {}) {
  const response = await fetch(url, options);
  const text = await response.text();
  let payload = null;
  try {
    payload = text ? JSON.parse(text) : null;
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const detail = payload?.detail || payload?.error || response.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return payload;
}

function setRangeFill(input) {
  const min = Number(input.min);
  const max = Number(input.max);
  const value = Number(input.value);
  const pct = ((value - min) / (max - min)) * 100;
  input.style.setProperty("--fill", `${pct}%`);
}

/* ------------------------------------------------------------------ */
/* boot                                                                */
/* ------------------------------------------------------------------ */

document.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  setRangeFill(els.scoreSlider);
  setRangeFill(els.nmsSlider);
  loadOverview();
  loadHealth();
  loadExamples();
  loadSamples();
});

function bindEvents() {
  // Prevent the browser from navigating away when a file is dropped outside
  // the dropzone; the dropzone has its own handler.
  ["dragover", "drop"].forEach((name) => {
    window.addEventListener(name, (event) => event.preventDefault());
  });

  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files?.[0];
    if (file) handleFile(file);
    els.fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((name) => {
    els.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      els.dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    els.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("dragover");
    });
  });
  els.dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  window.addEventListener("paste", (event) => {
    const items = event.clipboardData?.items || [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          handleFile(file);
          toast("Image pasted from clipboard");
        }
        break;
      }
    }
  });

  $("#hero-upload").addEventListener("click", () => {
    document.querySelector("#detector").scrollIntoView({ behavior: "smooth", block: "start" });
    setTimeout(() => els.fileInput.click(), 320);
  });
  $("#hero-camera").addEventListener("click", openCamera);

  $("#reset-image").addEventListener("click", resetImage);
  $("#new-image").addEventListener("click", () => {
    resetImage();
    setTimeout(() => els.fileInput.click(), 80);
  });
  $("#download-image").addEventListener("click", downloadAnnotated);
  $("#download-json").addEventListener("click", downloadJson);

  els.scoreSlider.addEventListener("input", () => {
    state.threshold = Number(els.scoreSlider.value);
    els.scoreOutput.textContent = state.threshold.toFixed(2);
    setRangeFill(els.scoreSlider);
    scheduleDetect();
  });
  els.nmsSlider.addEventListener("input", () => {
    state.nms = Number(els.nmsSlider.value);
    els.nmsOutput.textContent = state.nms.toFixed(2);
    setRangeFill(els.nmsSlider);
    scheduleDetect();
  });

  els.auditForm.addEventListener("submit", (event) => {
    event.preventDefault();
    askAuditor(els.question.value);
  });
  els.question.addEventListener("input", autoGrow);
  els.question.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      askAuditor(els.question.value);
    }
  });

  $("#tab-ask").addEventListener("click", () => switchTab("ask"));
  $("#tab-system").addEventListener("click", () => switchTab("system"));
  $$("[data-tab-link='system']").forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      document.querySelector("#auditor").scrollIntoView({ behavior: "smooth", block: "start" });
      switchTab("system");
    });
  });

  $("#camera-close").addEventListener("click", closeCamera);
  els.cameraModal.addEventListener("click", (event) => {
    if (event.target === els.cameraModal) closeCamera();
  });
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !els.cameraModal.hidden) closeCamera();
  });
  els.liveToggle.addEventListener("click", toggleLive);
  els.capturePhoto.addEventListener("click", capturePhoto);
}

/* ------------------------------------------------------------------ */
/* overview / status                                                   */
/* ------------------------------------------------------------------ */

async function loadOverview() {
  try {
    const data = await jsonRequest("/api/overview");
    const images = data.dataset?.images;
    const boxes = data.dataset?.boxes;
    const params = data.training?.parameters;
    const map = data.test?.ap50;
    if (images) $("#stat-images").textContent = fmtNumber(images, 0);
    if (boxes) $("#stat-boxes").textContent = fmtNumber(boxes, 0);
    if (params) $("#stat-params").textContent = `${(params / 1_000_000).toFixed(1)}M`;
    if (map !== undefined && map !== null) $("#stat-map").textContent = Number(map).toFixed(3);

    const facts = [
      ["Best epoch", data.training?.best_epoch ?? "—"],
      ["Val mAP@0.5", fmtNumber(data.training?.best_val_map50, 3)],
      ["Test mAP@0.5", fmtNumber(data.test?.ap50, 3)],
      ["Precision", fmtNumber(data.test?.precision, 3)],
      ["Recall", fmtNumber(data.test?.recall, 3)],
      ["Split", `${data.splits?.train ?? "—"} / ${data.splits?.validation ?? "—"} / ${data.splits?.test ?? "—"}`],
      ["Train time", fmtSeconds(data.training?.elapsed_seconds)],
    ];
    renderFactGrid($("#model-facts"), facts);

    const metrics = [
      ["Test AP@0.5", fmtNumber(data.test?.ap50, 3)],
      ["Detections @0.05", fmtNumber(data.test?.detections, 0)],
      ["Ground truth", fmtNumber(data.test?.ground_truth, 0)],
      ["Test images", fmtNumber(data.test?.images, 0)],
      ["Doc chunks", fmtNumber(data.audit?.documents, 0)],
      ["Auditor tools", fmtNumber(data.audit?.tools, 0)],
      ["Suspicious boxes", `${data.audit?.suspicious_boxes ?? "—"} / ${data.dataset?.boxes ?? "—"}`],
    ];
    const table = $("#metric-table");
    table.innerHTML = metrics
      .map(([key, value]) => `<span>${escapeHtml(key)}</span><span>${escapeHtml(value)}</span>`)
      .join("");
  } catch (error) {
    console.warn("overview failed", error);
  }
}

function renderFactGrid(root, rows) {
  root.innerHTML = rows
    .map(([key, value]) => `<dt>${escapeHtml(key)}</dt><dd>${escapeHtml(value)}</dd>`)
    .join("");
}

async function loadHealth() {
  try {
    const data = await jsonRequest("/api/health");
    const detector = data.detector || {};
    const auditor = data.auditor || {};
    els.statusPill.className = "status-pill ok";
    els.statusText.textContent = `ready · ${detector.device || "cpu"}`;
    els.modelChip.textContent = `${(detector.parameters / 1_000_000).toFixed(1)}M params · ${detector.image_size}px`;
    els.modelChip.title = detector.checkpoint || "";

    const provider = String(auditor.provider || "offline");
    const model = String(auditor.model || "");
    if (provider === "offline") {
      els.providerChip.textContent = "offline planner";
      els.providerChip.classList.add("warn");
      els.providerNote.textContent =
        "Deterministic offline planner. Same tools, retrieval and numbers as the LLM path.";
    } else {
      els.providerChip.textContent = `${provider} · ${model}`;
      els.providerChip.classList.remove("warn");
      els.providerNote.textContent =
        `Live ${provider} model. Tool calls and answers are grounded in the same six Python tools.`;
    }

    if (!auditor.available) {
      els.providerChip.textContent = "auditor unavailable";
      els.providerChip.classList.add("warn");
      els.providerNote.textContent = auditor.error || "The RAG index could not be loaded.";
      els.sendBtn.disabled = true;
    }
  } catch (error) {
    els.statusPill.className = "status-pill bad";
    els.statusText.textContent = "backend offline";
    els.modelChip.textContent = "model unavailable";
    els.providerChip.textContent = "auditor unavailable";
    console.warn("health failed", error);
  }
}

async function loadExamples() {
  try {
    const data = await jsonRequest("/api/examples");
    const questions = data.questions || [];
    els.suggestions.innerHTML = "";
    questions.forEach((question) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "suggestion";
      button.textContent = question
        .replace("Give me a statistical health check of the dataset: ", "Dataset health: ")
        .replace("Find suspiciously small bounding boxes and name the images they belong to.", "Find suspicious boxes")
        .replace("Is there any class imbalance or image-level annotation imbalance?", "Check imbalance")
        .replace("Did the detector overfit? Compare training and validation loss across epochs.", "Check overfitting");
      button.title = question;
      button.addEventListener("click", () => askAuditor(question));
      els.suggestions.appendChild(button);
    });
  } catch (error) {
    console.warn("examples failed", error);
  }
}

async function loadSamples() {
  if (!els.samples) return;
  try {
    const data = await jsonRequest("/api/samples");
    const samples = data.samples || [];
    els.samples.innerHTML = "";
    samples.forEach((sample) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample-card";
      button.title = `${sample.title} · ${sample.license || "licensed image"}`;
      button.setAttribute("aria-label", `Try sample image: ${sample.title}`);

      const image = document.createElement("img");
      image.src = sample.thumbnail;
      image.alt = sample.title;
      image.loading = "lazy";

      const caption = document.createElement("span");
      caption.textContent = `${sample.boxes} label${sample.boxes === 1 ? "" : "s"}`;

      button.append(image, caption);
      button.addEventListener("click", (event) => {
        event.stopPropagation();
        loadSample(sample, button);
      });
      els.samples.appendChild(button);
    });
  } catch (error) {
    console.warn("samples failed", error);
  }
}

async function loadSample(sample, button) {
  if (!sample?.image) return;
  button.classList.add("loading");
  try {
    const response = await fetch(sample.image);
    if (!response.ok) throw new Error(`Sample download failed (${response.status})`);
    const blob = await response.blob();
    const file = new File([blob], `sample-${sample.id}.jpg`, {
      type: blob.type || "image/jpeg",
    });
    handleFile(file);
    toast(`Sample loaded: ${sample.title}`);
  } catch (error) {
    toast(error.message || "Could not load the sample", "error");
  } finally {
    button.classList.remove("loading");
  }
}

/* ------------------------------------------------------------------ */
/* image handling                                                      */
/* ------------------------------------------------------------------ */

function handleFile(file) {
  if (!file.type.startsWith("image/")) {
    toast("That file is not an image.", "error");
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    toast("Image is larger than 16 MB.", "error");
    return;
  }
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.generation += 1;
  state.file = file;
  state.result = null;
  state.pendingDetect = false;
  state.activeDetection = -1;
  state.imageUrl = URL.createObjectURL(file);

  const image = new Image();
  image.onload = () => {
    state.image = image;
    els.dropzone.hidden = true;
    els.viewer.hidden = false;
    els.controls.hidden = false;
    els.emptyState.hidden = true;
    els.viewer.classList.remove("scanning");
    els.badge.textContent = "scanning…";
    drawPreview();
    detect();
  };
  image.onerror = () => {
    toast("Could not decode that image in the browser.", "error");
    resetImage();
  };
  image.src = state.imageUrl;
}

function resetImage() {
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.generation += 1;
  state.pendingDetect = false;
  state.file = null;
  state.image = null;
  state.imageUrl = null;
  state.result = null;
  state.activeDetection = -1;
  els.dropzone.hidden = false;
  els.viewer.hidden = true;
  els.controls.hidden = true;
  els.detections.hidden = true;
  els.panelActions.hidden = true;
  els.emptyState.hidden = false;
  els.canvasWrap.classList.remove("scanning");
  els.badge.textContent = "0 boxes";
  els.detectionList.innerHTML = "";
  els.imageMeta.textContent = "—";
  els.inferenceMeta.textContent = "—";
}

function scheduleDetect() {
  if (!state.file) return;
  clearTimeout(state.detectTimer);
  state.detectTimer = setTimeout(detect, 260);
}

async function detect() {
  const file = state.file;
  const generation = state.generation;
  if (!file) return;
  if (state.busy) {
    state.pendingDetect = true;
    return;
  }
  state.busy = true;
  state.pendingDetect = false;
  els.canvasWrap.classList.add("scanning");
  els.badge.textContent = "scanning…";
  try {
    const params = new URLSearchParams({
      score_threshold: state.threshold.toFixed(2),
      nms_iou: state.nms.toFixed(2),
      max_detections: "100",
    });
    const form = new FormData();
    form.append("file", file, file.name || "frame.jpg");
    const data = await jsonRequest(`/api/detect?${params}`, { method: "POST", body: form });
    if (generation !== state.generation) return;
    state.result = data;
    state.activeDetection = -1;
    renderResult();
  } catch (error) {
    if (generation === state.generation) {
      toast(error.message || "Detection failed", "error");
      els.badge.textContent = "error";
    }
  } finally {
    state.busy = false;
    els.canvasWrap.classList.remove("scanning");
    if (state.pendingDetect && state.file) {
      state.pendingDetect = false;
      detect();
    }
  }
}

function renderResult() {
  const data = state.result;
  if (!data) return;
  const count = data.count || 0;
  els.badge.textContent = `${count} box${count === 1 ? "" : "es"}`;
  els.imageMeta.textContent = `${data.image.width}×${data.image.height} → ${data.image_size}×${data.image_size}`;
  els.inferenceMeta.textContent = `${fmtNumber(data.inference_ms, 1)} ms · ${fmtNumber(data.candidates, 0)} candidates`;
  els.detections.hidden = false;
  els.panelActions.hidden = false;
  renderDetectionList();
  drawPreview();
}

function drawPreview() {
  const canvas = els.canvas;
  const image = state.image;
  if (!image) return;
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(image, 0, 0);
  if (!state.result) return;

  const scale = canvas.width / 1000;
  const lineWidth = Math.max(2, Math.round(2.4 * scale));
  const fontSize = Math.max(13, Math.round(17 * scale));
  ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;
  ctx.textBaseline = "bottom";

  state.result.detections.forEach((detection, index) => {
    const [x1, y1, x2, y2] = detection.box;
    const score = detection.score;
    const colour = score >= 0.2 ? "#3fe0c4" : score >= 0.1 ? "#f0c25e" : "#e98b7a";
    const active = index === state.activeDetection;
    ctx.lineWidth = active ? lineWidth * 2 : lineWidth;
    ctx.strokeStyle = active ? "#ffffff" : colour;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    if (index < 12 || active) {
      const label = score.toFixed(2);
      const padding = fontSize * 0.35;
      const textWidth = ctx.measureText(label).width;
      const labelY = Math.max(fontSize + padding, y1 - 4);
      ctx.fillStyle = "rgba(8, 24, 34, 0.82)";
      ctx.fillRect(x1 - lineWidth / 2, labelY - fontSize - padding, textWidth + padding * 2, fontSize + padding * 1.4);
      ctx.fillStyle = colour;
      ctx.fillText(label, x1 + padding - lineWidth / 2, labelY - padding * 0.4);
    }
  });
}

function renderDetectionList() {
  const data = state.result;
  els.detectionList.innerHTML = "";
  els.detectionCount.textContent = `${data.count} of ${data.candidates} candidates`;
  if (!data.count) {
    const item = document.createElement("li");
    item.className = "detection-empty";
    item.textContent = "No boxes at this confidence. Lower the threshold to inspect more candidates.";
    els.detectionList.appendChild(item);
    return;
  }
  data.detections.forEach((detection, index) => {
    const item = document.createElement("li");
    item.className = "detection-row";
    item.dataset.index = String(index);
    const barWidth = Math.min(100, (detection.score / 0.5) * 100);
    item.innerHTML = `
      <span class="detection-score">${detection.score.toFixed(3)}</span>
      <span class="detection-bar"><i style="width:${barWidth.toFixed(1)}%"></i></span>
      <span class="detection-box">${detection.box.map((value) => Math.round(value)).join(", ")}</span>
    `;
    item.addEventListener("click", () => {
      state.activeDetection = index;
      $$(".detection-row", els.detectionList).forEach((row) => row.classList.remove("active"));
      item.classList.add("active");
      drawPreview();
    });
    els.detectionList.appendChild(item);
  });
}

function downloadAnnotated() {
  if (!state.image) return;
  els.canvas.toBlob((blob) => {
    if (!blob) return;
    downloadBlob(blob, `robotic-arm-${Date.now()}.png`);
  }, "image/png");
}

function downloadJson() {
  if (!state.result) return;
  const payload = {
    image: state.result.image,
    thresholds: {
      score: state.result.score_threshold,
      nms_iou: state.result.nms_iou,
    },
    model: state.result.model,
    detections: state.result.detections,
  };
  downloadBlob(
    new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }),
    `robotic-arm-${Date.now()}.json`,
  );
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

/* ------------------------------------------------------------------ */
/* auditor                                                             */
/* ------------------------------------------------------------------ */

function switchTab(name) {
  const isAsk = name === "ask";
  $("#tab-ask").classList.toggle("active", isAsk);
  $("#tab-system").classList.toggle("active", !isAsk);
  $("#tab-ask").setAttribute("aria-selected", String(isAsk));
  $("#tab-system").setAttribute("aria-selected", String(!isAsk));
  $("#panel-ask").hidden = !isAsk;
  $("#panel-system").hidden = isAsk;
}

function autoGrow() {
  const el = els.question;
  el.style.height = "auto";
  el.style.height = `${Math.min(110, el.scrollHeight)}px`;
}

async function askAuditor(question) {
  const cleaned = String(question || "").trim();
  if (!cleaned || state.auditorBusy) return;
  if (els.sendBtn.disabled) {
    toast("The auditor is not available. Check the server logs.", "error");
    return;
  }
  state.auditorBusy = true;
  els.sendBtn.disabled = true;
  els.question.value = "";
  autoGrow();
  appendMessage("user", escapeHtml(cleaned));
  const typing = appendTyping();
  scrollChat();

  try {
    const data = await jsonRequest("/api/audit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: cleaned }),
    });
    typing.remove();
    appendAuditorAnswer(data);
  } catch (error) {
    typing.remove();
    appendMessage(
      "assistant",
      `<p>I could not answer that one.</p><p class="muted">${escapeHtml(error.message || "Unknown error")}</p>`,
    );
  } finally {
    state.auditorBusy = false;
    els.sendBtn.disabled = false;
    scrollChat();
  }
}

function appendMessage(role, html) {
  const wrapper = document.createElement("div");
  wrapper.className = `msg msg-${role}`;
  wrapper.innerHTML = `
    <div class="msg-avatar">${role === "user" ? "D" : "A"}</div>
    <div class="msg-body">${html}</div>
  `;
  els.chat.appendChild(wrapper);
  return wrapper;
}

function appendTyping() {
  return appendMessage(
    "assistant",
    `<span class="typing" aria-label="Thinking"><i></i><i></i><i></i></span>`,
  );
}

function appendAuditorAnswer(data) {
  const provider = String(data.provider || "offline");
  const badge = provider === "offline" ? "offline planner" : `${provider} · ${data.model || ""}`;
  const tools = data.tool_calls || [];
  const retrieved = data.retrieved || [];
  let answer = data.answer || "";
  if (provider === "offline") {
    // The planner embeds a raw retrieval dump that the collapsible evidence
    // panel below already shows more cleanly.
    const evidenceIndex = answer.indexOf("**Retrieved evidence**");
    if (evidenceIndex !== -1) answer = answer.slice(0, evidenceIndex).trimEnd();
  }
  const wrapper = appendMessage("assistant", renderMarkdown(answer));
  const body = $(".msg-body", wrapper);

  const note = document.createElement("div");
  note.className = "msg-note";
  note.innerHTML = `
    <span class="badge">${escapeHtml(badge)}</span>
    <span>${retrieved.length} docs retrieved · ${tools.length} tool call${tools.length === 1 ? "" : "s"}</span>
  `;
  body.appendChild(note);

  if (retrieved.length) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Retrieved evidence";
    details.appendChild(summary);
    const list = document.createElement("ul");
    list.className = "evidence-list";
    retrieved.slice(0, 6).forEach((hit) => {
      const item = document.createElement("li");
      const doc = hit.document || {};
      const snippet = String(doc.text || "").slice(0, 150);
      item.textContent = `[${doc.doc_id || "?"}] score ${Number(hit.score || 0).toFixed(3)} · ${snippet}…`;
      list.appendChild(item);
    });
    details.appendChild(list);
    body.appendChild(details);
  }

  if (tools.length) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Tool calls";
    details.appendChild(summary);
    const list = document.createElement("ul");
    list.className = "tool-list";
    tools.forEach((trace) => {
      const item = document.createElement("li");
      const args = trace.arguments ? JSON.stringify(trace.arguments) : "{}";
      item.innerHTML = `<code>${escapeHtml(trace.tool || "?")}(${escapeHtml(args)})</code>`;
      list.appendChild(item);
    });
    details.appendChild(list);
    body.appendChild(details);
  }
}

function scrollChat() {
  requestAnimationFrame(() => {
    els.chat.scrollTop = els.chat.scrollHeight;
  });
}

/* ------------------------------------------------------------------ */
/* safe markdown renderer                                              */
/* ------------------------------------------------------------------ */

function inlineMarkdown(text) {
  let value = escapeHtml(text);
  value = value.replace(/`([^`]+)`/g, "<code>$1</code>");
  value = value.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  value = value.replace(/(^|[^*])\*([^*]+)\*/g, "$1<em>$2</em>");
  return value;
}

function renderMarkdown(text) {
  const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let paragraph = [];
  let listType = null;
  let inCode = false;
  let codeLines = [];

  const flushParagraph = () => {
    if (paragraph.length) {
      html.push(`<p>${paragraph.map(inlineMarkdown).join("<br>")}</p>`);
      paragraph = [];
    }
  };
  const closeList = () => {
    if (listType) {
      html.push(`</${listType}>`);
      listType = null;
    }
  };

  for (const raw of lines) {
    const line = raw.trimEnd();
    if (line.trim().startsWith("```")) {
      flushParagraph();
      closeList();
      if (inCode) {
        html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
        codeLines = [];
        inCode = false;
      } else {
        inCode = true;
      }
      continue;
    }
    if (inCode) {
      codeLines.push(raw);
      continue;
    }
    if (!line.trim()) {
      flushParagraph();
      closeList();
      continue;
    }
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) {
      flushParagraph();
      closeList();
      html.push(`<h4>${inlineMarkdown(heading[2])}</h4>`);
      continue;
    }
    if (/^>\s?/.test(line)) {
      flushParagraph();
      closeList();
      html.push(`<blockquote>${inlineMarkdown(line.replace(/^>\s?/, ""))}</blockquote>`);
      continue;
    }
    if (/^[-*]\s+/.test(line)) {
      flushParagraph();
      if (listType !== "ul") {
        closeList();
        listType = "ul";
        html.push("<ul>");
      }
      html.push(`<li>${inlineMarkdown(line.replace(/^[-*]\s+/, ""))}</li>`);
      continue;
    }
    if (/^\d+\.\s+/.test(line)) {
      flushParagraph();
      if (listType !== "ol") {
        closeList();
        listType = "ol";
        html.push("<ol>");
      }
      html.push(`<li>${inlineMarkdown(line.replace(/^\d+\.\s+/, ""))}</li>`);
      continue;
    }
    if (/^---+$/.test(line)) {
      flushParagraph();
      closeList();
      html.push("<hr>");
      continue;
    }
    closeList();
    paragraph.push(line);
  }
  flushParagraph();
  closeList();
  if (inCode && codeLines.length) {
    html.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
  }
  return html.join("\n");
}

/* ------------------------------------------------------------------ */
/* camera                                                              */
/* ------------------------------------------------------------------ */

async function openCamera() {
  els.cameraModal.hidden = false;
  els.cameraError.hidden = true;
  els.cameraHud.textContent = "requesting camera…";
  els.capturePhoto.disabled = true;
  els.liveToggle.textContent = "Start live detect";
  state.camera.live = false;
  state.camera.generation += 1;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
    state.camera.stream = stream;
    els.cameraVideo.srcObject = stream;
    await els.cameraVideo.play();
    const stage = $(".camera-stage");
    const width = els.cameraVideo.videoWidth || 1280;
    const height = els.cameraVideo.videoHeight || 720;
    stage.style.aspectRatio = `${width} / ${height}`;
    els.cameraOverlay.width = width;
    els.cameraOverlay.height = height;
    clearOverlay();
    els.cameraHud.textContent = "camera ready";
    els.capturePhoto.disabled = false;
  } catch (error) {
    console.warn("camera failed", error);
    els.cameraError.hidden = false;
    els.cameraHud.textContent = "camera unavailable";
    toast("Camera permission was denied. Upload an image instead.", "error");
  }
}

function closeCamera() {
  state.camera.live = false;
  state.camera.generation += 1;
  clearTimeout(state.camera.timer);
  if (state.camera.stream) {
    state.camera.stream.getTracks().forEach((track) => track.stop());
    state.camera.stream = null;
  }
  els.cameraVideo.srcObject = null;
  els.cameraModal.hidden = true;
  els.cameraHud.textContent = "camera off";
  clearOverlay();
}

function captureVideoFrame() {
  const width = els.cameraVideo.videoWidth;
  const height = els.cameraVideo.videoHeight;
  if (!width || !height) return null;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").drawImage(els.cameraVideo, 0, 0, width, height);
  return canvas;
}

function canvasBlob(canvas, quality = 0.82) {
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
}

async function toggleLive() {
  if (state.camera.live) {
    state.camera.live = false;
    clearTimeout(state.camera.timer);
    els.liveToggle.textContent = "Start live detect";
    els.cameraHud.textContent = "camera ready";
    clearOverlay();
    return;
  }
  if (!state.camera.stream) {
    toast("Camera is not ready.", "error");
    return;
  }
  state.camera.live = true;
  state.camera.generation += 1;
  els.liveToggle.textContent = "Stop live detect";
  liveLoop(state.camera.generation);
}

async function liveLoop(generation) {
  if (!state.camera.live || generation !== state.camera.generation) return;
  if (state.camera.busy) {
    state.camera.timer = setTimeout(() => liveLoop(generation), 80);
    return;
  }
  const frame = captureVideoFrame();
  if (!frame) {
    state.camera.timer = setTimeout(() => liveLoop(generation), 180);
    return;
  }
  state.camera.busy = true;
  const started = performance.now();
  try {
    const blob = await canvasBlob(frame);
    if (!blob || generation !== state.camera.generation) return;
    const params = new URLSearchParams({
      score_threshold: state.threshold.toFixed(2),
      nms_iou: state.nms.toFixed(2),
      max_detections: "50",
    });
    const form = new FormData();
    form.append("file", blob, "camera.jpg");
    const data = await jsonRequest(`/api/detect?${params}`, { method: "POST", body: form });
    if (generation !== state.camera.generation) return;
    drawCameraBoxes(data);
    const elapsed = Math.round(performance.now() - started);
    els.cameraHud.textContent = `${data.count} box${data.count === 1 ? "" : "es"} · ${elapsed} ms`;
  } catch (error) {
    console.warn("live detect failed", error);
    els.cameraHud.textContent = "detector unavailable";
  } finally {
    state.camera.busy = false;
    if (state.camera.live && generation === state.camera.generation) {
      state.camera.timer = setTimeout(() => liveLoop(generation), 120);
    }
  }
}

function drawCameraBoxes(data) {
  const canvas = els.cameraOverlay;
  canvas.width = data.image.width;
  canvas.height = data.image.height;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const scale = canvas.width / 1000;
  const lineWidth = Math.max(2, Math.round(2.2 * scale));
  const fontSize = Math.max(12, Math.round(15 * scale));
  ctx.font = `600 ${fontSize}px "JetBrains Mono", monospace`;
  ctx.textBaseline = "bottom";
  data.detections.forEach((detection, index) => {
    const [x1, y1, x2, y2] = detection.box;
    const colour = detection.score >= 0.2 ? "#3fe0c4" : detection.score >= 0.1 ? "#f0c25e" : "#e98b7a";
    ctx.lineWidth = lineWidth;
    ctx.strokeStyle = colour;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (index < 8) {
      const label = detection.score.toFixed(2);
      const pad = fontSize * 0.3;
      const width = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(8, 24, 34, 0.82)";
      ctx.fillRect(x1, Math.max(0, y1 - fontSize - pad * 2), width + pad * 2, fontSize + pad * 2);
      ctx.fillStyle = colour;
      ctx.fillText(label, x1 + pad, Math.max(fontSize, y1 - pad));
    }
  });
}

function clearOverlay() {
  const canvas = els.cameraOverlay;
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
}

async function capturePhoto() {
  const frame = captureVideoFrame();
  if (!frame) return;
  const blob = await canvasBlob(frame, 0.9);
  if (!blob) return;
  const file = new File([blob], `camera-${Date.now()}.jpg`, { type: "image/jpeg" });
  closeCamera();
  document.querySelector("#detector").scrollIntoView({ behavior: "smooth", block: "start" });
  handleFile(file);
}
