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
  showBoxes: true,
  samples: [],
  sampleButtons: [],
  sampleIndex: -1,
  imagesSeen: new Set(),
  exampleQuestions: [],
  chatIntroHtml: "",
  tour: { steps: { sample: false, compare: false, ask: false, feedback: false }, dismissed: false },
  session: { questions: 0, downloads: 0 },
  camera: {
    stream: null,
    live: false,
    timer: null,
    busy: false,
    generation: 0,
  },
  auditorBusy: false,
  auditorAvailable: true,
};

const TOUR_KEY = "augle.tour.v1";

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
  resultSummary: $("#result-summary"),
  verdictLabel: $("#verdict-label"),
  verdictDetail: $("#verdict-detail"),
  resultHint: $("#result-hint"),
  resultTrace: $("#result-trace"),
  toggleBoxes: $("#toggle-boxes"),
  nextSample: $("#next-sample"),
  resultHelp: $("#result-help"),
  controls: $("#controls"),
  scoreSlider: $("#score-slider"),
  nmsSlider: $("#nms-slider"),
  scoreOutput: $("#score-output"),
  nmsOutput: $("#nms-output"),
  filterReadout: $("#filter-readout"),
  detections: $("#detections"),
  detectionList: $("#detection-list"),
  detectionCount: $("#detection-count"),
  panelActions: $("#panel-actions"),
  copySummary: $("#copy-summary"),
  emptyState: $("#empty-state"),
  chat: $("#chat"),
  question: $("#question"),
  auditForm: $("#audit-form"),
  sendBtn: $("#send-btn"),
  clearChat: $("#clear-chat"),
  suggestions: $("#suggestions"),
  samples: $("#samples"),
  tour: $("#tour"),
  tourProgress: $("#tour-progress"),
  tourSession: $("#tour-session"),
  tourBarFill: $("#tour-bar-fill"),
  tourDismiss: $("#tour-dismiss"),
  cameraModal: $("#camera-modal"),
  cameraVideo: $("#camera-video"),
  cameraOverlay: $("#camera-overlay"),
  cameraHud: $("#camera-hud"),
  cameraError: $("#camera-error"),
  liveToggle: $("#live-toggle"),
  capturePhoto: $("#capture-photo"),
  helpModal: $("#help-modal"),
  pipelineHelp: $("#pipeline-help"),
  controlsHelp: $("#controls-help"),
  feedbackModal: $("#feedback-modal"),
  feedbackForm: $("#feedback-form"),
  feedbackBody: $("#feedback-body"),
  feedbackSuccess: $("#feedback-success"),
  feedbackSuccessText: $("#feedback-success-text"),
  feedbackSubmit: $("#feedback-submit"),
  feedbackNote: $("#feedback-note"),
  feedbackSummary: $("#feedback-summary"),
  ratingLabel: $("#rating-label"),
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

function plural(count, singular, pluralForm = `${singular}s`) {
  return `${count} ${count === 1 ? singular : pluralForm}`;
}

function loadTour() {
  try {
    const raw = localStorage.getItem(TOUR_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (saved && typeof saved === "object") {
      const steps = saved.steps || {};
      state.tour.steps = {
        sample: Boolean(steps.sample),
        compare: Boolean(steps.compare),
        ask: Boolean(steps.ask),
        feedback: Boolean(steps.feedback),
      };
      state.tour.dismissed = Boolean(saved.dismissed);
    }
  } catch {
    // Private mode or a corrupt value: keep the defaults.
  }
}

function saveTour() {
  try {
    localStorage.setItem(TOUR_KEY, JSON.stringify(state.tour));
  } catch {
    // Progress is a convenience, not a requirement.
  }
}

function markTourStep(step) {
  if (!(step in state.tour.steps) || state.tour.steps[step]) return;
  state.tour.steps[step] = true;
  saveTour();
  renderTour();
}

function tourDoneCount() {
  return Object.values(state.tour.steps).filter(Boolean).length;
}

function renderTour() {
  if (!els.tour) return;
  els.tour.hidden = state.tour.dismissed;
  $$(".tour-step", els.tour).forEach((item) => {
    const step = item.dataset.step;
    const done = Boolean(state.tour.steps[step]);
    item.classList.toggle("done", done);
    const card = $(".tour-card", item);
    if (card) card.setAttribute("aria-label", `${card.querySelector("strong")?.textContent || step}${done ? " — completed" : ""}`);
  });
  const done = tourDoneCount();
  els.tourProgress.textContent = `${done} of 4 complete`;
  els.tourBarFill.style.width = `${(done / 4) * 100}%`;
  renderSession();
}

function renderSession() {
  if (!els.tourSession) return;
  const images = state.imagesSeen.size;
  const questions = state.session.questions;
  const downloads = state.session.downloads;
  els.tourSession.textContent = `${plural(images, "image")} · ${plural(questions, "question")} · ${plural(downloads, "download")}`;
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  }
}

/* Dialogs ------------------------------------------------------------- */

const dialogState = { active: null, lastFocus: null };

function focusableIn(root) {
  return $$(
    'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
    root,
  ).filter((element) => element.offsetParent !== null);
}

function openDialog(modal, selector = "button, [href], input, select, textarea") {
  if (!modal) return;
  dialogState.lastFocus = document.activeElement;
  dialogState.active = modal;
  modal.hidden = false;
  document.body.classList.add("modal-open");
  const target = $(selector, modal) || focusableIn(modal)[0];
  if (target) {
    requestAnimationFrame(() => target.focus());
  }
}

function closeDialog(modal) {
  if (!modal || modal.hidden) return;
  modal.hidden = true;
  if (dialogState.active === modal) {
    dialogState.active = null;
    document.body.classList.remove("modal-open");
    if (dialogState.lastFocus && typeof dialogState.lastFocus.focus === "function") {
      dialogState.lastFocus.focus();
    }
    dialogState.lastFocus = null;
  }
}

document.addEventListener("keydown", (event) => {
  if (event.key !== "Tab" || !dialogState.active) return;
  const focusables = focusableIn(dialogState.active);
  if (!focusables.length) return;
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
});

/* ------------------------------------------------------------------ */
/* boot                                                                */
/* ------------------------------------------------------------------ */

document.addEventListener("DOMContentLoaded", () => {
  loadTour();
  state.chatIntroHtml = els.chat.innerHTML;
  bindEvents();
  setRangeFill(els.scoreSlider);
  setRangeFill(els.nmsSlider);
  updateSliderLabels();
  renderTour();
  loadOverview();
  loadHealth();
  loadExamples();
  loadSamples();
  loadFeedbackSummary();
});

function updateSliderLabels() {
  els.scoreOutput.textContent = state.threshold.toFixed(2);
  els.nmsOutput.textContent = state.nms.toFixed(2);
  els.scoreSlider.setAttribute(
    "aria-valuetext",
    `${state.threshold.toFixed(2)} — minimum score for a box to appear`,
  );
  els.nmsSlider.setAttribute(
    "aria-valuetext",
    `${state.nms.toFixed(2)} — overlap above which boxes count as duplicates`,
  );
  if (els.filterReadout) {
    els.filterReadout.textContent =
      `Showing boxes scoring ≥ ${state.threshold.toFixed(2)} · ` +
      `duplicates overlapping more than ${Math.round(state.nms * 100)}% are merged.`;
  }
  $$(".preset").forEach((button) => {
    const active = Math.abs(Number(button.dataset.score) - state.threshold) < 0.001;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
}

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
  els.copySummary.addEventListener("click", copySummary);
  els.toggleBoxes.addEventListener("click", toggleBoxes);
  els.nextSample.addEventListener("click", nextSample);
  els.resultHelp.addEventListener("click", () => openHelp("results"));
  els.pipelineHelp.addEventListener("click", () => openHelp("flow"));
  els.controlsHelp.addEventListener("click", () => openHelp("sliders"));

  els.scoreSlider.addEventListener("input", () => {
    state.threshold = Number(els.scoreSlider.value);
    updateSliderLabels();
    setRangeFill(els.scoreSlider);
    scheduleDetect();
  });
  els.nmsSlider.addEventListener("input", () => {
    state.nms = Number(els.nmsSlider.value);
    updateSliderLabels();
    setRangeFill(els.nmsSlider);
    scheduleDetect();
  });
  $$(".preset").forEach((button) => {
    button.addEventListener("click", () => {
      state.threshold = Number(button.dataset.score);
      els.scoreSlider.value = state.threshold.toFixed(2);
      updateSliderLabels();
      setRangeFill(els.scoreSlider);
      scheduleDetect();
      toast(`Confidence set to ${state.threshold.toFixed(2)}`);
    });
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
  els.clearChat.addEventListener("click", clearChat);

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
  els.liveToggle.addEventListener("click", toggleLive);
  els.capturePhoto.addEventListener("click", capturePhoto);

  // Guided tour --------------------------------------------------------
  $$(".tour-card").forEach((button) => {
    button.addEventListener("click", () => runTourAction(button.dataset.tourAction));
  });
  els.tourDismiss.addEventListener("click", () => {
    state.tour.dismissed = true;
    saveTour();
    renderTour();
    toast("Tour hidden — reopen it from the top bar.");
  });
  $("#tour-link").addEventListener("click", (event) => {
    event.preventDefault();
    state.tour.dismissed = false;
    saveTour();
    renderTour();
    els.tour.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  // Help and feedback dialogs -----------------------------------------
  ["#open-help", "#hero-help", "#footer-help"].forEach((selector) => {
    const button = $(selector);
    if (button) button.addEventListener("click", () => openHelp());
  });
  $("#help-close").addEventListener("click", () => closeDialog(els.helpModal));
  els.helpModal.addEventListener("click", (event) => {
    if (event.target === els.helpModal) closeDialog(els.helpModal);
  });
  ["#open-feedback", "#footer-feedback"].forEach((selector) => {
    const button = $(selector);
    if (button) button.addEventListener("click", openFeedback);
  });
  $("#feedback-close").addEventListener("click", closeFeedback);
  $("#feedback-done").addEventListener("click", closeFeedback);
  els.feedbackModal.addEventListener("click", (event) => {
    if (event.target === els.feedbackModal) closeFeedback();
  });
  els.feedbackForm.addEventListener("submit", submitFeedback);
  $$('input[name="rating"]').forEach((input) => {
    input.addEventListener("change", () => updateRating(input.value));
  });

  // Keyboard shortcuts -------------------------------------------------
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      if (!els.helpModal.hidden) {
        closeDialog(els.helpModal);
        return;
      }
      if (!els.feedbackModal.hidden) {
        closeFeedback();
        return;
      }
      if (!els.cameraModal.hidden) {
        closeCamera();
        return;
      }
      if (state.activeDetection >= 0) {
        state.activeDetection = -1;
        $$(".detection-row", els.detectionList).forEach((row) => row.classList.remove("active"));
        drawPreview();
      }
      return;
    }
    if (dialogState.active || event.metaKey || event.ctrlKey || event.altKey) return;
    const target = event.target;
    if (target instanceof HTMLElement && (target.matches("input, textarea, select") || target.isContentEditable)) return;
    const key = event.key.toLowerCase();
    if (key === "u") {
      event.preventDefault();
      triggerUpload();
    } else if (key === "c") {
      event.preventDefault();
      openCamera();
    } else if (key === "a") {
      event.preventDefault();
      focusAuditor();
    } else if (key === "b") {
      event.preventDefault();
      toggleBoxes();
    } else if (key === "n") {
      event.preventDefault();
      nextSample();
    } else if (event.key === "?") {
      event.preventDefault();
      openHelp();
    }
  });
}

function triggerUpload() {
  document.querySelector("#detector").scrollIntoView({ behavior: "smooth", block: "start" });
  setTimeout(() => els.fileInput.click(), 220);
}

function focusAuditor() {
  switchTab("ask");
  document.querySelector("#auditor").scrollIntoView({ behavior: "smooth", block: "start" });
  setTimeout(() => els.question.focus(), 260);
}

function openHelp(section) {
  openDialog(els.helpModal, "#help-close");
  const card = $(".modal-card", els.helpModal);
  if (card) card.scrollTop = 0;
  const targetId =
    section === "results"
      ? "#help-results"
      : section === "flow"
        ? "#help-flow"
        : section === "sliders"
          ? "#help-sliders"
          : null;
  if (!targetId) return;
  const target = $(targetId);
  if (!target) return;
  target.classList.remove("help-highlight");
  void target.offsetWidth;
  target.classList.add("help-highlight");
  setTimeout(() => target.classList.remove("help-highlight"), 1800);
}

function runTourAction(action) {
  if (action === "sample") {
    document.querySelector("#detector").scrollIntoView({ behavior: "smooth", block: "start" });
    if (!state.result) loadSampleAt(0);
  } else if (action === "compare") {
    document.querySelector("#detector").scrollIntoView({ behavior: "smooth", block: "start" });
    nextSample();
  } else if (action === "ask") {
    focusAuditor();
  } else if (action === "feedback") {
    openFeedback();
  }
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
    state.auditorAvailable = Boolean(auditor.available);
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
    } else {
      els.sendBtn.disabled = false;
    }
  } catch (error) {
    state.auditorAvailable = false;
    els.statusPill.className = "status-pill bad";
    els.statusText.textContent = "backend offline";
    els.modelChip.textContent = "model unavailable";
    els.providerChip.textContent = "auditor unavailable";
    els.sendBtn.disabled = true;
    console.warn("health failed", error);
  }
}

async function loadExamples() {
  try {
    const data = await jsonRequest("/api/examples");
    const questions = data.questions || [];
    state.exampleQuestions = questions;
    const root = $("#suggestions");
    if (!root) return;
    root.innerHTML = "";
    questions.forEach((question) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "suggestion";
      button.textContent = shortQuestion(question);
      button.title = question;
      button.addEventListener("click", () => askAuditor(question));
      root.appendChild(button);
    });
  } catch (error) {
    console.warn("examples failed", error);
  }
}

function shortQuestion(question) {
  return question
    .replace("Give me a statistical health check of the dataset: ", "Dataset health: ")
    .replace("Find suspiciously small bounding boxes and name the images they belong to.", "Find suspicious boxes")
    .replace("Is there any class imbalance or image-level annotation imbalance?", "Check imbalance")
    .replace("Did the detector overfit? Compare training and validation loss across epochs.", "Check overfitting");
}

async function loadSamples() {
  if (!els.samples) return;
  try {
    const data = await jsonRequest("/api/samples");
    const samples = data.samples || [];
    state.samples = samples;
    state.sampleButtons = [];
    els.samples.innerHTML = "";
    samples.forEach((sample, index) => {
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
        loadSample(sample, button, index);
      });
      state.sampleButtons.push({ sample, button });
      els.samples.appendChild(button);
    });
  } catch (error) {
    console.warn("samples failed", error);
  }
}

async function loadSample(sample, button, index) {
  if (!sample?.image) return;
  state.sampleIndex = index;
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

function loadSampleAt(index) {
  if (!state.samples.length) {
    toast("Samples are still loading…");
    return;
  }
  const count = state.samples.length;
  const next = ((index % count) + count) % count;
  const entry = state.sampleButtons[next];
  if (entry) loadSample(entry.sample, entry.button, next);
}

function nextSample() {
  if (!state.samples.length) {
    toast("Samples are still loading…");
    return;
  }
  loadSampleAt(state.sampleIndex >= 0 ? state.sampleIndex + 1 : 0);
  document.querySelector("#detector").scrollIntoView({ behavior: "smooth", block: "start" });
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
  state.showBoxes = true;
  state.imageUrl = URL.createObjectURL(file);

  const image = new Image();
  image.onload = () => {
    state.image = image;
    els.dropzone.hidden = true;
    els.viewer.hidden = false;
    els.controls.hidden = false;
    els.resultSummary.hidden = true;
    els.emptyState.hidden = true;
    els.viewer.classList.remove("scanning");
    els.badge.textContent = "scanning…";
    syncBoxToggle();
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
  state.showBoxes = true;
  state.sampleIndex = -1;
  els.dropzone.hidden = false;
  els.viewer.hidden = true;
  els.controls.hidden = true;
  els.detections.hidden = true;
  els.resultSummary.hidden = true;
  els.panelActions.hidden = true;
  els.emptyState.hidden = false;
  els.canvasWrap.classList.remove("scanning");
  els.badge.textContent = "0 boxes";
  els.resultTrace.textContent = "";
  els.detectionList.innerHTML = "";
  els.imageMeta.textContent = "—";
  els.inferenceMeta.textContent = "—";
  syncBoxToggle();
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
  const raw = Number(data.raw_candidates || (data.grid_size ? data.grid_size ** 2 : 1024));
  const threshold = Number(data.score_threshold ?? state.threshold).toFixed(2);
  updateBoxBadge();
  els.imageMeta.textContent = `${data.image.width}×${data.image.height} → ${data.image_size}×${data.image_size}`;
  els.inferenceMeta.textContent = `${fmtNumber(data.inference_ms, 1)} ms`;
  els.resultTrace.textContent =
    `${fmtNumber(raw, 0)} cell scores → ${fmtNumber(data.candidates, 0)} above ${threshold} → ` +
    `${fmtNumber(count, 0)} boxes after duplicate removal`;
  els.resultSummary.hidden = false;
  els.detections.hidden = false;
  els.panelActions.hidden = false;
  renderResultSummary();
  renderDetectionList();
  drawPreview();

  state.imagesSeen.add(data.filename || state.file?.name || `image-${state.imagesSeen.size + 1}`);
  markTourStep("sample");
  if (state.imagesSeen.size >= 2) markTourStep("compare");
  renderSession();
}

function updateBoxBadge() {
  const count = state.result?.count || 0;
  els.badge.textContent = `${count} box${count === 1 ? "" : "es"}${state.showBoxes ? "" : " · hidden"}`;
}

function renderResultSummary() {
  const data = state.result;
  if (!data) return;
  const count = data.count || 0;
  const top = count ? data.detections[0].score : null;
  const threshold = Number(data.score_threshold ?? state.threshold).toFixed(2);
  let kind = "none";
  let label = "No arm found";
  let hint = "Lower confidence to 0.05 to inspect weaker candidates, or try another sample.";

  if (count) {
    if (top >= 0.2) {
      kind = "good";
      label = "Confident match";
      hint = "Strongest score in this image. Teal boxes are ≥0.20, amber ≥0.10, coral below 0.10.";
    } else if (top >= 0.12) {
      kind = "warn";
      label = "Possible match";
      hint = "The baseline scores conservatively. Compare the boxes with the image, then raise confidence to remove weaker ones.";
    } else {
      kind = "bad";
      label = "Low-confidence match";
      hint = "Weak detection: treat these boxes as candidates, not ground truth. Try a cleaner image or a higher threshold.";
    }
    if (count > 15) {
      hint = "That is a lot of boxes — the model is over-eager at this threshold. Try the Strict preset (0.20) or a clearer image.";
    }
  }

  els.resultSummary.className = `result-summary ${kind}`;
  els.verdictLabel.textContent = label;
  els.verdictDetail.textContent = count
    ? `Top score ${top.toFixed(3)} · ${plural(count, "box", "boxes")} at ${threshold}`
    : `0 boxes at ${threshold}`;
  els.resultHint.textContent = hint;
}

function syncBoxToggle() {
  els.toggleBoxes.textContent = state.showBoxes ? "Hide boxes" : "Show boxes";
  els.toggleBoxes.setAttribute("aria-pressed", String(state.showBoxes));
  if (state.result) updateBoxBadge();
}

function toggleBoxes() {
  if (!state.result) {
    toast("Load an image first.", "error");
    return;
  }
  state.showBoxes = !state.showBoxes;
  syncBoxToggle();
  drawPreview();
  toast(state.showBoxes ? "Boxes shown" : "Boxes hidden — the detection list still works.");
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
  if (!state.result || !state.showBoxes) return;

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
  els.detectionCount.textContent = `${data.count} of ${data.candidates} above cutoff`;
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
    item.tabIndex = 0;
    item.setAttribute("role", "button");
    item.setAttribute(
      "aria-label",
      `Detection ${index + 1}, score ${detection.score.toFixed(3)}, box ${detection.box.map((value) => Math.round(value)).join(", ")}`,
    );
    const barWidth = Math.min(100, (detection.score / 0.5) * 100);
    item.innerHTML = `
      <span class="detection-score">${detection.score.toFixed(3)}</span>
      <span class="detection-bar"><i style="width:${barWidth.toFixed(1)}%"></i></span>
      <span class="detection-box">${detection.box.map((value) => Math.round(value)).join(", ")}</span>
    `;
    const activate = () => {
      state.activeDetection = index;
      if (!state.showBoxes) {
        state.showBoxes = true;
        syncBoxToggle();
      }
      $$(".detection-row", els.detectionList).forEach((row) => row.classList.remove("active"));
      item.classList.add("active");
      drawPreview();
    };
    item.addEventListener("click", activate);
    item.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        activate();
      }
    });
    els.detectionList.appendChild(item);
  });
}

function downloadAnnotated() {
  if (!state.image) return;
  els.canvas.toBlob((blob) => {
    if (!blob) return;
    downloadBlob(blob, `robotic-arm-${Date.now()}.png`);
    state.session.downloads += 1;
    renderSession();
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
  state.session.downloads += 1;
  renderSession();
}

async function copySummary() {
  const data = state.result;
  if (!data) {
    toast("Run a detection first.", "error");
    return;
  }
  const top = data.count ? data.detections[0].score.toFixed(3) : "—";
  const lines = [
    "Augle Vision detection",
    `Image: ${data.image.width}×${data.image.height}`,
    `Model: ${(data.model.parameters / 1_000_000).toFixed(1)}M params @ ${data.model.image_size}px`,
    `Threshold: ${Number(data.score_threshold).toFixed(2)} · NMS IoU ${Number(data.nms_iou).toFixed(2)}`,
    `Boxes: ${data.count}`,
    `Top score: ${top}`,
    ...data.detections.slice(0, 10).map(
      (detection, index) =>
        `${index + 1}. score ${detection.score.toFixed(3)} · box [${detection.box.map((value) => Math.round(value)).join(", ")}]`,
    ),
  ];
  const ok = await copyText(lines.join("\n"));
  if (ok) {
    toast("Detection summary copied");
  } else {
    toast("Could not copy — your browser blocked clipboard access.", "error");
  }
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
  if (!isAsk) loadFeedbackSummary();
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
  $$(".followups", els.chat).forEach((node) => node.remove());
  appendMessage("user", escapeHtml(cleaned));
  const typing = appendTyping();
  updateChatTools();
  scrollChat();

  try {
    const data = await jsonRequest("/api/audit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: cleaned }),
    });
    typing.remove();
    appendAuditorAnswer(data, cleaned);
    state.session.questions += 1;
    markTourStep("ask");
    renderSession();
  } catch (error) {
    typing.remove();
    const wrapper = appendMessage(
      "assistant",
      `<p>I could not answer that one.</p><p class="muted">${escapeHtml(error.message || "Unknown error")}</p>`,
    );
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "msg-action retry";
    retry.textContent = "Try again";
    retry.addEventListener("click", () => {
      wrapper.remove();
      askAuditor(cleaned);
    });
    $(".msg-body", wrapper).appendChild(retry);
  } finally {
    state.auditorBusy = false;
    els.sendBtn.disabled = !state.auditorAvailable;
    updateChatTools();
    scrollChat();
  }
}

function updateChatTools() {
  const messages = els.chat.querySelectorAll(".msg").length;
  els.clearChat.hidden = messages <= 1;
  els.clearChat.disabled = state.auditorBusy;
}

function clearChat() {
  els.chat.innerHTML = state.chatIntroHtml;
  loadExamples();
  updateChatTools();
  toast("Chat cleared");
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

function appendAuditorAnswer(data, asked) {
  const provider = String(data.provider || "offline");
  const badge = provider === "offline" ? "offline planner" : `${provider} · ${data.model || ""}`;
  const tools = data.tool_calls || [];
  const retrieved = data.retrieved || [];
  const rawAnswer = data.answer || "";
  let answer = rawAnswer;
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

  const actions = document.createElement("div");
  actions.className = "msg-actions";
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "msg-action";
  copy.textContent = "Copy answer";
  copy.addEventListener("click", async () => {
    const ok = await copyText(answer || rawAnswer);
    toast(ok ? "Answer copied" : "Could not copy the answer", ok ? "" : "error");
  });
  actions.appendChild(copy);
  body.appendChild(actions);

  const followups = state.exampleQuestions.filter((question) => question !== asked).slice(0, 3);
  if (followups.length) {
    const chips = document.createElement("div");
    chips.className = "followups";
    const label = document.createElement("span");
    label.className = "followups-label";
    label.textContent = "Ask a follow-up";
    chips.appendChild(label);
    followups.forEach((question) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "suggestion";
      button.textContent = shortQuestion(question);
      button.title = question;
      button.addEventListener("click", () => askAuditor(question));
      chips.appendChild(button);
    });
    body.appendChild(chips);
  }
}

function scrollChat() {
  requestAnimationFrame(() => {
    els.chat.scrollTop = els.chat.scrollHeight;
  });
}

/* ------------------------------------------------------------------ */
/* feedback                                                            */
/* ------------------------------------------------------------------ */

const RATING_LABELS = {
  1: "1 / 5 — Needs work",
  2: "2 / 5 — Fair",
  3: "3 / 5 — Good",
  4: "4 / 5 — Very good",
  5: "5 / 5 — Excellent",
};

function openFeedback() {
  els.feedbackForm.reset();
  els.feedbackBody.hidden = false;
  els.feedbackSuccess.hidden = true;
  els.feedbackSubmit.disabled = true;
  els.feedbackSubmit.textContent = "Send feedback";
  els.feedbackNote.textContent = "Stored locally on this machine. No account, no tracking.";
  els.feedbackNote.classList.remove("error");
  els.ratingLabel.textContent = "Select a rating";
  $$(".stars label").forEach((label) => label.classList.remove("active", "hover"));
  openDialog(els.feedbackModal, "#rating-1");
}

function closeFeedback() {
  closeDialog(els.feedbackModal);
}

function updateRating(value) {
  const rating = Number(value);
  els.ratingLabel.textContent = RATING_LABELS[rating] || "Select a rating";
  els.feedbackSubmit.disabled = !rating;
  $$(".stars label").forEach((label) => {
    const labelRating = Number(label.getAttribute("for").replace("rating-", ""));
    label.classList.toggle("active", labelRating <= rating);
  });
}

async function submitFeedback(event) {
  event.preventDefault();
  const checked = $('input[name="rating"]:checked');
  const rating = checked ? Number(checked.value) : 0;
  if (!rating) {
    els.ratingLabel.textContent = "Pick a star rating first.";
    return;
  }
  const payload = {
    rating,
    comment: $("#feedback-comment").value.trim(),
    role: $("#feedback-role").value,
    page: location.pathname,
  };
  els.feedbackSubmit.disabled = true;
  els.feedbackSubmit.textContent = "Sending…";
  els.feedbackNote.textContent = "Saving locally…";
  els.feedbackNote.classList.remove("error");
  try {
    const data = await jsonRequest("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    els.feedbackBody.hidden = true;
    els.feedbackSuccess.hidden = false;
    const average = data.average ? ` Average: ${Number(data.average).toFixed(1)} / 5.` : "";
    els.feedbackSuccessText.textContent = `${plural(data.count, "response")} saved.${average}`;
    markTourStep("feedback");
    loadFeedbackSummary();
    toast("Feedback saved — thank you");
  } catch (error) {
    els.feedbackNote.textContent = `Could not save: ${error.message || "unknown error"}`;
    els.feedbackNote.classList.add("error");
    els.feedbackSubmit.disabled = false;
    els.feedbackSubmit.textContent = "Send feedback";
  }
}

async function loadFeedbackSummary() {
  if (!els.feedbackSummary) return;
  try {
    const data = await jsonRequest("/api/feedback/summary");
    if (!data.count) {
      els.feedbackSummary.innerHTML = `<p class="muted small">No responses yet — be the first to rate the app.</p>`;
      return;
    }
    const average = data.average ? Number(data.average).toFixed(1) : "—";
    const filled = Math.round(Number(average) || 0);
    els.feedbackSummary.innerHTML = `
      <div class="feedback-summary-row"><strong>${average} / 5</strong><span>${plural(data.count, "response")}</span></div>
      <div class="feedback-stars" aria-label="${average} out of 5 from ${data.count} responses">${"★".repeat(filled)}${"☆".repeat(5 - filled)}</div>
    `;
  } catch {
    els.feedbackSummary.textContent = "Feedback summary unavailable.";
  }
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
  let tableRows = [];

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
  const flushTable = () => {
    if (!tableRows.length) return;
    if (tableRows.length >= 2) {
      const header = tableRows[0]
        .slice(1, -1)
        .split("|")
        .map((cell) => cell.trim());
      const body = tableRows.slice(2).map((row) =>
        row
          .slice(1, -1)
          .split("|")
          .map((cell) => cell.trim()),
      );
      html.push(
        `<div class="table-wrap"><table><thead><tr>${header
          .map((cell) => `<th>${inlineMarkdown(cell)}</th>`)
          .join("")}</tr></thead><tbody>${body
          .map(
            (row) =>
              `<tr>${row.map((cell) => `<td>${inlineMarkdown(cell)}</td>`).join("")}</tr>`,
          )
          .join("")}</tbody></table></div>`,
      );
    }
    tableRows = [];
  };

  for (const raw of lines) {
    const line = raw.trimEnd();
    if (/^\|.*\|$/.test(line.trim())) {
      flushParagraph();
      closeList();
      tableRows.push(line.trim());
      continue;
    }
    flushTable();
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
  flushTable();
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
  openDialog(els.cameraModal, "#camera-close");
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
  closeDialog(els.cameraModal);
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
