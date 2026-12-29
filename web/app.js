const PRESETS = {
  recommended: { otsu: false, thresh: 0.10, ridge: 0.25, ksize: 5, sigma: 1.0, minArea: 50, thin: true, illum: true, shadow: true },
  shadow: { otsu: false, thresh: 0.16, ridge: 0.20, ksize: 5, sigma: 1.25, minArea: 75, thin: true, illum: true, shadow: true },
  otsu: { otsu: true, thresh: 0.10, ridge: 0.25, ksize: 5, sigma: 1.0, minArea: 50, thin: true, illum: true, shadow: false },
  sensitive: { otsu: false, thresh: 0.06, ridge: 0.30, ksize: 3, sigma: 0.75, minArea: 25, thin: true, illum: true, shadow: true },
};

const state = {
  sourceMode: "dataset",
  dataset: "highway",
  datasets: {},
  frameByDataset: { highway: 530, office: 650, shade: 750, pedestrians: 450, busstation: 550, pets2006: 650 },
  refByDataset: {},
  playTimer: null,
  debounceTimer: null,
  lastPayload: null,
  files: { reference: null, current: null, groundtruth: null },
};

const els = {
  statusBadge: document.getElementById("statusBadge"),
  sourceModeBadge: document.getElementById("sourceModeBadge"),
  downloadBtn: document.getElementById("downloadBtn"),
  errorBanner: document.getElementById("errorBanner"),
  sourceLabel: document.getElementById("sourceLabel"),
  gtBadge: document.getElementById("gtBadge"),
  resolutionLabel: document.getElementById("resolutionLabel"),
  datasetPickerPane: document.getElementById("datasetPickerPane"),
  uploadPickerPane: document.getElementById("uploadPickerPane"),
  sceneSelect: document.getElementById("sceneSelect"),
  refFrameInput: document.getElementById("refFrameInput"),
  defaultRefBtn: document.getElementById("defaultRefBtn"),
  frameNumberInput: document.getElementById("frameNumberInput"),
  frameRangeLabel: document.getElementById("frameRangeLabel"),
  frameSlider: document.getElementById("frameSlider"),
  datasetHint: document.getElementById("datasetHint"),
  playBtn: document.getElementById("playBtn"),
  refFileInput: document.getElementById("refFileInput"),
  currFileInput: document.getElementById("currFileInput"),
  gtFileInput: document.getElementById("gtFileInput"),
  refFileName: document.getElementById("refFileName"),
  currFileName: document.getElementById("currFileName"),
  gtFileName: document.getElementById("gtFileName"),
  refThumb: document.getElementById("refThumb"),
  currThumb: document.getElementById("currThumb"),
  gtThumb: document.getElementById("gtThumb"),
  clearRefBtn: document.getElementById("clearRefBtn"),
  clearCurrBtn: document.getElementById("clearCurrBtn"),
  clearGtBtn: document.getElementById("clearGtBtn"),
  swapUploadBtn: document.getElementById("swapUploadBtn"),
  analyzeUploadBtn: document.getElementById("analyzeUploadBtn"),
  otsuToggle: document.getElementById("otsuToggle"),
  threshSlider: document.getElementById("threshSlider"),
  threshReadout: document.getElementById("threshReadout"),
  ridgeSlider: document.getElementById("ridgeSlider"),
  ridgeReadout: document.getElementById("ridgeReadout"),
  ksizeSelect: document.getElementById("ksizeSelect"),
  sigmaSlider: document.getElementById("sigmaSlider"),
  sigmaReadout: document.getElementById("sigmaReadout"),
  minAreaSlider: document.getElementById("minAreaSlider"),
  minAreaReadout: document.getElementById("minAreaReadout"),
  thinToggle: document.getElementById("thinToggle"),
  illumToggle: document.getElementById("illumToggle"),
  shadowToggle: document.getElementById("shadowToggle"),
  resetBtn: document.getElementById("resetBtn"),
  imageModal: document.getElementById("imageModal"),
  modalBackdrop: document.getElementById("modalBackdrop"),
  modalImg: document.getElementById("modalImg"),
  modalTitle: document.getElementById("modalTitle"),
  modalMeta: document.getElementById("modalMeta"),
  modalPrevBtn: document.getElementById("modalPrevBtn"),
  modalNextBtn: document.getElementById("modalNextBtn"),
  modalCloseBtn: document.getElementById("modalCloseBtn"),
};

let modalGallery = [];
let modalIndex = 0;

function openImageModal(items, index = 0) {
  if (!items || items.length === 0) return;
  modalGallery = items;
  modalIndex = Math.max(0, Math.min(index, items.length - 1));
  renderModalSlide();
  els.imageModal.classList.remove("hidden");
}

function renderModalSlide() {
  const item = modalGallery[modalIndex];
  if (!item) return;
  els.modalImg.src = item.src;
  els.modalTitle.textContent = item.title || "Image Preview";
  els.modalMeta.textContent = item.meta || "";
  const multi = modalGallery.length > 1;
  els.modalPrevBtn.classList.toggle("hidden", !multi);
  els.modalNextBtn.classList.toggle("hidden", !multi);
}

function closeImageModal() {
  els.imageModal.classList.add("hidden");
}

function setStatus(text, busy = false) {
  els.statusBadge.textContent = text;
  els.statusBadge.classList.toggle("busy", busy);
}

function showError(msg) {
  if (!msg) {
    els.errorBanner.classList.add("hidden");
    els.errorBanner.textContent = "";
  } else {
    els.errorBanner.textContent = msg;
    els.errorBanner.classList.remove("hidden");
  }
}

function readParams() {
  return {
    use_otsu: els.otsuToggle.checked,
    threshold_value: parseFloat(els.threshSlider.value),
    ridge_alpha: parseFloat(els.ridgeSlider.value),
    smooth_ksize: parseInt(els.ksizeSelect.value, 10),
    smooth_sigma: parseFloat(els.sigmaSlider.value),
    min_area: parseInt(els.minAreaSlider.value, 10),
    apply_thinning: els.thinToggle.checked,
    normalize_illumination: els.illumToggle.checked,
    suppress_shadows: els.shadowToggle.checked,
  };
}

function syncReadouts() {
  els.threshSlider.disabled = els.otsuToggle.checked;
  els.threshReadout.textContent = els.otsuToggle.checked
    ? "Auto"
    : parseFloat(els.threshSlider.value).toFixed(2);
  els.ridgeReadout.textContent = parseFloat(els.ridgeSlider.value).toFixed(2);
  els.sigmaReadout.textContent = parseFloat(els.sigmaSlider.value).toFixed(2);
  els.minAreaReadout.textContent = els.minAreaSlider.value;
}

function stopPlayback() {
  if (state.playTimer !== null) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  els.playBtn.textContent = "Play";
  els.playBtn.classList.remove("playing");
}

function configureDatasetControls(datasetKey) {
  const cfg = state.datasets[datasetKey];
  if (!cfg) return;
  els.frameSlider.min = cfg.min_frame;
  els.frameSlider.max = cfg.max_frame;
  els.frameNumberInput.min = cfg.min_frame;
  els.frameNumberInput.max = cfg.max_frame;
  els.frameRangeLabel.textContent = `/ ${cfg.max_frame}`;

  const frame = state.frameByDataset[datasetKey] ?? cfg.default_frame;
  const clampedFrame = Math.min(Math.max(frame, cfg.min_frame), cfg.max_frame);
  els.frameSlider.value = clampedFrame;
  els.frameNumberInput.value = clampedFrame;

  const ref = state.refByDataset[datasetKey] ?? cfg.ref_frame;
  els.refFrameInput.min = 1;
  els.refFrameInput.max = cfg.max_frame;
  els.refFrameInput.value = ref;
  els.datasetHint.textContent = cfg.description;
}

function updateUploadSlotUI(slotKey, file) {
  const map = {
    reference: { name: els.refFileName, thumb: els.refThumb, clear: els.clearRefBtn, fallback: "No file selected" },
    current: { name: els.currFileName, thumb: els.currThumb, clear: els.clearCurrBtn, fallback: "No file selected" },
    groundtruth: { name: els.gtFileName, thumb: els.gtThumb, clear: els.clearGtBtn, fallback: "For IoU, Precision, Recall & F1" },
  };
  const ui = map[slotKey];
  const card = ui.name.closest(".picker-card");

  if (file) {
    ui.name.textContent = `${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`;
    ui.thumb.src = URL.createObjectURL(file);
    ui.thumb.classList.remove("hidden");
    ui.clear.classList.remove("hidden");
    card.classList.add("has-file");
  } else {
    ui.name.textContent = ui.fallback;
    ui.thumb.removeAttribute("src");
    ui.thumb.classList.add("hidden");
    ui.clear.classList.add("hidden");
    card.classList.remove("has-file");
  }

  const ready = Boolean(state.files.reference && state.files.current);
  els.analyzeUploadBtn.disabled = !ready;
  els.swapUploadBtn.disabled = !ready;
}

function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  document.querySelectorAll(".preset-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === name);
  });
  els.otsuToggle.checked = p.otsu;
  els.threshSlider.value = String(p.thresh);
  els.ridgeSlider.value = String(p.ridge);
  els.ksizeSelect.value = String(p.ksize);
  els.sigmaSlider.value = String(p.sigma);
  els.minAreaSlider.value = String(p.minArea);
  els.thinToggle.checked = p.thin;
  els.illumToggle.checked = p.illum;
  els.shadowToggle.checked = p.shadow;
  scheduleAnalysis();
}

function renderPayload(data) {
  state.lastPayload = data;
  els.downloadBtn.disabled = false;
  els.sourceLabel.textContent = data.source_label;
  els.resolutionLabel.textContent = `${data.resolution} px`;
  els.gtBadge.classList.toggle("hidden", !data.has_groundtruth);

  const f = data.final;
  const b = data.basic;
  document.getElementById("kpiObjects").textContent = String(f.object_count);
  document.getElementById("kpiObjectsSub").textContent = `Basic: ${b.object_count}`;
  document.getElementById("kpiTime").textContent = `${f.elapsed_ms.toFixed(1)} ms`;
  document.getElementById("kpiTimeSub").textContent = `Basic: ${b.elapsed_ms.toFixed(1)} ms`;

  if (f.metrics && b.metrics) {
    const iouDelta = f.metrics.iou - b.metrics.iou;
    const f1Delta = f.metrics.f1 - b.metrics.f1;
    document.getElementById("kpiThirdLabel").textContent = "IoU Score";
    document.getElementById("kpiThirdValue").textContent = f.metrics.iou.toFixed(4);
    document.getElementById("kpiThirdSub").textContent =
      `vs Basic: ${iouDelta >= 0 ? "+" : ""}${iouDelta.toFixed(4)}`;
    document.getElementById("kpiFourthLabel").textContent = "F1-Score";
    document.getElementById("kpiFourthValue").textContent = f.metrics.f1.toFixed(4);
    document.getElementById("kpiFourthSub").textContent =
      `vs Basic: ${f1Delta >= 0 ? "+" : ""}${f1Delta.toFixed(4)}`;
  } else {
    document.getElementById("kpiThirdLabel").textContent = "Resolution";
    document.getElementById("kpiThirdValue").textContent = data.resolution;
    document.getElementById("kpiThirdSub").textContent = "No ground truth attached";
    document.getElementById("kpiFourthLabel").textContent = "Ridge Alpha";
    document.getElementById("kpiFourthValue").textContent = parseFloat(els.ridgeSlider.value).toFixed(2);
    document.getElementById("kpiFourthSub").textContent = els.otsuToggle.checked ? "Otsu threshold" : "Fixed threshold";
  }

  const imgs = data.images;
  document.getElementById("imgReference").src = imgs.reference;
  document.getElementById("imgCurrent").src = imgs.current;
  document.getElementById("imgFinalMask").src = imgs.final_mask;
  document.getElementById("imgFinalAnnotated").src = imgs.final_annotated;

  document.getElementById("stage1Img").src = imgs.current;
  document.getElementById("stage2Img").src = imgs.smoothed;
  document.getElementById("stage3Img").src = imgs.ridge;
  document.getElementById("stage4Img").src = imgs.final_mask;
  document.getElementById("stage5Img").src = imgs.stage5;
  document.getElementById("stage5Caption").textContent = imgs.stage5_label;
  document.getElementById("stage6Img").src = imgs.final_annotated;
  document.getElementById("stage6Caption").textContent = `6. Final Object Detections (${f.object_count})`;

  document.getElementById("cmpBasicMask").src = imgs.basic_mask;
  document.getElementById("cmpBasicAnnotated").src = imgs.basic_annotated;
  document.getElementById("cmpBasicCaption").textContent = `Basic Detections (${b.object_count})`;
  document.getElementById("cmpFinalMask").src = imgs.final_mask;
  document.getElementById("cmpFinalAnnotated").src = imgs.final_annotated;
  document.getElementById("cmpFinalCaption").textContent = `Final Detections (${f.object_count})`;

  document.getElementById("tableCountBadge").textContent = `${f.object_count} object${f.object_count === 1 ? "" : "s"}`;
  const detBody = document.getElementById("detectionsBody");
  if (f.detections.length === 0) {
    detBody.innerHTML = '<tr><td colspan="6" class="empty-cell">No foreground objects met the minimum area filter.</td></tr>';
  } else {
    detBody.innerHTML = f.detections
      .map(
        (d) => `
      <tr>
        <td>#${d.id}</td>
        <td>${d.x}</td>
        <td>${d.y}</td>
        <td>${d.width}</td>
        <td>${d.height}</td>
        <td>${d.area}</td>
      </tr>`
      )
      .join("");
  }

  const fmt = (m, k) => (m ? m[k].toFixed(4) : "—");
  document.getElementById("compareBody").innerHTML = `
    <tr>
      <td>Basic (Raw Subtraction + Threshold)</td>
      <td>${b.object_count}</td>
      <td>${b.elapsed_ms.toFixed(2)}</td>
      <td>${fmt(b.metrics, "iou")}</td>
      <td>${fmt(b.metrics, "precision")}</td>
      <td>${fmt(b.metrics, "recall")}</td>
      <td>${fmt(b.metrics, "f1")}</td>
    </tr>
    <tr class="winner-row">
      <td><strong>Final (Smooth + Ridge + Morphology)</strong></td>
      <td><strong>${f.object_count}</strong></td>
      <td>${f.elapsed_ms.toFixed(2)}</td>
      <td><strong>${fmt(f.metrics, "iou")}</strong></td>
      <td><strong>${fmt(f.metrics, "precision")}</strong></td>
      <td><strong>${fmt(f.metrics, "recall")}</strong></td>
      <td><strong>${fmt(f.metrics, "f1")}</strong></td>
    </tr>`;
}

async function runSampleAnalysis() {
  if (state.sourceMode !== "dataset") return;
  showError("");
  setStatus("Analyzing...", true);

  const frameNum = parseInt(els.frameSlider.value, 10);
  const refFrame = parseInt(els.refFrameInput.value, 10) || undefined;
  state.frameByDataset[state.dataset] = frameNum;
  if (refFrame) state.refByDataset[state.dataset] = refFrame;

  try {
    const res = await fetch("/api/analyze-sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: state.dataset,
        frame_num: frameNum,
        ref_frame: refFrame,
        ...readParams(),
      }),
    });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Analysis failed");
    renderPayload(payload);
    setStatus("Ready");
  } catch (err) {
    showError(err.message);
    setStatus("Error");
  }
}

async function runUploadAnalysis() {
  if (!state.files.reference || !state.files.current) {
    showError("Choose both a Reference/Background image and a Current image first.");
    return;
  }
  showError("");
  setStatus("Analyzing upload...", true);

  const form = new FormData();
  form.append("reference", state.files.reference);
  form.append("current", state.files.current);
  if (state.files.groundtruth) {
    form.append("groundtruth", state.files.groundtruth);
  }
  const params = readParams();
  Object.entries(params).forEach(([k, v]) => form.append(k, String(v)));

  try {
    const res = await fetch("/api/analyze-upload", { method: "POST", body: form });
    const payload = await res.json();
    if (!res.ok) throw new Error(payload.detail || "Upload analysis failed");
    renderPayload(payload);
    setStatus("Ready");
  } catch (err) {
    showError(err.message);
    setStatus("Error");
  }
}

function scheduleAnalysis() {
  syncReadouts();
  clearTimeout(state.debounceTimer);
  if (state.sourceMode === "upload") {
    if (state.files.reference && state.files.current) {
      setStatus("Click Analyze Pair");
    }
    return;
  }
  state.debounceTimer = setTimeout(() => {
    runSampleAnalysis();
  }, 120);
}

function bindFilePicker(inputEl, clearBtn, slotKey) {
  const card = inputEl.closest(".picker-card");
  const setFile = (file) => {
    state.files[slotKey] = file || null;
    updateUploadSlotUI(slotKey, state.files[slotKey]);
    if (state.files.reference && state.files.current) {
      setStatus("Click Analyze Pair");
    } else {
      setStatus("Ready");
    }
  };

  inputEl.addEventListener("change", () => setFile(inputEl.files[0]));
  clearBtn.addEventListener("click", () => {
    inputEl.value = "";
    setFile(null);
  });

  card.addEventListener("dragover", (e) => {
    e.preventDefault();
    card.classList.add("dragover");
  });
  card.addEventListener("dragleave", () => card.classList.remove("dragover"));
  card.addEventListener("drop", (e) => {
    e.preventDefault();
    card.classList.remove("dragover");
    setFile(e.dataTransfer.files[0]);
  });
}

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    stopPlayback();
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.sourceMode = btn.dataset.mode;

    if (state.sourceMode === "upload") {
      els.sourceModeBadge.textContent = "Upload";
      els.datasetPickerPane.classList.add("hidden");
      els.uploadPickerPane.classList.remove("hidden");
      showError("");
      setStatus(state.files.reference && state.files.current ? "Click Analyze Pair" : "Ready");
    } else {
      els.sourceModeBadge.textContent = "Dataset";
      els.uploadPickerPane.classList.add("hidden");
      els.datasetPickerPane.classList.remove("hidden");
      runSampleAnalysis();
    }
  });
});

els.sceneSelect.addEventListener("change", () => {
  stopPlayback();
  state.dataset = els.sceneSelect.value;
  configureDatasetControls(state.dataset);
  runSampleAnalysis();
});

els.frameSlider.addEventListener("input", () => {
  els.frameNumberInput.value = els.frameSlider.value;
  scheduleAnalysis();
});

els.frameNumberInput.addEventListener("change", () => {
  const cfg = state.datasets[state.dataset];
  const min = cfg ? cfg.min_frame : 1;
  const max = cfg ? cfg.max_frame : 2050;
  const val = Math.min(Math.max(parseInt(els.frameNumberInput.value, 10) || min, min), max);
  els.frameNumberInput.value = val;
  els.frameSlider.value = val;
  scheduleAnalysis();
});

els.refFrameInput.addEventListener("change", () => {
  scheduleAnalysis();
});

els.defaultRefBtn.addEventListener("click", () => {
  const cfg = state.datasets[state.dataset];
  if (!cfg) return;
  delete state.refByDataset[state.dataset];
  els.refFrameInput.value = cfg.ref_frame;
  scheduleAnalysis();
});

document.querySelectorAll(".view-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".view-tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
  });
});

document.querySelectorAll(".step-btn[data-step]").forEach((btn) => {
  btn.addEventListener("click", () => {
    stopPlayback();
    const delta = parseInt(btn.dataset.step, 10);
    const min = parseInt(els.frameSlider.min, 10);
    const max = parseInt(els.frameSlider.max, 10);
    const next = Math.min(Math.max(parseInt(els.frameSlider.value, 10) + delta, min), max);
    els.frameSlider.value = next;
    els.frameNumberInput.value = next;
    scheduleAnalysis();
  });
});

els.playBtn.addEventListener("click", () => {
  if (state.playTimer !== null) {
    stopPlayback();
    return;
  }
  els.playBtn.textContent = "Pause";
  els.playBtn.classList.add("playing");
  state.playTimer = setInterval(() => {
    const min = parseInt(els.frameSlider.min, 10);
    const max = parseInt(els.frameSlider.max, 10);
    const next = parseInt(els.frameSlider.value, 10) + 2;
    const target = next > max ? min : next;
    els.frameSlider.value = target;
    els.frameNumberInput.value = target;
    runSampleAnalysis();
  }, 650);
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
});

[
  els.otsuToggle,
  els.threshSlider,
  els.ridgeSlider,
  els.ksizeSelect,
  els.sigmaSlider,
  els.minAreaSlider,
  els.thinToggle,
  els.illumToggle,
  els.shadowToggle,
].forEach((el) =>
  el.addEventListener("input", () => {
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    scheduleAnalysis();
  })
);

els.resetBtn.addEventListener("click", () => applyPreset("recommended"));

els.swapUploadBtn.addEventListener("click", () => {
  const prevRef = state.files.reference;
  state.files.reference = state.files.current;
  state.files.current = prevRef;
  updateUploadSlotUI("reference", state.files.reference);
  updateUploadSlotUI("current", state.files.current);
  if (state.files.reference && state.files.current) {
    setStatus("Click Analyze Pair");
  }
});

els.analyzeUploadBtn.addEventListener("click", runUploadAnalysis);

els.downloadBtn.addEventListener("click", () => {
  if (!state.lastPayload) return;
  const a = document.createElement("a");
  a.href = state.lastPayload.images.final_annotated;
  a.download = "motion_detection_result.png";
  a.click();
});

bindFilePicker(els.refFileInput, els.clearRefBtn, "reference");
bindFilePicker(els.currFileInput, els.clearCurrBtn, "current");
bindFilePicker(els.gtFileInput, els.clearGtBtn, "groundtruth");

[
  { el: els.refThumb, title: "Uploaded Reference / Background", nameEl: els.refFileName },
  { el: els.currThumb, title: "Uploaded Current Frame", nameEl: els.currFileName },
  { el: els.gtThumb, title: "Uploaded Ground-Truth Mask", nameEl: els.gtFileName },
].forEach(({ el, title, nameEl }) => {
  el.title = "Click to enlarge";
  el.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!el.src) return;
    openImageModal([{ src: el.src, title, meta: nameEl.textContent }], 0);
  });
});

document.querySelectorAll(".image-card img").forEach((imgEl) => {
  imgEl.title = "Click to enlarge";
  imgEl.addEventListener("click", () => {
    if (!imgEl.src) return;
    const panel = imgEl.closest(".tab-panel");
    const cards = Array.from((panel || document).querySelectorAll(".image-card img")).filter((i) => i.src);
    const items = cards.map((i) => ({
      src: i.src,
      title: i.closest(".image-card")?.querySelector("figcaption")?.textContent || "Result Preview",
      meta: `${i.naturalWidth}x${i.naturalHeight} px`,
    }));
    const idx = Math.max(0, cards.indexOf(imgEl));
    openImageModal(items, idx);
  });
});

els.modalBackdrop.addEventListener("click", closeImageModal);
els.modalCloseBtn.addEventListener("click", closeImageModal);
els.modalPrevBtn.addEventListener("click", () => {
  if (modalGallery.length <= 1) return;
  modalIndex = (modalIndex - 1 + modalGallery.length) % modalGallery.length;
  renderModalSlide();
});
els.modalNextBtn.addEventListener("click", () => {
  if (modalGallery.length <= 1) return;
  modalIndex = (modalIndex + 1) % modalGallery.length;
  renderModalSlide();
});
document.addEventListener("keydown", (e) => {
  if (els.imageModal.classList.contains("hidden")) return;
  if (e.key === "Escape") closeImageModal();
  if (e.key === "ArrowLeft") els.modalPrevBtn.click();
  if (e.key === "ArrowRight") els.modalNextBtn.click();
});

(async function init() {
  syncReadouts();
  try {
    const res = await fetch("/api/datasets");
    const data = await res.json();
    state.datasets = data.datasets || {};
    if (Object.keys(state.datasets).length > 0) {
      els.sceneSelect.innerHTML = Object.entries(state.datasets)
        .map(([key, cfg]) => `<option value="${key}">${cfg.title}</option>`)
        .join("");
      els.sceneSelect.value = state.dataset;
    }
    configureDatasetControls(state.dataset);
    await runSampleAnalysis();
  } catch (err) {
    showError("Could not initialize backend datasets: " + err.message);
  }
})();
