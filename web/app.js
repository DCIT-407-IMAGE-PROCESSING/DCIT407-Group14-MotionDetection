const state = {
  mode: "highway",
  datasets: {},
  frameByDataset: { highway: 530, office: 650, shade: 750, pedestrians: 450 },
  playTimer: null,
  debounceTimer: null,
  lastPayload: null,
  files: { reference: null, current: null, groundtruth: null },
};

const els = {
  statusBadge: document.getElementById("statusBadge"),
  downloadBtn: document.getElementById("downloadBtn"),
  errorBanner: document.getElementById("errorBanner"),
  sourceLabel: document.getElementById("sourceLabel"),
  resolutionLabel: document.getElementById("resolutionLabel"),
  sampleControls: document.getElementById("sampleControls"),
  uploadControls: document.getElementById("uploadControls"),
  frameSlider: document.getElementById("frameSlider"),
  frameReadout: document.getElementById("frameReadout"),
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
  resetBtn: document.getElementById("resetBtn"),
};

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
  els.frameReadout.textContent = `#${els.frameSlider.value}`;
}

function stopPlayback() {
  if (state.playTimer !== null) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  els.playBtn.textContent = "Play";
  els.playBtn.classList.remove("playing");
}

function configureSampleSlider(datasetKey) {
  const cfg = state.datasets[datasetKey];
  if (!cfg) return;
  els.frameSlider.min = cfg.min_frame;
  els.frameSlider.max = cfg.max_frame;
  const saved = state.frameByDataset[datasetKey] ?? cfg.default_frame;
  els.frameSlider.value = Math.min(Math.max(saved, cfg.min_frame), cfg.max_frame);
  els.frameReadout.textContent = `#${els.frameSlider.value}`;
  els.datasetHint.textContent = `${cfg.description} · Ref #${cfg.ref_frame}`;
}

function renderPayload(data) {
  state.lastPayload = data;
  els.downloadBtn.disabled = false;
  els.sourceLabel.textContent = data.source_label;
  els.resolutionLabel.textContent = `${data.resolution} px`;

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
  if (state.mode === "upload") return;
  showError("");
  setStatus("Analyzing...", true);
  const frameNum = parseInt(els.frameSlider.value, 10);
  state.frameByDataset[state.mode] = frameNum;

  try {
    const res = await fetch("/api/analyze-sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: state.mode,
        frame_num: frameNum,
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
    showError("Select both a Reference/Background frame and a Current frame before analyzing.");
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
  state.debounceTimer = setTimeout(() => {
    if (state.mode === "upload") {
      if (state.files.reference && state.files.current) runUploadAnalysis();
    } else {
      runSampleAnalysis();
    }
  }, 120);
}

function bindUploadZone(inputEl, nameEl, thumbEl, slotKey) {
  const dropzone = inputEl.closest(".dropzone");
  const handleFile = (file) => {
    if (!file) return;
    state.files[slotKey] = file;
    nameEl.textContent = file.name;
    const url = URL.createObjectURL(file);
    thumbEl.src = url;
    thumbEl.classList.remove("hidden");
  };

  inputEl.addEventListener("change", () => handleFile(inputEl.files[0]));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
  });
}

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    stopPlayback();
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.mode = btn.dataset.mode;

    if (state.mode === "upload") {
      els.sampleControls.classList.add("hidden");
      els.uploadControls.classList.remove("hidden");
      showError("");
    } else {
      els.uploadControls.classList.add("hidden");
      els.sampleControls.classList.remove("hidden");
      configureSampleSlider(state.mode);
      runSampleAnalysis();
    }
  });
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
    els.frameSlider.value = Math.min(Math.max(parseInt(els.frameSlider.value, 10) + delta, min), max);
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
    els.frameSlider.value = next > max ? min : next;
    syncReadouts();
    runSampleAnalysis();
  }, 650);
});

[
  els.frameSlider,
  els.otsuToggle,
  els.threshSlider,
  els.ridgeSlider,
  els.ksizeSelect,
  els.sigmaSlider,
  els.minAreaSlider,
  els.thinToggle,
  els.illumToggle,
].forEach((el) => el.addEventListener("input", scheduleAnalysis));

els.resetBtn.addEventListener("click", () => {
  els.otsuToggle.checked = false;
  els.threshSlider.value = "0.10";
  els.ridgeSlider.value = "0.25";
  els.ksizeSelect.value = "5";
  els.sigmaSlider.value = "1.00";
  els.minAreaSlider.value = "50";
  els.thinToggle.checked = true;
  els.illumToggle.checked = true;
  scheduleAnalysis();
});

els.analyzeUploadBtn.addEventListener("click", runUploadAnalysis);

els.downloadBtn.addEventListener("click", () => {
  if (!state.lastPayload) return;
  const a = document.createElement("a");
  a.href = state.lastPayload.images.final_annotated;
  a.download = "motion_detection_result.png";
  a.click();
});

bindUploadZone(els.refFileInput, els.refFileName, els.refThumb, "reference");
bindUploadZone(els.currFileInput, els.currFileName, els.currThumb, "current");
bindUploadZone(els.gtFileInput, els.gtFileName, els.gtThumb, "groundtruth");

(async function init() {
  syncReadouts();
  try {
    const res = await fetch("/api/datasets");
    const data = await res.json();
    state.datasets = data.datasets || {};
    configureSampleSlider(state.mode);
    await runSampleAnalysis();
  } catch (err) {
    showError("Could not initialize backend datasets: " + err.message);
  }
})();
