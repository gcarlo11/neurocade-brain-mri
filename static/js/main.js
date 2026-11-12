/**
 * @file main.js
 * Main Controller, DOM Event Coordinator, and Application Bootstrapper for NeuroCADe.
 * 
 * Orchestrates user interactions, REST API calls, 60 FPS Canvas rendering,
 * and input validation (Equivalence Partitioning & Boundary Value Analysis).
 */

import { BRANCH_DESCRIPTIONS, state } from "./state.js";
import { fmtComma, showAlert, hideAlert } from "./utils.js";
import { fetchHealth, fetchSamples, runPredictionApi } from "./api.js";
import {
  renderInteractivePanels,
  applyPredictionResult,
  attachCanvasInspector,
  exportClinicalReportPng,
  exportTelemetryJson,
} from "./renderer.js";

// DOM Element Reference Cache
const dom = {
  headerCalibBadge: document.getElementById("header-calib-badge"),
  headerDeviceText: document.getElementById("header-device-text"),
  headerStatusDot: document.getElementById("header-status-dot"),

  tabButtons: document.querySelectorAll(".tab-trigger"),
  tabPanelSamples: document.getElementById("tab-panel-samples"),
  tabPanelUpload: document.getElementById("tab-panel-upload"),

  filterPills: document.querySelectorAll(".filter-pill"),
  sampleListContainer: document.getElementById("sample-list-container"),

  fileUploadInput: document.getElementById("file-upload-input"),
  uploadDropzone: document.getElementById("upload-dropzone"),
  selectedFileBox: document.getElementById("selected-file-box"),
  selectedFileName: document.getElementById("selected-file-name"),
  selectedFileSize: document.getElementById("selected-file-size"),
  btnRunUpload: document.getElementById("btn-run-upload"),

  selectExperiment: document.getElementById("select-experiment"),
  badgeExperimentStatus: document.getElementById("badge-experiment-status"),

  selectBranchMode: document.getElementById("select-branch-mode"),
  branchModeDescription: document.getElementById("branch-mode-description"),

  sliderTau: document.getElementById("slider-tau"),
  labelTauValue: document.getElementById("label-tau-value"),
  inputTauDirect: document.getElementById("input-tau-direct"),
  btnApplyTau: document.getElementById("btn-apply-tau"),
  btnResetTau: document.getElementById("btn-reset-tau"),

  sliderOpacity: document.getElementById("slider-opacity"),
  labelOpacityValue: document.getElementById("label-opacity-value"),

  switchGtContour: document.getElementById("switch-gt-contour"),
  gtSwitchSubtitle: document.getElementById("gt-switch-subtitle"),
  switchRoiContour: document.getElementById("switch-roi-contour"),

  calibStText: document.getElementById("calib-st-text"),
  calibAeText: document.getElementById("calib-ae-text"),

  errorAlertBanner: document.getElementById("error-alert-banner"),
  errorAlertTitle: document.getElementById("error-alert-title"),
  errorAlertMessage: document.getElementById("error-alert-message"),
  btnCloseAlert: document.getElementById("btn-close-alert"),

  kpiVerdictCard: document.getElementById("kpi-verdict-card"),
  kpiVerdictBadge: document.getElementById("kpi-verdict-badge"),
  kpiVerdictValue: document.getElementById("kpi-verdict-value"),
  kpiVerdictRule: document.getElementById("kpi-verdict-rule"),

  kpiScoreValue: document.getElementById("kpi-score-value"),
  kpiStSubscore: document.getElementById("kpi-st-subscore"),
  kpiAeSubscore: document.getElementById("kpi-ae-subscore"),

  kpiRoiCoverage: document.getElementById("kpi-roi-coverage"),
  kpiLesionPct: document.getElementById("kpi-lesion-pct"),
  kpiLesionPixels: document.getElementById("kpi-lesion-pixels"),

  kpiLatencyBadge: document.getElementById("kpi-latency-badge"),
  kpiDiceValue: document.getElementById("kpi-dice-value"),
  kpiIouLabel: document.getElementById("kpi-iou-label"),
  kpiIouValue: document.getElementById("kpi-iou-value"),

  panel1MetaTag: document.getElementById("panel1-meta-tag"),
  panel1Filename: document.getElementById("panel1-filename"),
  colorbarMaxLabel: document.getElementById("colorbar-max-label"),
  panel3AlphaTag: document.getElementById("panel3-alpha-tag"),
  panel4TauTag: document.getElementById("panel4-tau-tag"),

  canvasOriginal: document.getElementById("canvas-original"),
  canvasHeatmap: document.getElementById("canvas-heatmap"),
  canvasOverlay: document.getElementById("canvas-overlay"),
  canvasBinary: document.getElementById("canvas-binary"),

  inspCoords: document.getElementById("insp-coords"),
  inspScore: document.getElementById("insp-score"),
  inspZone: document.getElementById("insp-zone"),

  btnExportJson: document.getElementById("btn-export-json"),
  btnExportPng: document.getElementById("btn-export-png"),
};

/**
 * Validate and apply a new segmentation threshold tau (supports BVA boundary testing).
 * @param {number|string} rawInput
 * @param {boolean} fromDirectInput
 */
function applyThresholdTau(rawInput, fromDirectInput = false) {
  const parsed = Number(String(rawInput).replace(",", "."));
  if (Number.isNaN(parsed)) {
    showAlert(
      "Nilai ambang batas segmentasi (τ) harus berupa angka desimal yang valid.",
      "Peringatan Analisis Nilai Batas (BVA)"
    );
    return;
  }

  if (parsed < 0.0 || parsed > 1.0) {
    showAlert(
      `Nilai ambang batas τ = ${fmtComma(parsed, 4)} ditolak karena berada di luar rentang sah [0,00; 1,00]. Nilai dikembalikan ke batas terdekat.`,
      "Penolakan Nilai Batas (Boundary Value Analysis - HTTP 422)"
    );
    const clamped = Math.max(0.0, Math.min(1.0, parsed));
    state.currentTau = clamped;
    dom.sliderTau.value = String(clamped);
    dom.inputTauDirect.value = clamped.toFixed(5);
    dom.labelTauValue.textContent = fmtComma(clamped, 5);
    renderInteractivePanels(dom);
    return;
  }

  if (fromDirectInput) {
    hideAlert();
  }
  state.currentTau = parsed;
  dom.sliderTau.value = String(parsed);
  dom.inputTauDirect.value = parsed.toFixed(5);
  dom.labelTauValue.textContent = fmtComma(parsed, 5);
  renderInteractivePanels(dom);
}

/**
 * Render the list of built-in test samples in the sidebar gallery.
 */
function renderSampleGallery() {
  dom.sampleListContainer.innerHTML = "";
  const filtered = state.samples.filter((s) => {
    if (state.sampleFilter === "all") return true;
    return s.category === state.sampleFilter;
  });

  filtered.forEach((sample) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `sample-item ${state.activeSampleId === sample.id ? "active" : ""}`;
    btn.dataset.sampleId = sample.id;

    const badgeClass = sample.category === "tumor" ? "badge-rose" : "badge-emerald";
    const badgeLabel = sample.category === "tumor" ? "Glioma" : "Normal";

    btn.innerHTML = `
      <img class="sample-thumb" src="/${sample.image_path}" alt="${sample.title}" loading="lazy" />
      <div class="sample-info">
        <div class="sample-title-row">
          <span class="sample-name">${sample.title}</span>
          <span class="badge ${badgeClass}">${badgeLabel}</span>
        </div>
        <span class="sample-desc">${sample.description}</span>
      </div>
    `;

    btn.addEventListener("click", () => {
      state.activeSampleId = sample.id;
      state.uploadedFile = null;
      renderSampleGallery();
      runPrediction({ sampleId: sample.id });
    });

    dom.sampleListContainer.appendChild(btn);
  });
}

/**
 * Execute inference via API using either sample_id or uploaded File.
 * @param {Object} options
 * @param {string|null} [options.sampleId]
 * @param {File|null} [options.file]
 */
async function runPrediction({ sampleId = null, file = null } = {}) {
  try {
    hideAlert();
    dom.kpiVerdictBadge.textContent = "MEMPROSES...";

    const res = await runPredictionApi({
      sampleId,
      file,
      tau: state.currentTau,
      branchMode: state.branchMode,
      checkpointKey: state.selectedCheckpointKey,
    });

    if (!res.ok) {
      const msg = res.data.detail || "Terjadi kesalahan saat memproses citra pada peladen.";
      showAlert(msg, `Penolakan Masukan (HTTP ${res.status})`);
      dom.kpiVerdictBadge.textContent = "GALAT VALIDASI";
      return;
    }

    await applyPredictionResult(res.data, dom);
  } catch (err) {
    showAlert(
      `Gagal menghubungi peladen inferensi FastAPI: ${err.message}`,
      "Galat Koneksi Jaringan"
    );
  }
}

/**
 * Handle selected upload file.
 * @param {File} file
 */
function handleSelectedUploadFile(file) {
  state.uploadedFile = file;
  dom.selectedFileBox.style.display = "flex";
  dom.selectedFileName.textContent = file.name;
  dom.selectedFileSize.textContent = `${(file.size / 1024).toFixed(1)} KB`;
  dom.btnRunUpload.disabled = false;
}

/**
 * Handle model/experiment dropdown change.
 */
function onModelSelectionChanged() {
  const expId = dom.selectExperiment ? dom.selectExperiment.value : "k4";
  const variant = "final";

  state.selectedExperiment = expId;
  state.selectedVariant = variant;
  state.selectedCheckpointKey = `${expId}_final`;

  const expMeta = state.availableExperiments.find((e) => e.id === expId);
  if (expMeta) {
    const c = expMeta.calibration;
    state.defaultTauStar = c.tau_star;
    if (dom.calibStText) {
      dom.calibStText.textContent = `${fmtComma(c.q_st_a, 5)} ; ${fmtComma(c.q_st_b, 5)}`;
    }
    if (dom.calibAeText) {
      dom.calibAeText.textContent = `${fmtComma(c.q_ae_a, 5)} ; ${fmtComma(c.q_ae_b, 5)}`;
    }
    if (dom.btnResetTau) {
      dom.btnResetTau.textContent = `Reset ke Ambang Model (τ* = ${fmtComma(c.tau_star, 5)})`;
    }
    if (dom.badgeExperimentStatus) {
      dom.badgeExperimentStatus.textContent = expMeta.status || "Terkalibrasi";
      dom.badgeExperimentStatus.className = `badge ${
        expMeta.status && expMeta.status.includes("Pulih") ? "badge-emerald" : "badge-rose"
      }`;
    }
    if (dom.branchModeDescription) {
      dom.branchModeDescription.textContent = `${expMeta.name}. ${expMeta.description}`;
    }

    // Clamp tau to [0, 1] for interactive display
    const clampedTau = Math.max(0.0, Math.min(1.0, c.tau_star));
    applyThresholdTau(clampedTau, true);
  }

  if (state.uploadedFile) {
    runPrediction({ file: state.uploadedFile });
  } else if (state.activeSampleId) {
    runPrediction({ sampleId: state.activeSampleId });
  }
}

/**
 * Initialize event listeners and fetch initial health & sample catalog.
 */
export async function initApp() {
  // 1. Tab switching
  dom.tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      dom.tabButtons.forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      dom.tabPanelSamples.classList.toggle("active", target === "samples");
      dom.tabPanelUpload.classList.toggle("active", target === "upload");
    });
  });

  // 2. Sample category filter pills
  dom.filterPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      state.sampleFilter = pill.dataset.filter;
      dom.filterPills.forEach((p) => p.classList.toggle("active", p === pill));
      renderSampleGallery();
    });
  });

  // 3. File upload dropzone & input
  dom.uploadDropzone.addEventListener("click", () => dom.fileUploadInput.click());
  dom.uploadDropzone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dom.uploadDropzone.classList.add("drag-over");
  });
  dom.uploadDropzone.addEventListener("dragleave", () => {
    dom.uploadDropzone.classList.remove("drag-over");
  });
  dom.uploadDropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dom.uploadDropzone.classList.remove("drag-over");
    if (ev.dataTransfer.files && ev.dataTransfer.files.length > 0) {
      handleSelectedUploadFile(ev.dataTransfer.files[0]);
    }
  });
  dom.fileUploadInput.addEventListener("change", (ev) => {
    if (ev.target.files && ev.target.files.length > 0) {
      handleSelectedUploadFile(ev.target.files[0]);
    }
  });

  dom.btnRunUpload.addEventListener("click", () => {
    if (state.uploadedFile) {
      state.activeSampleId = null;
      renderSampleGallery();
      runPrediction({ file: state.uploadedFile });
    }
  });

  // 4. Model & Experiment Selection
  if (dom.selectExperiment) {
    dom.selectExperiment.addEventListener("change", onModelSelectionChanged);
  }

  // 5. Branch Mode Selector
  dom.selectBranchMode.addEventListener("change", (ev) => {
    state.branchMode = ev.target.value;
    dom.branchModeDescription.textContent =
      BRANCH_DESCRIPTIONS[state.branchMode] || BRANCH_DESCRIPTIONS.combined;
    if (state.uploadedFile) {
      runPrediction({ file: state.uploadedFile });
    } else if (state.activeSampleId) {
      runPrediction({ sampleId: state.activeSampleId });
    }
  });

  // 6. Real-time Threshold Tau Slider & Direct Input
  dom.sliderTau.addEventListener("input", (ev) => {
    applyThresholdTau(ev.target.value, false);
  });
  dom.btnApplyTau.addEventListener("click", () => {
    applyThresholdTau(dom.inputTauDirect.value, true);
  });
  dom.inputTauDirect.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      applyThresholdTau(dom.inputTauDirect.value, true);
    }
  });
  dom.btnResetTau.addEventListener("click", () => {
    hideAlert();
    applyThresholdTau(state.defaultTauStar, true);
  });

  // 7. Real-time Opacity Slider
  dom.sliderOpacity.addEventListener("input", (ev) => {
    const pct = Number(ev.target.value);
    state.currentOpacity = pct / 100.0;
    dom.labelOpacityValue.textContent = `${pct}%`;
    renderInteractivePanels(dom);
  });

  // 8. Contour Switches
  dom.switchGtContour.addEventListener("click", () => {
    state.showGtContour = !state.showGtContour;
    dom.switchGtContour.setAttribute("aria-checked", String(state.showGtContour));
    renderInteractivePanels(dom);
  });
  dom.switchRoiContour.addEventListener("click", () => {
    state.showRoiContour = !state.showRoiContour;
    dom.switchRoiContour.setAttribute("aria-checked", String(state.showRoiContour));
    renderInteractivePanels(dom);
  });

  dom.btnCloseAlert.addEventListener("click", hideAlert);

  // 9. Canvas hover inspectors & export buttons
  [dom.canvasOriginal, dom.canvasHeatmap, dom.canvasOverlay, dom.canvasBinary].forEach(
    (canvasEl) => attachCanvasInspector(canvasEl, dom)
  );
  dom.btnExportPng.addEventListener("click", () => exportClinicalReportPng(dom));
  dom.btnExportJson.addEventListener("click", () => exportTelemetryJson(dom));

  // 10. Fetch Health & Samples on Startup
  try {
    const [health, samplesData] = await Promise.all([
      fetchHealth(),
      fetchSamples(),
    ]);

    if (health.status === "ok") {
      const devLabel = health.device.toUpperCase();
      dom.headerDeviceText.textContent = `Peladen Aktif (${devLabel} • In-Memory)`;
      state.availableExperiments = health.available_experiments || [];
      state.availableCheckpoints = health.available_checkpoints || [];
      state.selectedCheckpointKey = health.default_checkpoint || "k4_final";

      const c = health.calibration;
      state.defaultTauStar = c.tau_star;
      state.currentTau = c.tau_star;
      if (dom.calibStText) {
        dom.calibStText.textContent = `${fmtComma(c.q_st_a, 5)} ; ${fmtComma(c.q_st_b, 5)}`;
      }
      if (dom.calibAeText) {
        dom.calibAeText.textContent = `${fmtComma(c.q_ae_a, 5)} ; ${fmtComma(c.q_ae_b, 5)}`;
      }
      if (dom.btnResetTau) {
        dom.btnResetTau.textContent = `Reset ke Ambang Model (τ* = ${fmtComma(c.tau_star, 5)})`;
      }
    }

    if (samplesData.samples && samplesData.samples.length > 0) {
      state.samples = samplesData.samples;
      const params = new URLSearchParams(window.location.search);
      const qSample = params.get("sample");
      const qBranch = params.get("branch");
      const qModel = params.get("model");
      const qVariant = params.get("variant");
      const qTau = params.get("tau");
      const qAlert = params.get("alert");

      if (qModel && dom.selectExperiment) {
        dom.selectExperiment.value = qModel;
        state.selectedExperiment = qModel;
      }
      state.selectedVariant = "final";
      state.selectedCheckpointKey = `${state.selectedExperiment}_final`;

      if (qBranch && BRANCH_DESCRIPTIONS[qBranch]) {
        state.branchMode = qBranch;
        dom.selectBranchMode.value = qBranch;
        dom.branchModeDescription.textContent = BRANCH_DESCRIPTIONS[qBranch];
      }

      const firstTumor =
        state.samples.find((s) => s.category === "tumor") || state.samples[0];
      const targetSample =
        state.samples.find((s) => s.id === qSample) || firstTumor;
      state.activeSampleId = targetSample.id;
      renderSampleGallery();
      await runPrediction({ sampleId: targetSample.id });

      if (qTau !== null) {
        applyThresholdTau(qTau, true);
      }
      if (qAlert === "ep_pdf") {
        showAlert(
          "Format berkas '.pdf' tidak didukung. Sistem hanya menerima citra format .png, .jpg, atau .jpeg.",
          "Penolakan Masukan (HTTP 400 - Equivalence Partitioning EP-06)"
        );
      }
    }
  } catch (err) {
    dom.headerDeviceText.textContent = "Peladen Tidak Terhubung";
    showAlert(`Gagal memuat status awal peladen: ${err.message}`);
  }
}

// Auto-bootstrap when DOM content is loaded
document.addEventListener("DOMContentLoaded", initApp);

