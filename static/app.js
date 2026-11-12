/**
 * Frontend Client Application for NeuroCADe Brain MRI Anomaly Detection System.
 *
 * Implements:
 * - Asynchronous communication with FastAPI endpoints (/api/health, /api/samples, /api/predict)
 * - Base64 binary buffer decoding into Float32Array and Uint8Array
 * - Real-time 60 FPS HTML5 Canvas rendering for threshold (tau), opacity (alpha), and contours
 * - Equivalence Partitioning (EP) and Boundary Value Analysis (BVA) validation feedback
 * - High-resolution clinical screening report PNG export
 */

(() => {
  "use strict";

  const CANVAS_SIZE = 256;
  const TOTAL_PIXELS = CANVAS_SIZE * CANVAS_SIZE;

  const BRANCH_DESCRIPTIONS = {
    combined:
      "Kombinasi deteksi anomali struktural lokal (Student-Teacher) dan konteks global (Autoencoder) dengan Teacher RadImageNet + Penalti MedMNIST.",
    local_st:
      "Mendeteksi anomali tekstur dan batas struktural fokal menggunakan kemiripan fitur lokal PDN-Small.",
    global_ae:
      "Mendeteksi anomali konteks anatomi global melalui kesalahan rekonstruksi jaringan Autoencoder.",
  };

  // Application State
  const state = {
    samples: [],
    sampleFilter: "all",
    activeSampleId: null,
    uploadedFile: null,
    uploadedGtFile: null,
    branchMode: "combined",
    selectedExperiment: "k4",
    selectedVariant: "final",
    selectedCheckpointKey: "k4_final",
    availableExperiments: [],
    availableCheckpoints: [],
    defaultTauStar: 0.01545,
    currentTau: 0.01545,
    currentOpacity: 0.55,
    showGtContour: true,
    showRoiContour: true,
    lastResponse: null,
    // Decoded TypedArrays for 60 FPS canvas manipulation
    origRgbBytes: null,       // Uint8ClampedArray (256 * 256 * 4)
    anomalyMap: null,         // Float32Array (256 * 256)
    roiMask: null,            // Uint8Array (256 * 256)
    roiEdgeMask: null,        // Uint8Array (256 * 256)
    gtMask: null,             // Uint8Array (256 * 256) or null
    gtEdgeMask: null,         // Uint8Array (256 * 256) or null
    heatmapRgb: null,         // Uint8Array (256 * 256 * 3)
    visVmax: 0.1,
    sliceScore: 0.0,
    brainPixels: 0,
  };

  // DOM Elements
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
    btnRemoveFile: document.getElementById("btn-remove-file"),

    gtUploadInput: document.getElementById("gt-upload-input"),
    gtUploadDropzone: document.getElementById("gt-upload-dropzone"),
    selectedGtBox: document.getElementById("selected-gt-box"),
    selectedGtName: document.getElementById("selected-gt-name"),
    selectedGtSize: document.getElementById("selected-gt-size"),
    btnRemoveGt: document.getElementById("btn-remove-gt"),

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
   * Format a floating-point number using Indonesian comma decimal notation.
   */
  function fmtComma(val, decimals = 5) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
      return "-";
    }
    return Number(val).toFixed(decimals).replace(".", ",");
  }

  /**
   * Decode a Base64 binary string into a Uint8Array buffer.
   */
  function base64ToUint8Array(b64) {
    const binStr = window.atob(b64);
    const len = binStr.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      bytes[i] = binStr.charCodeAt(i);
    }
    return bytes;
  }

  /**
   * Decode a Base64 binary string into a Float32Array buffer.
   */
  function base64ToFloat32Array(b64) {
    const u8 = base64ToUint8Array(b64);
    return new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength / 4);
  }

  /**
   * Compute 1-pixel morphological boundary contour from a binary Uint8Array mask.
   */
  function computeBoundaryEdges(maskU8) {
    const edges = new Uint8Array(TOTAL_PIXELS);
    for (let y = 1; y < CANVAS_SIZE - 1; y++) {
      const rowOffset = y * CANVAS_SIZE;
      for (let x = 1; x < CANVAS_SIZE - 1; x++) {
        const idx = rowOffset + x;
        if (maskU8[idx] === 1) {
          if (
            maskU8[idx - 1] === 0 ||
            maskU8[idx + 1] === 0 ||
            maskU8[idx - CANVAS_SIZE] === 0 ||
            maskU8[idx + CANVAS_SIZE] === 0
          ) {
            edges[idx] = 1;
          }
        }
      }
    }
    return edges;
  }

  /**
   * Compute RGB [r, g, b] for a normalized value in [0, 1] using the Jet colormap.
   */
  function jetColormapRgb(v) {
    const x = Math.max(0.0, Math.min(1.0, v));
    const r = Math.max(0.0, Math.min(1.0, 1.5 - Math.abs(4.0 * x - 3.0)));
    const g = Math.max(0.0, Math.min(1.0, 1.5 - Math.abs(4.0 * x - 2.0)));
    const b = Math.max(0.0, Math.min(1.0, 1.5 - Math.abs(4.0 * x - 1.0)));
    return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
  }

  /**
   * Show or hide the validation alert banner.
   */
  function showAlert(message, title = "Peringatan Validasi Sistem") {
    dom.errorAlertTitle.textContent = title;
    dom.errorAlertMessage.textContent = message;
    dom.errorAlertBanner.classList.add("visible");
  }

  function hideAlert() {
    dom.errorAlertBanner.classList.remove("visible");
  }

  /**
   * Load an image data URL into a 256x256 RGBA pixel array.
   */
  function decodeDataUrlToRgba(dataUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const off = document.createElement("canvas");
        off.width = CANVAS_SIZE;
        off.height = CANVAS_SIZE;
        const ctx = off.getContext("2d");
        ctx.drawImage(img, 0, 0, CANVAS_SIZE, CANVAS_SIZE);
        resolve(ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE).data);
      };
      img.onerror = (err) => reject(err);
      img.src = dataUrl;
    });
  }

  /**
   * Render all 4 canvases and update real-time KPI metrics at 60 FPS.
   */
  function renderInteractivePanels() {
    if (!state.origRgbBytes || !state.anomalyMap || !state.roiMask) {
      return;
    }

    const tau = state.currentTau;
    const alpha = state.currentOpacity;
    const showGt = state.showGtContour && state.gtEdgeMask !== null;
    const showRoi = state.showRoiContour && state.roiEdgeMask !== null;

    const ctx1 = dom.canvasOriginal.getContext("2d");
    const ctx2 = dom.canvasHeatmap.getContext("2d");
    const ctx3 = dom.canvasOverlay.getContext("2d");
    const ctx4 = dom.canvasBinary.getContext("2d");

    const imgData1 = ctx1.createImageData(CANVAS_SIZE, CANVAS_SIZE);
    const imgData2 = ctx2.createImageData(CANVAS_SIZE, CANVAS_SIZE);
    const imgData3 = ctx3.createImageData(CANVAS_SIZE, CANVAS_SIZE);
    const imgData4 = ctx4.createImageData(CANVAS_SIZE, CANVAS_SIZE);

    const d1 = imgData1.data;
    const d2 = imgData2.data;
    const d3 = imgData3.data;
    const d4 = imgData4.data;

    const orig = state.origRgbBytes;
    const map = state.anomalyMap;
    const roi = state.roiMask;
    const roiEdge = state.roiEdgeMask;
    const gt = state.gtMask;
    const gtEdge = state.gtEdgeMask;
    const heat = state.heatmapRgb;

    let lesionPixels = 0;
    let intersectionPixels = 0;
    let gtPixels = 0;

    // Precompute binary prediction mask for contour highlighting
    const predMask = new Uint8Array(TOTAL_PIXELS);
    for (let i = 0; i < TOTAL_PIXELS; i++) {
      if (roi[i] === 1 && map[i] >= tau) {
        predMask[i] = 1;
        lesionPixels++;
      }
      if (gt !== null) {
        if (gt[i] === 1) {
          gtPixels++;
          if (predMask[i] === 1) {
            intersectionPixels++;
          }
        }
      }
    }
    const predEdge = computeBoundaryEdges(predMask);

    for (let i = 0; i < TOTAL_PIXELS; i++) {
      const p4 = i * 4;
      const p3 = i * 3;

      const r0 = orig[p4];
      const g0 = orig[p4 + 1];
      const b0 = orig[p4 + 2];

      const inRoi = roi[i] === 1;
      const isRoiBorder = showRoi && roiEdge[i] === 1;
      const isGtBorder = showGt && gtEdge[i] === 1;

      // Panel 1: Original MRI (+ optional subtle ROI border)
      if (isRoiBorder) {
        d1[p4] = 82;
        d1[p4 + 1] = 82;
        d1[p4 + 2] = 91;
      } else {
        d1[p4] = r0;
        d1[p4 + 1] = g0;
        d1[p4 + 2] = b0;
      }
      d1[p4 + 3] = 255;

      // Panel 2: Calibrated Jet Heatmap inside ROI
      if (inRoi) {
        d2[p4] = heat[p3];
        d2[p4 + 1] = heat[p3 + 1];
        d2[p4 + 2] = heat[p3 + 2];
      } else {
        d2[p4] = 9;
        d2[p4 + 1] = 9;
        d2[p4 + 2] = 11;
      }
      d2[p4 + 3] = 255;

      // Panel 3: Brain-Masked Alpha Overlay
      if (isGtBorder) {
        d3[p4] = 34;
        d3[p4 + 1] = 211;
        d3[p4 + 2] = 238;
      } else if (inRoi) {
        d3[p4] = Math.round((1.0 - alpha) * r0 + alpha * heat[p3]);
        d3[p4 + 1] = Math.round((1.0 - alpha) * g0 + alpha * heat[p3 + 1]);
        d3[p4 + 2] = Math.round((1.0 - alpha) * b0 + alpha * heat[p3 + 2]);
      } else {
        d3[p4] = Math.round(r0 * 0.4);
        d3[p4 + 1] = Math.round(g0 * 0.4);
        d3[p4 + 2] = Math.round(b0 * 0.4);
      }
      d3[p4 + 3] = 255;

      // Panel 4: Binary Lesion Segmentation Mask (M >= tau)
      const bgR = Math.round(r0 * 0.35);
      const bgG = Math.round(g0 * 0.35);
      const bgB = Math.round(b0 * 0.35);

      if (isGtBorder) {
        // Bright Cyan Ground Truth Contour
        d4[p4] = 34;
        d4[p4 + 1] = 211;
        d4[p4 + 2] = 238;
      } else if (predEdge[i] === 1) {
        // Crisp Rose-White Lesion Boundary
        d4[p4] = 254;
        d4[p4 + 1] = 202;
        d4[p4 + 2] = 202;
      } else if (predMask[i] === 1) {
        // Coral Red Lesion Fill blended over anatomy
        d4[p4] = Math.round(0.25 * bgR + 0.75 * 239);
        d4[p4 + 1] = Math.round(0.25 * bgG + 0.75 * 68);
        d4[p4 + 2] = Math.round(0.25 * bgB + 0.75 * 68);
      } else if (isRoiBorder) {
        // Subtle Zinc ROI Border
        d4[p4] = 82;
        d4[p4 + 1] = 82;
        d4[p4 + 2] = 91;
      } else {
        d4[p4] = bgR;
        d4[p4 + 1] = bgG;
        d4[p4 + 2] = bgB;
      }
      d4[p4 + 3] = 255;
    }

    ctx1.putImageData(imgData1, 0, 0);
    ctx2.putImageData(imgData2, 0, 0);
    ctx3.putImageData(imgData3, 0, 0);
    ctx4.putImageData(imgData4, 0, 0);

    // Update KPI Cards dynamically based on current threshold tau
    const isAnomaly = state.sliceScore >= tau;
    dom.kpiVerdictCard.classList.remove("verdict-normal", "verdict-anomaly");
    dom.kpiVerdictValue.classList.remove("verdict-text-normal", "verdict-text-anomaly");
    dom.kpiVerdictBadge.classList.remove("badge-emerald", "badge-rose");

    if (isAnomaly) {
      dom.kpiVerdictCard.classList.add("verdict-anomaly");
      dom.kpiVerdictValue.classList.add("verdict-text-anomaly");
      dom.kpiVerdictValue.textContent = "Terindikasi Anomali";
      dom.kpiVerdictBadge.classList.add("badge-rose");
      dom.kpiVerdictBadge.textContent = "POSITIF LESI";
      dom.kpiVerdictRule.textContent = `s (${fmtComma(state.sliceScore, 4)}) ≥ τ (${fmtComma(tau, 4)})`;
    } else {
      dom.kpiVerdictCard.classList.add("verdict-normal");
      dom.kpiVerdictValue.classList.add("verdict-text-normal");
      dom.kpiVerdictValue.textContent = "Normal";
      dom.kpiVerdictBadge.classList.add("badge-emerald");
      dom.kpiVerdictBadge.textContent = "SEHAT / NORMAL";
      dom.kpiVerdictRule.textContent = `s (${fmtComma(state.sliceScore, 4)}) < τ (${fmtComma(tau, 4)})`;
    }

    const lesionPct =
      state.brainPixels > 0 ? (lesionPixels / state.brainPixels) * 100.0 : 0.0;
    dom.kpiLesionPct.textContent = `${fmtComma(lesionPct, 2)}%`;
    dom.kpiLesionPixels.textContent = `${lesionPixels.toLocaleString("id-ID")} / ${state.brainPixels.toLocaleString("id-ID")} px`;

    // Update live Slice Dice & IoU if Ground Truth mask is present
    if (gt !== null && gtPixels > 0) {
      const denomDice = lesionPixels + gtPixels;
      const dice = denomDice > 0 ? (2.0 * intersectionPixels) / denomDice : 1.0;
      const union = lesionPixels + gtPixels - intersectionPixels;
      const iou = union > 0 ? intersectionPixels / union : 1.0;
      dom.kpiDiceValue.textContent = `Dice: ${fmtComma(dice, 4)}`;
      dom.kpiIouLabel.textContent = "IoU terhadap Pakar:";
      dom.kpiIouValue.textContent = fmtComma(iou, 4);
    } else if (gt !== null && gtPixels === 0) {
      const fpRate = state.brainPixels > 0 ? (lesionPixels / state.brainPixels) * 100.0 : 0.0;
      dom.kpiDiceValue.textContent = lesionPixels === 0 ? "Spesifisitas 100%" : `FP: ${fmtComma(fpRate, 2)}%`;
      dom.kpiIouLabel.textContent = "Piksel Positif Palsu:";
      dom.kpiIouValue.textContent = `${lesionPixels} px`;
    } else if (gt === null && state.activeSampleId && state.activeSampleId.startsWith("normal")) {
      const fpRate = state.brainPixels > 0 ? (lesionPixels / state.brainPixels) * 100.0 : 0.0;
      dom.kpiDiceValue.textContent = lesionPixels === 0 ? "Spesifisitas 100%" : `FP: ${fmtComma(fpRate, 2)}%`;
      dom.kpiIouLabel.textContent = "Piksel Positif Palsu:";
      dom.kpiIouValue.textContent = `${lesionPixels} px`;
    } else {
      dom.kpiDiceValue.textContent = "Skrining Tanpa Label";
      dom.kpiIouLabel.textContent = "Mode Evaluasi:";
      dom.kpiIouValue.textContent = "Klinis Mandiri";
    }

    dom.panel3AlphaTag.textContent = `Opasitas α = ${Math.round(alpha * 100)}%`;
    dom.panel4TauTag.textContent = `τ = ${fmtComma(tau, 5)}`;
  }

  /**
   * Process API prediction response and initialize TypedArray buffers.
   */
  async function applyPredictionResult(data) {
    state.lastResponse = data;
    hideAlert();

    const m = data.metrics;
    state.sliceScore = m.slice_score;
    state.brainPixels = m.brain_roi_pixels;
    state.visVmax = Math.max(m.vis_vmax || 0.1, 1e-4);

    // Decode binary buffers
    state.origRgbBytes = await decodeDataUrlToRgba(data.panels.original_png);
    state.anomalyMap = base64ToFloat32Array(data.buffers.anomaly_map_f32_b64);
    state.roiMask = base64ToUint8Array(data.buffers.roi_mask_u8_b64);
    state.roiEdgeMask = computeBoundaryEdges(state.roiMask);

    if (data.buffers.gt_mask_u8_b64) {
      state.gtMask = base64ToUint8Array(data.buffers.gt_mask_u8_b64);
      state.gtEdgeMask = computeBoundaryEdges(state.gtMask);
      dom.switchGtContour.disabled = false;
      dom.gtSwitchSubtitle.textContent = "Kontur lesi pakar aktif (garis sian)";
    } else {
      state.gtMask = null;
      state.gtEdgeMask = null;
      dom.switchGtContour.disabled = true;
      dom.gtSwitchSubtitle.textContent = "Tidak ada masker pakar (irisan normal / tanpa label)";
    }
      dom.gtSwitchSubtitle.textContent = "Tidak ada masker pakar (irisan normal / unggahan)";
    }

    // Precompute Jet Colormap RGB array for fast opacity blending
    const heatRgb = new Uint8Array(TOTAL_PIXELS * 3);
    for (let i = 0; i < TOTAL_PIXELS; i++) {
      const normVal = Math.max(0.0, Math.min(1.0, state.anomalyMap[i] / state.visVmax));
      const [r, g, b] = jetColormapRgb(normVal);
      const p3 = i * 3;
      heatRgb[p3] = r;
      heatRgb[p3 + 1] = g;
      heatRgb[p3 + 2] = b;
    }
    state.heatmapRgb = heatRgb;

    // Update static KPI metrics
    dom.kpiScoreValue.textContent = fmtComma(m.slice_score, 5);
    dom.kpiStSubscore.textContent = `ST: ${fmtComma(m.st_branch_score, 4)}`;
    dom.kpiAeSubscore.textContent = `AE: ${fmtComma(m.ae_branch_score, 4)}`;
    dom.kpiRoiCoverage.textContent = `ROI: ${fmtComma(m.brain_coverage_percentage, 1)}%`;
    dom.kpiLatencyBadge.textContent = `${fmtComma(m.inference_time_ms, 1)} ms`;

    dom.panel1Filename.textContent = data.filename;
    dom.panel1MetaTag.textContent = `${data.original_dimensions.width}×${data.original_dimensions.height} → 256×256`;
    dom.colorbarMaxLabel.textContent = fmtComma(state.visVmax, 3);

    // Update active model metadata badges and calibration text
    if (data.model_info) {
      const info = data.model_info;
      if (info.experiment_id && dom.selectExperiment) {
        state.selectedExperiment = info.experiment_id;
        dom.selectExperiment.value = info.experiment_id;
      }
      state.selectedVariant = "final";
      state.selectedCheckpointKey = info.checkpoint_key || `${state.selectedExperiment}_final`;

      const expCode = (info.experiment_id || "K4").toUpperCase();
      const tauDisplay = fmtComma(m.default_tau_star, 5);
      if (dom.headerCalibBadge) {
        dom.headerCalibBadge.innerHTML = `
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
          <span>${expCode} Final (τ* = ${tauDisplay})</span>
        `;
      }
    }

    if (data.calibration) {
      const c = data.calibration;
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
    }

    renderInteractivePanels();
  }

  /**
   * Execute inference via POST /api/predict using either sample_id or uploaded File (with optional Ground Truth).
   */
  async function runPrediction({ sampleId = null, file = null, gtFile = null } = {}) {
    try {
      hideAlert();
      dom.kpiVerdictBadge.textContent = "MEMPROSES...";

      const formData = new FormData();
      if (file) {
        formData.append("file", file);
        if (gtFile) {
          formData.append("gt_file", gtFile);
        }
      } else if (sampleId) {
        formData.append("sample_id", sampleId);
        if (gtFile) {
          formData.append("gt_file", gtFile);
        }
      }
      formData.append("tau", String(state.currentTau));
      formData.append("branch_mode", state.branchMode);
      if (state.selectedCheckpointKey) {
        formData.append("checkpoint_key", state.selectedCheckpointKey);
      }

      const resp = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const payload = await resp.json();
      if (!resp.ok || payload.status === "error") {
        const msg = payload.detail || "Terjadi kesalahan saat memproses citra pada peladen.";
        showAlert(msg, `Penolakan Masukan (HTTP ${resp.status})`);
        dom.kpiVerdictBadge.textContent = "GALAT VALIDASI";
        return;
      }

      await applyPredictionResult(payload);
    } catch (err) {
      showAlert(
        `Gagal menghubungi peladen inferensi FastAPI: ${err.message}`,
        "Galat Koneksi Jaringan"
      );
    }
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
        resetFileUpload();
        resetGtUpload();
        renderSampleGallery();
        runPrediction({ sampleId: sample.id });
      });

      dom.sampleListContainer.appendChild(btn);
    });
  }

  /**
   * Validate and apply a new segmentation threshold tau (supports BVA boundary testing).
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
      renderInteractivePanels();
      return;
    }

    if (fromDirectInput) {
      hideAlert();
    }
    state.currentTau = parsed;
    dom.sliderTau.value = String(parsed);
    dom.inputTauDirect.value = parsed.toFixed(5);
    dom.labelTauValue.textContent = fmtComma(parsed, 5);
    renderInteractivePanels();
  }

  /**
   * Set up pixel hover inspection across all 4 canvases.
   */
  function attachCanvasInspector(canvasEl) {
    canvasEl.addEventListener("mousemove", (ev) => {
      if (!state.anomalyMap || !state.roiMask) return;
      const rect = canvasEl.getBoundingClientRect();
      const scaleX = CANVAS_SIZE / rect.width;
      const scaleY = CANVAS_SIZE / rect.height;
      const x = Math.max(0, Math.min(CANVAS_SIZE - 1, Math.floor((ev.clientX - rect.left) * scaleX)));
      const y = Math.max(0, Math.min(CANVAS_SIZE - 1, Math.floor((ev.clientY - rect.top) * scaleY)));
      const idx = y * CANVAS_SIZE + x;

      const score = state.anomalyMap[idx];
      const inRoi = state.roiMask[idx] === 1;
      const inGt = state.gtMask && state.gtMask[idx] === 1;

      dom.inspCoords.textContent = `(${x}, ${y})`;
      dom.inspScore.textContent = fmtComma(score, 5);
      if (!inRoi) {
        dom.inspZone.textContent = "Latar Belakang Non-Otak (Ditekan → 0)";
      } else if (inGt) {
        dom.inspZone.textContent = "Parenkim Otak • Area Tumor Pakar";
      } else {
        dom.inspZone.textContent = "Parenkim Otak (ROI Aktif)";
      }
    });

    canvasEl.addEventListener("mouseleave", () => {
      dom.inspCoords.textContent = "(-, -)";
      dom.inspScore.textContent = "-";
      dom.inspZone.textContent = "-";
    });
  }

  /**
   * Export a composite high-resolution PNG screening report.
   */
  function exportClinicalReportPng() {
    if (!state.lastResponse) return;

    const W = 1240;
    const H = 480;
    const out = document.createElement("canvas");
    out.width = W;
    out.height = H;
    const ctx = out.getContext("2d");

    // Dark clinical background
    ctx.fillStyle = "#09090b";
    ctx.fillRect(0, 0, W, H);

    // Header bar
    ctx.fillStyle = "#18181b";
    ctx.fillRect(0, 0, W, 68);
    ctx.strokeStyle = "#27272a";
    ctx.beginPath();
    ctx.moveTo(0, 68);
    ctx.lineTo(W, 68);
    ctx.stroke();

    ctx.fillStyle = "#fafafa";
    ctx.font = "bold 18px Inter, sans-serif";
    ctx.fillText("LAPORAN SKRINING CADe ANOMALI BRAIN MRI (EFFICIENTAD - RADIMAGENET K4)", 24, 30);

    const m = state.lastResponse.metrics;
    const isAnom = state.sliceScore >= state.currentTau;
    ctx.fillStyle = "#a1a1aa";
    ctx.font = "13px JetBrains Mono, monospace";
    ctx.fillText(
      `Berkas: ${state.lastResponse.filename}  |  Skor Irisan (s): ${fmtComma(state.sliceScore, 5)}  |  Ambang (τ): ${fmtComma(state.currentTau, 5)}  |  Status: ${isAnom ? "TERINDIKASI ANOMALI" : "NORMAL"}`,
      24,
      53
    );

    const panels = [
      { canvas: dom.canvasOriginal, title: "01. Citra Asli T2-FLAIR (256x256)" },
      { canvas: dom.canvasHeatmap, title: "02. Peta Panas Anomali (Jet, σ=4,0)" },
      { canvas: dom.canvasOverlay, title: `03. Overlay ROI Otak (α=${Math.round(state.currentOpacity * 100)}%)` },
      { canvas: dom.canvasBinary, title: `04. Segmentasi Biner (τ=${fmtComma(state.currentTau, 4)})` },
    ];

    panels.forEach((p, idx) => {
      const x = 24 + idx * 300;
      const y = 92;

      ctx.fillStyle = "#121215";
      ctx.fillRect(x - 6, y - 6, 284, 320);
      ctx.strokeStyle = "#27272a";
      ctx.strokeRect(x - 6, y - 6, 284, 320);

      ctx.drawImage(p.canvas, x, y, 272, 272);

      ctx.fillStyle = "#fafafa";
      ctx.font = "600 12.5px Inter, sans-serif";
      ctx.fillText(p.title, x + 4, y + 296);
    });

    // Footer note
    ctx.fillStyle = "#71717a";
    ctx.font = "12px Inter, sans-serif";
    ctx.fillText(
      `Jurusan Teknik Informatika Fasilkom UNSRI • Waktu Inferensi: ${fmtComma(m.inference_time_ms, 1)} ms • Luas Lesi: ${dom.kpiLesionPct.textContent}`,
      24,
      452
    );

    const link = document.createElement("a");
    const cleanName = (state.lastResponse.filename || "mri").replace(/\.[^/.]+$/, "");
    link.download = `Laporan_CADe_${cleanName}.png`;
    link.href = out.toDataURL("image/png");
    link.click();
  }

  /**
   * Initialize event listeners and fetch initial health & sample catalog.
   */
  async function initApp() {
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

    // 3. File upload dropzone & input (MRI Image)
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

    // Remove MRI file button
    if (dom.btnRemoveFile) {
      dom.btnRemoveFile.addEventListener("click", (ev) => {
        ev.stopPropagation();
        resetFileUpload();
      });
    }

    // Ground Truth upload dropzone & input (Optional)
    if (dom.gtUploadDropzone && dom.gtUploadInput) {
      dom.gtUploadDropzone.addEventListener("click", () => dom.gtUploadInput.click());
      dom.gtUploadDropzone.addEventListener("dragover", (ev) => {
        ev.preventDefault();
        dom.gtUploadDropzone.classList.add("drag-over");
      });
      dom.gtUploadDropzone.addEventListener("dragleave", () => {
        dom.gtUploadDropzone.classList.remove("drag-over");
      });
      dom.gtUploadDropzone.addEventListener("drop", (ev) => {
        ev.preventDefault();
        dom.gtUploadDropzone.classList.remove("drag-over");
        if (ev.dataTransfer.files && ev.dataTransfer.files.length > 0) {
          handleSelectedGtFile(ev.dataTransfer.files[0]);
        }
      });
      dom.gtUploadInput.addEventListener("change", (ev) => {
        if (ev.target.files && ev.target.files.length > 0) {
          handleSelectedGtFile(ev.target.files[0]);
        }
      });
    }

    // Remove Ground Truth file button
    if (dom.btnRemoveGt) {
      dom.btnRemoveGt.addEventListener("click", (ev) => {
        ev.stopPropagation();
        resetGtUpload();
      });
    }

    function handleSelectedUploadFile(file) {
      state.uploadedFile = file;
      if (dom.uploadDropzone) dom.uploadDropzone.style.display = "none";
      if (dom.selectedFileBox) {
        dom.selectedFileBox.style.display = "flex";
        dom.selectedFileName.textContent = file.name;
        dom.selectedFileSize.textContent = `${(file.size / 1024).toFixed(1)} KB`;
      }
      dom.btnRunUpload.disabled = false;
    }

    function resetFileUpload() {
      state.uploadedFile = null;
      if (dom.fileUploadInput) dom.fileUploadInput.value = "";
      if (dom.selectedFileBox) dom.selectedFileBox.style.display = "none";
      if (dom.uploadDropzone) dom.uploadDropzone.style.display = "flex";
      if (dom.btnRunUpload) dom.btnRunUpload.disabled = true;
    }

    function handleSelectedGtFile(file) {
      state.uploadedGtFile = file;
      if (dom.gtUploadDropzone) dom.gtUploadDropzone.style.display = "none";
      if (dom.selectedGtBox) {
        dom.selectedGtBox.style.display = "flex";
        dom.selectedGtName.textContent = file.name;
        dom.selectedGtSize.textContent = `${(file.size / 1024).toFixed(1)} KB`;
      }
    }

    function resetGtUpload() {
      state.uploadedGtFile = null;
      if (dom.gtUploadInput) dom.gtUploadInput.value = "";
      if (dom.selectedGtBox) dom.selectedGtBox.style.display = "none";
      if (dom.gtUploadDropzone) dom.gtUploadDropzone.style.display = "flex";
    }

    dom.btnRunUpload.addEventListener("click", () => {
      if (state.uploadedFile) {
        state.activeSampleId = null;
        renderSampleGallery();
        runPrediction({ file: state.uploadedFile, gtFile: state.uploadedGtFile });
      }
    });

    // 4. Model & Experiment Selection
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
        runPrediction({ file: state.uploadedFile, gtFile: state.uploadedGtFile });
      } else if (state.activeSampleId) {
        runPrediction({ sampleId: state.activeSampleId });
      }
    }

    if (dom.selectExperiment) {
      dom.selectExperiment.addEventListener("change", onModelSelectionChanged);
    }

    // 5. Branch Mode Selector
    dom.selectBranchMode.addEventListener("change", (ev) => {
      state.branchMode = ev.target.value;
      dom.branchModeDescription.textContent =
        BRANCH_DESCRIPTIONS[state.branchMode] || BRANCH_DESCRIPTIONS.combined;
      if (state.uploadedFile) {
        runPrediction({ file: state.uploadedFile, gtFile: state.uploadedGtFile });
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

    // 6. Real-time Opacity Slider
    dom.sliderOpacity.addEventListener("input", (ev) => {
      const pct = Number(ev.target.value);
      state.currentOpacity = pct / 100.0;
      dom.labelOpacityValue.textContent = `${pct}%`;
      renderInteractivePanels();
    });

    // 7. Contour Switches
    dom.switchGtContour.addEventListener("click", () => {
      state.showGtContour = !state.showGtContour;
      dom.switchGtContour.setAttribute("aria-checked", String(state.showGtContour));
      renderInteractivePanels();
    });
    dom.switchRoiContour.addEventListener("click", () => {
      state.showRoiContour = !state.showRoiContour;
      dom.switchRoiContour.setAttribute("aria-checked", String(state.showRoiContour));
      renderInteractivePanels();
    });

    dom.btnCloseAlert.addEventListener("click", hideAlert);

    // 8. Canvas hover inspectors & export buttons
    [dom.canvasOriginal, dom.canvasHeatmap, dom.canvasOverlay, dom.canvasBinary].forEach(
      attachCanvasInspector
    );
    dom.btnExportPng.addEventListener("click", exportClinicalReportPng);
    dom.btnExportJson.addEventListener("click", () => {
      if (!state.lastResponse) return;
      const summary = {
        filename: state.lastResponse.filename,
        model_info: state.lastResponse.model_info,
        metrics: {
          ...state.lastResponse.metrics,
          active_threshold_tau: state.currentTau,
        },
        ground_truth_evaluation: state.lastResponse.ground_truth_evaluation,
      };
      navigator.clipboard.writeText(JSON.stringify(summary, null, 2));
      const origText = dom.btnExportJson.textContent;
      dom.btnExportJson.textContent = "Tersalin ke Papan Klip!";
      setTimeout(() => {
        dom.btnExportJson.textContent = origText;
      }, 1800);
    });

    // 9. Fetch Health & Samples on Startup
    try {
      const [healthResp, samplesResp] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/samples"),
      ]);
      const health = await healthResp.json();
      const samplesData = await samplesResp.json();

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

  document.addEventListener("DOMContentLoaded", initApp);
})();
