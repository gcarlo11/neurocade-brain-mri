/**
 * @file renderer.js
 * HTML5 Canvas 60 FPS Rendering Pipeline, KPI Metrics Calculator,
 * Telemetry Inspector, and High-Resolution PNG Clinical Report Generator.
 */

import { CANVAS_SIZE, TOTAL_PIXELS, state } from "./state.js";
import {
  fmtComma,
  base64ToUint8Array,
  base64ToFloat32Array,
  computeBoundaryEdges,
  jetColormapRgb,
  decodeDataUrlToRgba,
  hideAlert,
} from "./utils.js";

/**
 * Render all 4 canvases and update real-time KPI metrics at 60 FPS.
 * @param {Object} dom Caching object for DOM element references.
 */
export function renderInteractivePanels(dom) {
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
 * @param {Object} data API response payload
 * @param {Object} dom Caching object for DOM element references
 */
export async function applyPredictionResult(data, dom) {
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

  renderInteractivePanels(dom);
}

/**
 * Set up pixel hover inspection across canvases.
 * @param {HTMLCanvasElement} canvasEl
 * @param {Object} dom
 */
export function attachCanvasInspector(canvasEl, dom) {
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
 * @param {Object} dom
 */
export function exportClinicalReportPng(dom) {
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
 * Copy structured JSON telemetry to clipboard.
 * @param {Object} dom
 */
export function exportTelemetryJson(dom) {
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
}

