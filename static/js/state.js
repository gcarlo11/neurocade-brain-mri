/**
 * @file state.js
 * Central Application State and Domain Constants for NeuroCADe.
 * 
 * Manages reactive UI state and TypedArray binary buffers for 60 FPS Canvas rendering.
 */

export const CANVAS_SIZE = 256;
export const TOTAL_PIXELS = CANVAS_SIZE * CANVAS_SIZE;

export const BRANCH_DESCRIPTIONS = {
  combined:
    "Kombinasi deteksi anomali struktural lokal (Student-Teacher) dan konteks global (Autoencoder) dengan Teacher RadImageNet + Penalti MedMNIST.",
  local_st:
    "Mendeteksi anomali tekstur dan batas struktural fokal menggunakan kemiripan fitur lokal PDN-Small.",
  global_ae:
    "Mendeteksi anomali konteks anatomi global melalui kesalahan rekonstruksi jaringan Autoencoder.",
};

/**
 * Global reactive singleton state object.
 */
export const state = {
  samples: [],
  sampleFilter: "all",
  activeSampleId: null,
  uploadedFile: null,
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

