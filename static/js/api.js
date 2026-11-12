/**
 * @file api.js
 * Network Communication Layer with FastAPI REST Endpoints.
 * 
 * Handles all asynchronous data exchanges with the Python backend:
 * - GET  /api/health   : Server readiness, GPU/CPU device, and baseline calibration metadata.
 * - GET  /api/samples  : Catalog of preloaded Brain MRI test slices (Normal and Glioma).
 * - GET  /api/models   : Catalog of available 2x2 factorial checkpoints (K1 through K4).
 * - POST /api/predict  : Inference execution via multipart/form-data.
 */

/**
 * Fetch server health status, device information, and model calibration parameters.
 * @returns {Promise<Object>}
 */
export async function fetchHealth() {
  const resp = await fetch("/api/health");
  if (!resp.ok) {
    throw new Error(`Gagal memuat status peladen (HTTP ${resp.status})`);
  }
  return await resp.json();
}

/**
 * Fetch the catalog of curated MRI test samples.
 * @returns {Promise<Object>}
 */
export async function fetchSamples() {
  const resp = await fetch("/api/samples");
  if (!resp.ok) {
    throw new Error(`Gagal memuat daftar sampel bawaan (HTTP ${resp.status})`);
  }
  return await resp.json();
}

/**
 * Fetch the catalog of experimental checkpoints (K1-K4).
 * @returns {Promise<Object>}
 */
export async function fetchModels() {
  const resp = await fetch("/api/models");
  if (!resp.ok) {
    throw new Error(`Gagal memuat daftar model (HTTP ${resp.status})`);
  }
  return await resp.json();
}

/**
 * Send an inference request to /api/predict.
 * @param {Object} params
 * @param {string|null} [params.sampleId]
 * @param {File|null} [params.file]
 * @param {number} [params.tau]
 * @param {string} [params.branchMode]
 * @param {string} [params.checkpointKey]
 * @returns {Promise<{ ok: boolean, status: number, data: Object }>}
 */
export async function runPredictionApi({
  sampleId = null,
  file = null,
  tau = 0.01545,
  branchMode = "combined",
  checkpointKey = "k4_final",
} = {}) {
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  } else if (sampleId) {
    formData.append("sample_id", sampleId);
  }
  formData.append("tau", String(tau));
  formData.append("branch_mode", branchMode);
  if (checkpointKey) {
    formData.append("checkpoint_key", checkpointKey);
  }

  const resp = await fetch("/api/predict", {
    method: "POST",
    body: formData,
  });

  const payload = await resp.json();
  return {
    ok: resp.ok && payload.status !== "error",
    status: resp.status,
    data: payload,
  };
}

