/**
 * @file utils.js
 * Pure utility functions for binary transformations, numerical formatting,
 * colormaps, boundary contour computation, and system UI notifications.
 */

import { CANVAS_SIZE, TOTAL_PIXELS } from "./state.js";

/**
 * Format a floating-point number using Indonesian comma decimal notation.
 * @param {number|string|null} val
 * @param {number} decimals
 * @returns {string}
 */
export function fmtComma(val, decimals = 5) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) {
    return "-";
  }
  return Number(val).toFixed(decimals).replace(".", ",");
}

/**
 * Decode a Base64 binary string into a Uint8Array buffer.
 * @param {string} b64
 * @returns {Uint8Array}
 */
export function base64ToUint8Array(b64) {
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
 * @param {string} b64
 * @returns {Float32Array}
 */
export function base64ToFloat32Array(b64) {
  const u8 = base64ToUint8Array(b64);
  return new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength / 4);
}

/**
 * Compute 1-pixel morphological boundary contour from a binary Uint8Array mask.
 * Uses 4-connectivity boundary detection.
 * @param {Uint8Array} maskU8
 * @param {number} width
 * @param {number} height
 * @returns {Uint8Array}
 */
export function computeBoundaryEdges(maskU8, width = CANVAS_SIZE, height = CANVAS_SIZE) {
  const total = width * height;
  const edges = new Uint8Array(total);
  for (let y = 1; y < height - 1; y++) {
    const rowOffset = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = rowOffset + x;
      if (maskU8[idx] === 1) {
        if (
          maskU8[idx - 1] === 0 ||
          maskU8[idx + 1] === 0 ||
          maskU8[idx - width] === 0 ||
          maskU8[idx + width] === 0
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
 * @param {number} v
 * @returns {[number, number, number]}
 */
export function jetColormapRgb(v) {
  const x = Math.max(0.0, Math.min(1.0, v));
  const r = Math.max(0.0, Math.min(1.0, 1.5 - Math.abs(4.0 * x - 3.0)));
  const g = Math.max(0.0, Math.min(1.0, 1.5 - Math.abs(4.0 * x - 2.0)));
  const b = Math.max(0.0, Math.min(1.0, 1.5 - Math.abs(4.0 * x - 1.0)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

/**
 * Load an image data URL into a 256x256 RGBA pixel array.
 * @param {string} dataUrl
 * @param {number} size
 * @returns {Promise<Uint8ClampedArray>}
 */
export function decodeDataUrlToRgba(dataUrl, size = CANVAS_SIZE) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const off = document.createElement("canvas");
      off.width = size;
      off.height = size;
      const ctx = off.getContext("2d");
      ctx.drawImage(img, 0, 0, size, size);
      resolve(ctx.getImageData(0, 0, size, size).data);
    };
    img.onerror = (err) => reject(err);
    img.src = dataUrl;
  });
}

/**
 * Show validation alert banner.
 * @param {string} message
 * @param {string} title
 */
export function showAlert(message, title = "Peringatan Validasi Sistem") {
  const alertBanner = document.getElementById("error-alert-banner");
  const alertTitle = document.getElementById("error-alert-title");
  const alertMsg = document.getElementById("error-alert-message");
  if (alertTitle) alertTitle.textContent = title;
  if (alertMsg) alertMsg.textContent = message;
  if (alertBanner) alertBanner.classList.add("visible");
}

/**
 * Hide validation alert banner.
 */
export function hideAlert() {
  const alertBanner = document.getElementById("error-alert-banner");
  if (alertBanner) alertBanner.classList.remove("visible");
}

