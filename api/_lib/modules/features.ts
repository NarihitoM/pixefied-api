import { resizeToSquareRgb } from "../utils/image.js";

function l2Normalize(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i]!;
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm === 0) {
    return vec;
  }
  return vec.map((v) => v / norm);
}

export function extractColorHistogram(rgb: Uint8Array, binsPerChannel = 4): number[] {
  const totalBins = binsPerChannel * binsPerChannel * binsPerChannel;
  const hist = new Array<number>(totalBins).fill(0);
  const step = 256 / binsPerChannel;

  for (let i = 0; i < rgb.length; i += 3) {
    const r = Math.min(binsPerChannel - 1, Math.floor((rgb[i] ?? 0) / step));
    const g = Math.min(binsPerChannel - 1, Math.floor((rgb[i + 1] ?? 0) / step));
    const b = Math.min(binsPerChannel - 1, Math.floor((rgb[i + 2] ?? 0) / step));
    const bin = r * binsPerChannel * binsPerChannel + g * binsPerChannel + b;
    hist[bin] = (hist[bin] ?? 0) + 1;
  }

  return l2Normalize(hist);
}

export function extractHogDescriptor(rgb: Uint8Array, size = 64, cellSize = 8, bins = 8): number[] {
  const gray = new Float32Array(size * size);
  for (let i = 0; i < size * size; i++) {
    const idx = i * 3;
    gray[i] =
      0.299 * (rgb[idx] ?? 0) + 0.587 * (rgb[idx + 1] ?? 0) + 0.114 * (rgb[idx + 2] ?? 0);
  }

  const cellsPerAxis = Math.floor(size / cellSize);
  const descriptor = new Array<number>(cellsPerAxis * cellsPerAxis * bins).fill(0);

  for (let cy = 0; cy < cellsPerAxis; cy++) {
    for (let cx = 0; cx < cellsPerAxis; cx++) {
      const offset = (cy * cellsPerAxis + cx) * bins;
      for (let dy = 0; dy < cellSize; dy++) {
        const y = cy * cellSize + dy;
        for (let dx = 0; dx < cellSize; dx++) {
          const x = cx * cellSize + dx;
          const xPrev = Math.max(0, x - 1);
          const xNext = Math.min(size - 1, x + 1);
          const yPrev = Math.max(0, y - 1);
          const yNext = Math.min(size - 1, y + 1);

          const gx = gray[y * size + xNext]! - gray[y * size + xPrev]!;
          const gy = gray[yNext * size + x]! - gray[yPrev * size + x]!;
          const mag = Math.sqrt(gx * gx + gy * gy);
          let angle = Math.atan2(gy, gx);
          if (angle < 0) {
            angle += Math.PI;
          }
          const bin = Math.min(bins - 1, Math.floor((angle / Math.PI) * bins));
          descriptor[offset + bin] = (descriptor[offset + bin] ?? 0) + mag;
        }
      }
    }
  }

  return l2Normalize(descriptor);
}

export async function extractFeatureVectors(rawBuffer: Buffer): Promise<{
  color: number[];
  structure: number[];
  combined: number[];
}> {
  const rgb = await resizeToSquareRgb(rawBuffer, 64);
  const color = extractColorHistogram(rgb, 4);
  const structure = extractHogDescriptor(rgb, 64, 8, 8);
  const combined = l2Normalize([...color.map((v) => v * 0.45), ...structure.map((v) => v * 0.55)]);
  return { color, structure, combined };
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const va = a[i]!;
    const vb = b[i]!;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0) {
    return 0;
  }
  return Math.max(0, Math.min(1, dot / denom));
}
