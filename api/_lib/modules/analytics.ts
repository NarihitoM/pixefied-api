import type {
  AnalysisMeta,
  BrightnessLevel,
  ColorSwatch,
  DecodedImage,
  ImageType,
  SharpnessLevel,
} from "../types.js";

interface NamedColor {
  name: string;
  rgb: [number, number, number];
}

const NAMED_COLORS: NamedColor[] = [
  { name: "black", rgb: [15, 15, 15] },
  { name: "white", rgb: [245, 245, 245] },
  { name: "gray", rgb: [128, 128, 128] },
  { name: "silver", rgb: [192, 192, 192] },
  { name: "charcoal", rgb: [54, 69, 79] },
  { name: "red", rgb: [220, 38, 38] },
  { name: "crimson", rgb: [153, 27, 27] },
  { name: "orange", rgb: [249, 115, 22] },
  { name: "amber", rgb: [245, 158, 11] },
  { name: "yellow", rgb: [234, 179, 8] },
  { name: "lime", rgb: [132, 204, 22] },
  { name: "green", rgb: [34, 197, 94] },
  { name: "emerald", rgb: [16, 185, 129] },
  { name: "teal", rgb: [20, 184, 166] },
  { name: "cyan", rgb: [6, 182, 212] },
  { name: "sky blue", rgb: [56, 189, 248] },
  { name: "blue", rgb: [59, 130, 246] },
  { name: "navy", rgb: [30, 58, 138] },
  { name: "indigo", rgb: [99, 102, 241] },
  { name: "purple", rgb: [168, 85, 247] },
  { name: "pink", rgb: [236, 72, 153] },
  { name: "rose", rgb: [244, 63, 94] },
  { name: "brown", rgb: [120, 53, 15] },
  { name: "beige", rgb: [214, 195, 165] },
];

function gcd(a: number, b: number): number {
  let x = Math.abs(a);
  let y = Math.abs(b);
  while (y !== 0) {
    const t = y;
    y = x % y;
    x = t;
  }
  return x || 1;
}

function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (v: number): string =>
    Math.max(0, Math.min(255, Math.round(v)))
      .toString(16)
      .padStart(2, "0");
  return `#${clamp(r)}${clamp(g)}${clamp(b)}`;
}

function nearestColorName(r: number, g: number, b: number): string {
  let best = "gray";
  let bestDist = Infinity;
  for (const c of NAMED_COLORS) {
    const dr = r - c.rgb[0];
    const dg = g - c.rgb[1];
    const db = b - c.rgb[2];
    const dist = dr * dr + dg * dg + db * db;
    if (dist < bestDist) {
      bestDist = dist;
      best = c.name;
    }
  }
  return best;
}

function extractDominantColors(img: DecodedImage, k = 4): ColorSwatch[] {
  const pixelCount = img.width * img.height;
  const stride = Math.max(1, Math.floor(pixelCount / 1500));
  const samples: Array<[number, number, number]> = [];

  for (let i = 0; i < pixelCount; i += stride) {
    const idx = i * 3;
    samples.push([img.data[idx] ?? 0, img.data[idx + 1] ?? 0, img.data[idx + 2] ?? 0]);
  }

  if (samples.length === 0) {
    return [];
  }

  const clusterCount = Math.min(k, samples.length);
  const centroids: Array<[number, number, number]> = [];
  for (let c = 0; c < clusterCount; c++) {
    const sample = samples[Math.floor((c * samples.length) / clusterCount)] ?? [0, 0, 0];
    centroids.push([sample[0], sample[1], sample[2]]);
  }

  const assignments = new Int32Array(samples.length);

  for (let iter = 0; iter < 8; iter++) {
    for (let i = 0; i < samples.length; i++) {
      const p = samples[i]!;
      let bestCluster = 0;
      let bestDist = Infinity;
      for (let c = 0; c < clusterCount; c++) {
        const ctr = centroids[c]!;
        const dr = p[0] - ctr[0];
        const dg = p[1] - ctr[1];
        const db = p[2] - ctr[2];
        const dist = dr * dr + dg * dg + db * db;
        if (dist < bestDist) {
          bestDist = dist;
          bestCluster = c;
        }
      }
      assignments[i] = bestCluster;
    }

    const sums = Array.from({ length: clusterCount }, () => [0, 0, 0, 0]);
    for (let i = 0; i < samples.length; i++) {
      const cluster = assignments[i]!;
      const p = samples[i]!;
      const bucket = sums[cluster]!;
      bucket[0]! += p[0];
      bucket[1]! += p[1];
      bucket[2]! += p[2];
      bucket[3]! += 1;
    }

    for (let c = 0; c < clusterCount; c++) {
      const bucket = sums[c]!;
      const count = bucket[3]!;
      if (count > 0) {
        centroids[c] = [bucket[0]! / count, bucket[1]! / count, bucket[2]! / count];
      }
    }
  }

  const counts = new Array<number>(clusterCount).fill(0);
  for (let i = 0; i < assignments.length; i++) {
    const cluster = assignments[i]!;
    counts[cluster] = (counts[cluster] ?? 0) + 1;
  }

  return centroids
    .map((ctr, idx) => ({
      hex: rgbToHex(ctr[0], ctr[1], ctr[2]),
      name: nearestColorName(ctr[0], ctr[1], ctr[2]),
      ratio: Number(((counts[idx] ?? 0) / samples.length).toFixed(3)),
    }))
    .filter((swatch) => swatch.ratio > 0)
    .sort((a, b) => b.ratio - a.ratio);
}

function computeBrightnessAndSharpness(img: DecodedImage): {
  brightness: BrightnessLevel;
  sharpness: SharpnessLevel;
  meanLuminance: number;
  laplacianVariance: number;
  flatPixelRatio: number;
  highSaturationRatio: number;
} {
  const { width, height, data } = img;
  const total = width * height;
  const gray = new Float32Array(total);

  let lumSum = 0;
  let highSatCount = 0;

  for (let i = 0; i < total; i++) {
    const idx = i * 3;
    const r = data[idx] ?? 0;
    const g = data[idx + 1] ?? 0;
    const b = data[idx + 2] ?? 0;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = lum;
    lumSum += lum;

    const maxC = Math.max(r, g, b);
    const minC = Math.min(r, g, b);
    const sat = maxC === 0 ? 0 : (maxC - minC) / maxC;
    if (sat > 0.55 && maxC > 50) {
      highSatCount++;
    }
  }

  const meanLuminance = lumSum / Math.max(1, total);

  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  let flatCount = 0;

  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const c = gray[y * width + x]!;
      const top = gray[(y - 1) * width + x]!;
      const bottom = gray[(y + 1) * width + x]!;
      const left = gray[y * width + (x - 1)]!;
      const right = gray[y * width + (x + 1)]!;
      const lap = 4 * c - top - bottom - left - right;
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;

      if (Math.abs(c - right) < 2 && Math.abs(c - bottom) < 2) {
        flatCount++;
      }
    }
  }

  const lapMean = lapCount > 0 ? lapSum / lapCount : 0;
  const laplacianVariance = lapCount > 0 ? lapSqSum / lapCount - lapMean * lapMean : 0;
  const flatPixelRatio = lapCount > 0 ? flatCount / lapCount : 0;
  const highSaturationRatio = highSatCount / Math.max(1, total);

  const brightness: BrightnessLevel =
    meanLuminance < 85 ? "dark" : meanLuminance > 175 ? "light" : "balanced";

  const sharpness: SharpnessLevel =
    laplacianVariance < 120 ? "blurry" : laplacianVariance < 550 ? "soft" : "sharp";

  return {
    brightness,
    sharpness,
    meanLuminance,
    laplacianVariance,
    flatPixelRatio,
    highSaturationRatio,
  };
}

function inferImageType(
  dominantColors: ColorSwatch[],
  meanLuminance: number,
  flatPixelRatio: number,
  highSaturationRatio: number,
): ImageType {
  const topRatio = dominantColors[0]?.ratio ?? 0;

  if (meanLuminance > 205 && flatPixelRatio > 0.65 && highSaturationRatio < 0.08) {
    return "document";
  }
  if (flatPixelRatio > 0.72 && topRatio > 0.45) {
    return "screenshot";
  }
  if (flatPixelRatio > 0.45 && highSaturationRatio > 0.25) {
    return "illustration";
  }
  if (flatPixelRatio > 0.58) {
    return "graphic";
  }
  return "photo";
}

export function analyzeVisuals(
  full: { width: number; height: number; format: string },
  resized: DecodedImage,
): AnalysisMeta {
  const divisor = gcd(full.width, full.height);
  const ratioW = Math.round(full.width / divisor);
  const ratioH = Math.round(full.height / divisor);
  const aspectRatio =
    ratioW > 32 || ratioH > 32
      ? `${(full.width / full.height).toFixed(2)}:1`
      : `${ratioW}:${ratioH}`;

  const dominantColors = extractDominantColors(resized, 4);
  const stats = computeBrightnessAndSharpness(resized);
  const imageType = inferImageType(
    dominantColors,
    stats.meanLuminance,
    stats.flatPixelRatio,
    stats.highSaturationRatio,
  );

  return {
    width: full.width,
    height: full.height,
    format: full.format,
    aspectRatio,
    imageType,
    brightness: stats.brightness,
    sharpness: stats.sharpness,
    dominantColors,
  };
}
