import { readFile } from "node:fs/promises";
import type { LabelPrediction, ModelPreset, OnnxModelConfig } from "../types.js";
import { resizeToSquareRgb } from "../utils/image.js";
import { ensureCachedFile } from "./modelCache.js";
import { createFloat32Tensor, getOrCreateSession } from "./ortRuntime.js";

const DEFAULT_PRESET_CONFIGS: Record<Exclude<ModelPreset, "custom">, OnnxModelConfig> = {
  general: {
    modelUrl:
      process.env.PIXEFIED_GENERAL_MODEL_URL ??
      "https://huggingface.co/onnx-community/mobilenetv3_small_100.lamb_in1k/resolve/main/onnx/model.onnx",
    labelsUrl:
      process.env.PIXEFIED_GENERAL_LABELS_URL ??
      "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt",
    inputSize: 224,
    multiLabel: false,
    threshold: 0.12,
  },
  anime: {
    modelUrl:
      process.env.PIXEFIED_ANIME_MODEL_URL ??
      "https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/model.onnx",
    labelsUrl:
      process.env.PIXEFIED_ANIME_LABELS_URL ??
      "https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/main/selected_tags.csv",
    inputSize: 448,
    multiLabel: true,
    threshold: 0.35,
  },
};

const labelsCache = new Map<string, Promise<string[]>>();

function parseLabels(raw: string, isCsv: boolean): string[] {
  const lines = raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  if (!isCsv) {
    return lines;
  }

  return lines.slice(1).map((line) => {
    const parts = line.split(",");
    return (parts[1] ?? parts[0] ?? "").replace(/_/g, " ");
  });
}

function softmax(logits: Float32Array): number[] {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i]!;
    if (v > maxVal) {
      maxVal = v;
    }
  }
  const exps = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i]! - maxVal);
    exps[i] = e;
    sum += e;
  }
  return exps.map((e) => e / (sum || 1));
}

function sigmoid(val: number): number {
  return 1 / (1 + Math.exp(-val));
}

export async function classifyWithOnnx(
  rawBuffer: Buffer,
  preset: Exclude<ModelPreset, "custom">,
  topK: number,
  minConfidence: number,
  overrideConfig?: Partial<OnnxModelConfig>,
  cacheDir?: string,
): Promise<LabelPrediction[]> {
  const baseConfig = DEFAULT_PRESET_CONFIGS[preset];
  const config: OnnxModelConfig = {
    modelUrl: overrideConfig?.modelUrl ?? baseConfig.modelUrl,
    labelsUrl: overrideConfig?.labelsUrl ?? baseConfig.labelsUrl,
    inputSize: overrideConfig?.inputSize ?? baseConfig.inputSize,
    multiLabel: overrideConfig?.multiLabel ?? baseConfig.multiLabel,
    threshold: overrideConfig?.threshold ?? baseConfig.threshold,
  };

  const sessionKey = `classify:${preset}:${config.modelUrl}`;
  const modelPath = await ensureCachedFile(config.modelUrl, `${preset}.onnx`, cacheDir);

  const labelsKey = `${preset}:${config.labelsUrl}`;
  if (!labelsCache.has(labelsKey)) {
    labelsCache.set(
      labelsKey,
      (async () => {
        const isCsv = config.labelsUrl.endsWith(".csv");
        const ext = isCsv ? "csv" : "txt";
        const labelsPath = await ensureCachedFile(
          config.labelsUrl,
          `${preset}_labels.${ext}`,
          cacheDir,
        );
        const text = await readFile(labelsPath, "utf-8");
        return parseLabels(text, isCsv);
      })(),
    );
  }

  const [session, labels] = await Promise.all([
    getOrCreateSession(sessionKey, modelPath),
    labelsCache.get(labelsKey)!,
  ]);

  const size = config.inputSize;
  const rgb = await resizeToSquareRgb(rawBuffer, size);
  const floatData = new Float32Array(3 * size * size);
  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const area = size * size;

  for (let i = 0; i < area; i++) {
    const r = (rgb[i * 3] ?? 0) / 255;
    const g = (rgb[i * 3 + 1] ?? 0) / 255;
    const b = (rgb[i * 3 + 2] ?? 0) / 255;
    if (preset === "anime") {
      floatData[i * 3] = b * 255;
      floatData[i * 3 + 1] = g * 255;
      floatData[i * 3 + 2] = r * 255;
    } else {
      floatData[i] = (r - mean[0]!) / std[0]!;
      floatData[area + i] = (g - mean[1]!) / std[1]!;
      floatData[2 * area + i] = (b - mean[2]!) / std[2]!;
    }
  }

  const dims = preset === "anime" ? [1, size, size, 3] : [1, 3, size, size];
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  if (!inputName || !outputName) {
    return [];
  }

  const tensor = createFloat32Tensor(floatData, dims);
  const outputs = await session.run({ [inputName]: tensor });
  const rawOutput = outputs[outputName]?.data;
  if (!(rawOutput instanceof Float32Array)) {
    return [];
  }

  const scores = config.multiLabel
    ? Array.from(rawOutput, (v) => (v >= 0 && v <= 1 ? v : sigmoid(v)))
    : softmax(rawOutput);

  const threshold = config.threshold ?? minConfidence;
  const effectiveMin = preset === "general" ? Math.min(minConfidence, threshold) : Math.max(minConfidence, threshold);

  return scores
    .map((score, idx) => ({
      name: labels[idx] ?? `class_${idx}`,
      confidence: Number(score.toFixed(4)),
      source: `onnx-${preset}`,
    }))
    .filter((item) => item.confidence >= effectiveMin)
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, topK);
}
