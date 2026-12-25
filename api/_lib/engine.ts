import { performance } from "node:perf_hooks";
import type {
  AnalysisResultData,
  AnalysisTask,
  CompareResult,
  CustomModelData,
  DetectedObject,
  ImageInput,
  LabelPrediction,
  ModelPreset,
  OcrResult,
  OnnxModelConfig,
} from "./types.js";
import { analyzeVisuals } from "./modules/analytics.js";
import { CustomClassifier } from "./modules/customClassifier.js";
import { cosineSimilarity, extractFeatureVectors } from "./modules/features.js";
import { detectObjectsWithOnnx } from "./modules/objectDetector.js";
import { classifyWithOnnx } from "./modules/onnxClassifier.js";
import { extractTextWithOcr } from "./modules/ocr.js";
import { synthesizeDescription } from "./modules/synthesizer.js";
import { decodeImage, resolveImageBuffer } from "./utils/image.js";

export interface EngineAnalyzeOptions {
  preset?: ModelPreset;
  tasks?: AnalysisTask[];
  topK?: number;
  minConfidence?: number;
  customModel?: CustomModelData;
  onnxConfig?: Partial<OnnxModelConfig>;
  cacheDir?: string;
}

export async function analyzeImageEngine(
  input: ImageInput,
  options?: EngineAnalyzeOptions,
): Promise<AnalysisResultData> {
  const started = performance.now();
  const preset = options?.preset ?? "general";
  const tasks = options?.tasks ?? ["analytics", "classify", "detect", "ocr"];
  const topK = options?.topK ?? 5;
  const minConfidence = options?.minConfidence ?? 0.25;

  const { full, resized, rawBuffer } = await decodeImage(input);
  const meta = analyzeVisuals(full, resized);

  const shouldClassify = tasks.includes("classify");
  const shouldDetect =
    tasks.includes("detect") || (shouldClassify && preset === "general");
  const shouldOcr = tasks.includes("ocr");

  const labels: LabelPrediction[] = [];
  const objects: DetectedObject[] = [];
  let text: OcrResult = { fullText: "", blocks: [] };

  const work: Array<Promise<void>> = [];

  if (shouldClassify && options?.customModel) {
    work.push(
      (async () => {
        const custom = CustomClassifier.fromJSON(options.customModel!);
        const customPreds = await custom.predictBuffer(rawBuffer, topK, minConfidence);
        labels.push(...customPreds);
      })(),
    );
  }

  if (shouldClassify && (preset === "general" || preset === "anime")) {
    work.push(
      (async () => {
        try {
          const onnxPreds = await classifyWithOnnx(
            rawBuffer,
            preset,
            topK,
            minConfidence,
            options?.onnxConfig,
            options?.cacheDir,
          );
          labels.push(...onnxPreds);
        } catch {
        }
      })(),
    );
  }

  if (shouldDetect) {
    work.push(
      (async () => {
        try {
          const detected = await detectObjectsWithOnnx(
            rawBuffer,
            full.width,
            full.height,
            Math.max(0.3, minConfidence),
            15,
            options?.cacheDir,
          );
          objects.push(...detected);
        } catch {
        }
      })(),
    );
  }

  if (shouldOcr) {
    work.push(
      (async () => {
        try {
          text = await extractTextWithOcr(rawBuffer, meta.brightness, options?.cacheDir);
        } catch {
        }
      })(),
    );
  }

  await Promise.all(work);

  labels.sort((a, b) => b.confidence - a.confidence);
  const topLabels = labels.slice(0, topK);

  const description = synthesizeDescription(meta, topLabels, objects, text);
  const timingMs = Math.round(performance.now() - started);

  return {
    meta,
    labels: topLabels,
    objects,
    text,
    description,
    timingMs,
  };
}

export async function compareImagesEngine(
  imageA: ImageInput,
  imageB: ImageInput,
): Promise<CompareResult> {
  const [bufA, bufB] = await Promise.all([resolveImageBuffer(imageA), resolveImageBuffer(imageB)]);
  const [featA, featB] = await Promise.all([
    extractFeatureVectors(bufA),
    extractFeatureVectors(bufB),
  ]);

  const colorSimilarity = Number(cosineSimilarity(featA.color, featB.color).toFixed(4));
  const structureSimilarity = Number(cosineSimilarity(featA.structure, featB.structure).toFixed(4));
  const similarity = Number(cosineSimilarity(featA.combined, featB.combined).toFixed(4));

  return {
    similarity,
    colorSimilarity,
    structureSimilarity,
    likelyDuplicate: similarity >= 0.92,
  };
}
