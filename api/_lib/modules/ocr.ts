import { mkdir } from "node:fs/promises";
import sharp from "sharp";
import { createWorker, type Worker } from "tesseract.js";
import type { BrightnessLevel, OcrBlock, OcrResult } from "../types.js";
import { resolveCacheDir } from "./modelCache.js";

let workerPromise: Promise<Worker> | null = null;

async function getOcrWorker(cacheDir?: string): Promise<Worker> {
  if (!workerPromise) {
    const dir = resolveCacheDir(cacheDir);
    workerPromise = (async () => {
      await mkdir(dir, { recursive: true });
      return createWorker("eng", 1, {
        cachePath: dir,
      });
    })().catch((err) => {
      workerPromise = null;
      throw err;
    });
  }
  return workerPromise;
}

function regionFromBox(
  bbox: { x0: number; y0: number; x1: number; y1: number },
  width: number,
  height: number,
): string {
  const cx = (bbox.x0 + bbox.x1) / 2 / Math.max(1, width);
  const cy = (bbox.y0 + bbox.y1) / 2 / Math.max(1, height);
  const v = cy < 0.33 ? "top" : cy > 0.67 ? "bottom" : "middle";
  const h = cx < 0.33 ? "left" : cx > 0.67 ? "right" : "center";
  return v === "middle" && h === "center" ? "center" : `${v}-${h}`;
}

async function preprocessForOcr(
  rawBuffer: Buffer,
  brightness: BrightnessLevel,
): Promise<{ png: Buffer; width: number; height: number }> {
  let pipeline = sharp(rawBuffer)
    .resize(1400, 1400, { fit: "inside", withoutEnlargement: true })
    .flatten({ background: brightness === "dark" ? "#000000" : "#ffffff" })
    .greyscale()
    .normalize();

  if (brightness === "dark") {
    pipeline = pipeline.negate({ alpha: false });
  }

  const { data, info } = await pipeline
    .sharpen()
    .png()
    .toBuffer({ resolveWithObject: true });

  return { png: data, width: info.width, height: info.height };
}

export async function extractTextWithOcr(
  rawBuffer: Buffer,
  brightness: BrightnessLevel,
  cacheDir?: string,
): Promise<OcrResult> {
  const { png, width, height } = await preprocessForOcr(rawBuffer, brightness);
  const worker = await getOcrWorker(cacheDir);
  const result = await worker.recognize(png, {}, { blocks: true });

  const blocks: OcrBlock[] = [];
  const rawBlocks = result.data.blocks ?? [];
  for (const block of rawBlocks) {
    for (const para of block.paragraphs ?? []) {
      for (const line of para.lines ?? []) {
        const cleaned = line.text.replace(/\s+/g, " ").trim();
        const confidence = Math.max(0, Math.min(1, (line.confidence ?? 0) / 100));
        if (cleaned.length > 0 && confidence >= 0.35) {
          blocks.push({
            text: cleaned,
            confidence: Number(confidence.toFixed(4)),
            region: regionFromBox(line.bbox, width, height),
          });
        }
      }
    }
  }

  const fullText = blocks.length > 0
    ? blocks.map((b) => b.text).join("\n")
    : result.data.text.replace(/\r\n/g, "\n").trim();

  return { fullText, blocks };
}
