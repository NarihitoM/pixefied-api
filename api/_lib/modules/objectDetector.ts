import sharp from "sharp";
import type { BoundingBox, DetectedObject } from "../types.js";
import { ensureCachedFile } from "./modelCache.js";
import { createFloat32Tensor, getOrCreateSession } from "./ortRuntime.js";

const DEFAULT_DETECTOR_MODEL_URL =
  process.env.PIXEFIED_DETECTOR_MODEL_URL ??
  "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx";

const COCO_LABELS: readonly string[] = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
  "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
  "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
  "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
  "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
  "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
  "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
  "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
  "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
  "toothbrush",
];

interface RawCandidate {
  classId: number;
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function computeIoU(a: RawCandidate, b: RawCandidate): number {
  const interX1 = Math.max(a.x1, b.x1);
  const interY1 = Math.max(a.y1, b.y1);
  const interX2 = Math.min(a.x2, b.x2);
  const interY2 = Math.min(a.y2, b.y2);
  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const interArea = interW * interH;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const unionArea = areaA + areaB - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

function applyNms(candidates: RawCandidate[], iouThreshold: number, maxDetections: number): RawCandidate[] {
  const sorted = [...candidates].sort((a, b) => b.confidence - a.confidence);
  const kept: RawCandidate[] = [];

  for (const cand of sorted) {
    let suppressed = false;
    for (const existing of kept) {
      if (existing.classId === cand.classId && computeIoU(existing, cand) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(cand);
      if (kept.length >= maxDetections) {
        break;
      }
    }
  }

  return kept;
}

function describeRegion(box: BoundingBox, imgW: number, imgH: number): string {
  const cx = (box.x + box.width / 2) / Math.max(1, imgW);
  const cy = (box.y + box.height / 2) / Math.max(1, imgH);
  const row = cy < 0.33 ? "top" : cy > 0.67 ? "bottom" : "center";
  const col = cx < 0.33 ? "left" : cx > 0.67 ? "right" : "center";
  if (row === "center" && col === "center") {
    return "center";
  }
  return `${row}-${col}`;
}

export async function detectObjectsWithOnnx(
  rawBuffer: Buffer,
  origWidth: number,
  origHeight: number,
  minConfidence = 0.3,
  maxDetections = 15,
  cacheDir?: string,
): Promise<DetectedObject[]> {
  const inputSize = 640;
  const modelPath = await ensureCachedFile(DEFAULT_DETECTOR_MODEL_URL, "yolov8n.onnx", cacheDir);
  const session = await getOrCreateSession(`detect:${DEFAULT_DETECTOR_MODEL_URL}`, modelPath);

  const scale = Math.min(inputSize / origWidth, inputSize / origHeight);
  const resizedW = Math.max(1, Math.round(origWidth * scale));
  const resizedH = Math.max(1, Math.round(origHeight * scale));
  const padX = Math.floor((inputSize - resizedW) / 2);
  const padY = Math.floor((inputSize - resizedH) / 2);

  const { data } = await sharp(rawBuffer)
    .resize(resizedW, resizedH, { fit: "fill" })
    .extend({
      top: padY,
      bottom: inputSize - resizedH - padY,
      left: padX,
      right: inputSize - resizedW - padX,
      background: { r: 114, g: 114, b: 114 },
    })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const area = inputSize * inputSize;
  const floatData = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    floatData[i] = (data[i * 3] ?? 0) / 255;
    floatData[area + i] = (data[i * 3 + 1] ?? 0) / 255;
    floatData[2 * area + i] = (data[i * 3 + 2] ?? 0) / 255;
  }

  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  if (!inputName || !outputName) {
    return [];
  }

  const tensor = createFloat32Tensor(floatData, [1, 3, inputSize, inputSize]);
  const outputs = await session.run({ [inputName]: tensor });
  const outputTensor = outputs[outputName];
  if (!outputTensor || !(outputTensor.data instanceof Float32Array)) {
    return [];
  }

  const dims = outputTensor.dims;
  const numChannels = dims[1] ?? 84;
  const numAnchors = dims[2] ?? 8400;
  const numClasses = numChannels - 4;
  const raw = outputTensor.data;

  const candidates: RawCandidate[] = [];
  for (let a = 0; a < numAnchors; a++) {
    let bestClass = -1;
    let bestScore = minConfidence;
    for (let c = 0; c < numClasses; c++) {
      const score = raw[(4 + c) * numAnchors + a] ?? 0;
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestClass === -1) {
      continue;
    }

    const cx = raw[a] ?? 0;
    const cy = raw[numAnchors + a] ?? 0;
    const w = raw[2 * numAnchors + a] ?? 0;
    const h = raw[3 * numAnchors + a] ?? 0;

    const x1 = Math.max(0, Math.min(origWidth, (cx - w / 2 - padX) / scale));
    const y1 = Math.max(0, Math.min(origHeight, (cy - h / 2 - padY) / scale));
    const x2 = Math.max(0, Math.min(origWidth, (cx + w / 2 - padX) / scale));
    const y2 = Math.max(0, Math.min(origHeight, (cy + h / 2 - padY) / scale));

    if (x2 - x1 < 4 || y2 - y1 < 4) {
      continue;
    }

    candidates.push({
      classId: bestClass,
      confidence: bestScore,
      x1,
      y1,
      x2,
      y2,
    });
  }

  const kept = applyNms(candidates, 0.45, maxDetections);

  return kept.map((det) => {
    const box: BoundingBox = {
      x: Math.round(det.x1),
      y: Math.round(det.y1),
      width: Math.round(det.x2 - det.x1),
      height: Math.round(det.y2 - det.y1),
    };
    return {
      name: COCO_LABELS[det.classId] ?? `object_${det.classId}`,
      confidence: Number(det.confidence.toFixed(4)),
      region: describeRegion(box, origWidth, origHeight),
      box,
    };
  });
}
