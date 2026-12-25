import type { AnalysisMeta, DetectedObject, LabelPrediction, OcrResult } from "../types.js";

function orientationLabel(width: number, height: number): string {
  if (width > height * 1.1) {
    return "landscape";
  }
  if (height > width * 1.1) {
    return "portrait";
  }
  return "square";
}

export function synthesizeDescription(
  meta: AnalysisMeta,
  labels: LabelPrediction[],
  objects: DetectedObject[],
  text: OcrResult,
): string {
  const parts: string[] = [];
  const orientation = orientationLabel(meta.width, meta.height);
  const article = meta.brightness === "balanced" ? "A" : "A";

  let lead = `${article} ${meta.brightness}, ${meta.sharpness} ${orientation} ${meta.imageType} (${meta.width}x${meta.height}, ${meta.aspectRatio})`;
  if (labels.length > 0) {
    const topLabels = labels
      .slice(0, 3)
      .map((l) => `${l.name} (${Math.round(l.confidence * 100)}%)`)
      .join(", ");
    lead += ` classified as ${topLabels}`;
  }
  parts.push(`${lead}.`);

  if (objects.length > 0) {
    const grouped = new Map<string, number>();
    for (const obj of objects) {
      grouped.set(obj.name, (grouped.get(obj.name) ?? 0) + 1);
    }
    const summary = Array.from(grouped.entries())
      .map(([name, count]) => `${count} ${name}${count > 1 ? "s" : ""}`)
      .join(", ");
    parts.push(`Detected objects: ${summary}.`);
  }

  if (meta.dominantColors.length > 0) {
    const colorNames = Array.from(new Set(meta.dominantColors.slice(0, 3).map((c) => c.name)));
    parts.push(`Dominant colors: ${colorNames.join(", ")}.`);
  }

  const trimmedText = text.fullText.replace(/\s+/g, " ").trim();
  if (trimmedText.length > 0) {
    const snippet = trimmedText.length > 140 ? `${trimmedText.slice(0, 140)}...` : trimmedText;
    parts.push(`Visible text: "${snippet}".`);
  }

  return parts.join(" ");
}
