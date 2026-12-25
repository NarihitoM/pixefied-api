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

function pluralize(word: string, count: number): string {
  if (count === 1) {
    return word;
  }
  if (word === "person") {
    return "people";
  }
  if (word.endsWith("s") || word.endsWith("x") || word.endsWith("ch")) {
    return `${word}es`;
  }
  return `${word}s`;
}

export function synthesizeDescription(
  meta: AnalysisMeta,
  labels: LabelPrediction[],
  objects: DetectedObject[],
  text: OcrResult,
): string {
  const parts: string[] = [];
  const orientation = orientationLabel(meta.width, meta.height);

  let lead = `A ${meta.brightness}, ${meta.sharpness} ${orientation} ${meta.imageType} (${meta.width}x${meta.height}, ${meta.aspectRatio})`;
  if (labels.length > 0) {
    const topLabels = labels
      .slice(0, 3)
      .map((l) => `${l.name} (${Math.round(l.confidence * 100)}%)`)
      .join(", ");
    lead += ` classified as ${topLabels}`;
  }
  parts.push(`${lead}.`);

  if (objects.length > 0) {
    const grouped = new Map<string, { count: number; regions: Set<string> }>();
    for (const obj of objects) {
      const entry = grouped.get(obj.name) ?? { count: 0, regions: new Set<string>() };
      entry.count += 1;
      entry.regions.add(obj.region);
      grouped.set(obj.name, entry);
    }
    const summary = Array.from(grouped.entries())
      .map(([name, info]) => {
        const regions = Array.from(info.regions).slice(0, 2).join(", ");
        return `${info.count} ${pluralize(name, info.count)} (${regions})`;
      })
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
