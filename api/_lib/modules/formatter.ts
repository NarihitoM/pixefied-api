import type { AnalysisResultData, PromptOptions } from "../types.js";

export function formatPrompt(result: AnalysisResultData, options?: PromptOptions): string {
  const format = options?.format ?? "markdown";
  const includeColors = options?.includeColors ?? true;
  const includeText = options?.includeText ?? true;
  const maxTextLength = options?.maxTextLength ?? 600;

  if (format === "json") {
    return JSON.stringify(result, null, 2);
  }

  const cleanText = result.text.fullText.trim().slice(0, maxTextLength);
  const colors = result.meta.dominantColors
    .map((c) => `${c.name} (${c.hex}, ${Math.round(c.ratio * 100)}%)`)
    .join(", ");
  const labels = result.labels
    .map((l) => `${l.name} (${Math.round(l.confidence * 100)}%)`)
    .join(", ");
  const objects = result.objects
    .map((o) => `${o.name} (${Math.round(o.confidence * 100)}%, ${o.region})`)
    .join(", ");

  if (format === "compact") {
    const segments = [
      `IMG[${result.meta.imageType} ${result.meta.width}x${result.meta.height} ${result.meta.brightness}/${result.meta.sharpness}]`,
      labels ? `LABELS[${labels}]` : "",
      objects ? `OBJECTS[${objects}]` : "",
      includeColors && colors ? `COLORS[${colors}]` : "",
      includeText && cleanText ? `TEXT[${cleanText.replace(/\s+/g, " ")}]` : "",
    ].filter(Boolean);
    return segments.join(" | ");
  }

  if (format === "xml") {
    const lines = [
      "<image_analysis>",
      `  <summary>${result.description}</summary>`,
      `  <meta type="${result.meta.imageType}" width="${result.meta.width}" height="${result.meta.height}" brightness="${result.meta.brightness}" sharpness="${result.meta.sharpness}" />`,
    ];
    if (labels) {
      lines.push(`  <labels>${labels}</labels>`);
    }
    if (objects) {
      lines.push(`  <objects>${objects}</objects>`);
    }
    if (includeColors && colors) {
      lines.push(`  <colors>${colors}</colors>`);
    }
    if (includeText && cleanText) {
      lines.push(`  <text>${cleanText}</text>`);
    }
    lines.push("</image_analysis>");
    return lines.join("\n");
  }

  const lines = [
    "[Image Analysis]",
    `- Summary: ${result.description}`,
    `- Type: ${result.meta.imageType} (${result.meta.width}x${result.meta.height}, ${result.meta.brightness}, ${result.meta.sharpness})`,
  ];
  if (labels) {
    lines.push(`- Labels: ${labels}`);
  }
  if (objects) {
    lines.push(`- Objects: ${objects}`);
  }
  if (includeColors && colors) {
    lines.push(`- Dominant Colors: ${colors}`);
  }
  if (includeText && cleanText) {
    lines.push(`- Extracted Text:\n  ${cleanText.split("\n").join("\n  ")}`);
  }
  return lines.join("\n");
}
