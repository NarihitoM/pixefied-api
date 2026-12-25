import type { VercelRequest, VercelResponse } from "@vercel/node";
import { analyzeImageEngine } from "./_lib/engine.js";
import { applyCors, verifyApiKey } from "./_lib/http.js";
import { formatPrompt } from "./_lib/modules/formatter.js";
import type { AnalysisTask, CustomModelData, ModelPreset, PromptFormat } from "./_lib/types.js";

interface AnalyzeRequestBody {
  image?: string;
  preset?: ModelPreset;
  tasks?: AnalysisTask[];
  topK?: number;
  minConfidence?: number;
  customModel?: CustomModelData;
  promptFormat?: PromptFormat;
}

export default async function handler(req: VercelRequest, res: VercelResponse): Promise<void> {
  if (applyCors(req, res)) {
    return;
  }
  if (req.method !== "POST") {
    res.status(405).json({ error: "Method not allowed" });
    return;
  }
  if (!verifyApiKey(req, res)) {
    return;
  }

  try {
    const body = (req.body ?? {}) as AnalyzeRequestBody;
    if (!body.image || typeof body.image !== "string") {
      res.status(400).json({ error: "Missing required 'image' field (base64 data URL or HTTP URL)" });
      return;
    }

    const result = await analyzeImageEngine(body.image, {
      preset: body.preset,
      tasks: body.tasks,
      topK: body.topK,
      minConfidence: body.minConfidence,
      customModel: body.customModel,
    });

    const prompt = formatPrompt(result, { format: body.promptFormat ?? "markdown" });
    res.status(200).json({ ...result, prompt });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Failed to analyze image";
    res.status(500).json({ error: message });
  }
}
