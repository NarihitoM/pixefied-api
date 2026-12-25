import type { VercelRequest, VercelResponse } from "@vercel/node";
import { compareImagesEngine } from "./_lib/engine.js";
import { applyCors, verifyApiKey } from "./_lib/http.js";

interface CompareRequestBody {
  imageA?: string;
  imageB?: string;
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
    const body = (req.body ?? {}) as CompareRequestBody;
    if (!body.imageA || !body.imageB) {
      res.status(400).json({ error: "Missing required 'imageA' and 'imageB' fields" });
      return;
    }

    const result = await compareImagesEngine(body.imageA, body.imageB);
    res.status(200).json(result);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Failed to compare images";
    res.status(500).json({ error: message });
  }
}
