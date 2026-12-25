import type { VercelRequest, VercelResponse } from "@vercel/node";
import { applyCors, verifyApiKey } from "./_lib/http.js";
import { CustomClassifier } from "./_lib/modules/customClassifier.js";

interface TrainSample {
  label: string;
  image: string;
}

interface TrainRequestBody {
  samples?: TrainSample[];
  k?: number;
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
    const body = (req.body ?? {}) as TrainRequestBody;
    if (!Array.isArray(body.samples) || body.samples.length === 0) {
      res.status(400).json({ error: "Provide a non-empty 'samples' array of { label, image }" });
      return;
    }

    const classifier = new CustomClassifier({ k: body.k ?? 3 });
    await classifier.fit(body.samples);
    res.status(200).json({ model: classifier.toJSON() });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Failed to train custom model";
    res.status(500).json({ error: message });
  }
}
