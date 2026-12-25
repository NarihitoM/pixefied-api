import type { VercelRequest, VercelResponse } from "@vercel/node";

export function applyCors(req: VercelRequest, res: VercelResponse): boolean {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key");

  if (req.method === "OPTIONS") {
    res.status(204).end();
    return true;
  }
  return false;
}

export function verifyApiKey(req: VercelRequest, res: VercelResponse): boolean {
  const requiredKey = process.env.PIXEFIED_API_KEY;
  if (!requiredKey) {
    return true;
  }
  const headerKey =
    req.headers["x-api-key"] ??
    (typeof req.headers.authorization === "string"
      ? req.headers.authorization.replace(/^Bearer\s+/i, "")
      : undefined);

  if (headerKey !== requiredKey) {
    res.status(401).json({ error: "Unauthorized" });
    return false;
  }
  return true;
}
