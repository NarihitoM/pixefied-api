import type { VercelRequest, VercelResponse } from "@vercel/node";
import { applyCors } from "./_lib/http.js";

export default function handler(req: VercelRequest, res: VercelResponse): void {
  if (applyCors(req, res)) {
    return;
  }
  res.status(200).json({
    service: "pixefied",
    status: "ok",
    runtime: "vercel-node",
    endpoints: ["/api/health", "/api/analyze", "/api/compare", "/api/train"],
  });
}
