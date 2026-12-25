import sharp from "sharp";
import { describe, expect, it } from "vitest";
import { analyzeImageEngine, compareImagesEngine } from "../api/_lib/engine.js";
import { CustomClassifier } from "../api/_lib/modules/customClassifier.js";

async function createSolidPng(r: number, g: number, b: number, width = 128, height = 128): Promise<Buffer> {
  return sharp({
    create: {
      width,
      height,
      channels: 3,
      background: { r, g, b },
    },
  })
    .png()
    .toBuffer();
}

describe("pixefied Vercel ML engine", () => {
  it("analyzes visual metadata, dominant colors, and deterministic description", async () => {
    const blueImg = await createSolidPng(30, 120, 240, 200, 100);
    const result = await analyzeImageEngine(blueImg, { tasks: ["analytics"] });

    expect(result.meta.width).toBe(200);
    expect(result.meta.height).toBe(100);
    expect(result.meta.aspectRatio).toBe("2:1");
    expect(result.meta.dominantColors[0]?.name).toBe("blue");
    expect(result.description).toContain("200x100");
  });

  it("trains and predicts custom classes using HOG + color histogram k-NN", async () => {
    const redImg = await createSolidPng(220, 30, 30);
    const greenImg = await createSolidPng(30, 200, 80);

    const trainer = new CustomClassifier({ k: 1 });
    await trainer.fit([
      { label: "character_red", image: redImg },
      { label: "character_green", image: greenImg },
    ]);

    const exported = trainer.toJSON();
    const result = await analyzeImageEngine(redImg, {
      preset: "custom",
      tasks: ["analytics", "classify"],
      customModel: exported,
    });

    expect(result.labels[0]?.name).toBe("character_red");
    expect(result.labels[0]?.source).toBe("custom-hog-knn");
  });

  it("compares two images via cosine similarity", async () => {
    const imgA = await createSolidPng(40, 180, 90);
    const imgB = await createSolidPng(42, 178, 92);
    const imgC = await createSolidPng(230, 20, 20);

    const same = await compareImagesEngine(imgA, imgB);
    const diff = await compareImagesEngine(imgA, imgC);

    expect(same.similarity).toBeGreaterThan(0.95);
    expect(same.likelyDuplicate).toBe(true);
    expect(diff.similarity).toBeLessThan(same.similarity);
  });

  it("extracts visible text via OCR on dark-background images", async () => {
    const svg = `<svg width="600" height="200" xmlns="http://www.w3.org/2000/svg">
      <rect width="100%" height="100%" fill="#000000"/>
      <text x="50%" y="55%" font-family="Arial, sans-serif" font-size="64" font-weight="bold" fill="#ffffff" text-anchor="middle">NariAi Assistance</text>
    </svg>`;
    const textImg = await sharp(Buffer.from(svg)).png().toBuffer();
    const result = await analyzeImageEngine(textImg, { tasks: ["analytics", "ocr"] });

    expect(result.text.fullText.toLowerCase()).toContain("nariai");
    expect(result.text.fullText.toLowerCase()).toContain("assistance");
    expect(result.description).toContain("Visible text:");
  }, 30000);
});
