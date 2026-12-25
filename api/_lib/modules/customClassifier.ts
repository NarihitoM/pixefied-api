import type { CustomModelData, CustomSampleVector, ImageInput, LabelPrediction } from "../types.js";
import { resolveImageBuffer } from "../utils/image.js";
import { cosineSimilarity, extractFeatureVectors } from "./features.js";

export class CustomClassifier {
  private readonly k: number;
  private samples: CustomSampleVector[] = [];
  private centroids: Record<string, number[]> = {};

  constructor(options?: { k?: number }) {
    this.k = options?.k ?? 3;
  }

  async addSample(label: string, image: ImageInput): Promise<void> {
    const buffer = await resolveImageBuffer(image);
    const { combined } = await extractFeatureVectors(buffer);
    this.samples.push({ label, vector: combined });
    this.recomputeCentroids();
  }

  async fit(entries: Array<{ label: string; image: ImageInput }>): Promise<void> {
    this.samples = [];
    for (const entry of entries) {
      const buffer = await resolveImageBuffer(entry.image);
      const { combined } = await extractFeatureVectors(buffer);
      this.samples.push({ label: entry.label, vector: combined });
    }
    this.recomputeCentroids();
  }

  async predict(image: ImageInput, topK = 5, minConfidence = 0.2): Promise<LabelPrediction[]> {
    const buffer = await resolveImageBuffer(image);
    return this.predictBuffer(buffer, topK, minConfidence);
  }

  async predictBuffer(rawBuffer: Buffer, topK = 5, minConfidence = 0.2): Promise<LabelPrediction[]> {
    if (this.samples.length === 0) {
      return [];
    }

    const { combined } = await extractFeatureVectors(rawBuffer);

    const scoredSamples = this.samples
      .map((sample) => ({
        label: sample.label,
        score: cosineSimilarity(combined, sample.vector),
      }))
      .sort((a, b) => b.score - a.score);

    const neighbors = scoredSamples.slice(0, Math.min(this.k, scoredSamples.length));
    const knnScores = new Map<string, number>();
    let totalWeight = 0;

    for (const n of neighbors) {
      const weight = Math.max(0.001, n.score);
      knnScores.set(n.label, (knnScores.get(n.label) ?? 0) + weight);
      totalWeight += weight;
    }

    const labelScores = new Map<string, number>();
    for (const [label, centroid] of Object.entries(this.centroids)) {
      const centroidSim = cosineSimilarity(combined, centroid);
      const knnSim = totalWeight > 0 ? (knnScores.get(label) ?? 0) / totalWeight : 0;
      const blended = 0.6 * knnSim + 0.4 * centroidSim;
      labelScores.set(label, blended);
    }

    return Array.from(labelScores.entries())
      .map(([name, confidence]) => ({
        name,
        confidence: Number(confidence.toFixed(4)),
        source: "custom-hog-knn",
      }))
      .filter((item) => item.confidence >= minConfidence)
      .sort((a, b) => b.confidence - a.confidence)
      .slice(0, topK);
  }

  toJSON(): CustomModelData {
    return {
      version: 1,
      algorithm: "hog-color-knn",
      k: this.k,
      samples: this.samples,
      centroids: this.centroids,
    };
  }

  static fromJSON(data: CustomModelData): CustomClassifier {
    const instance = new CustomClassifier({ k: data.k });
    instance.samples = data.samples;
    instance.centroids = data.centroids;
    return instance;
  }

  private recomputeCentroids(): void {
    const grouped = new Map<string, number[][]>();
    for (const sample of this.samples) {
      const list = grouped.get(sample.label) ?? [];
      list.push(sample.vector);
      grouped.set(sample.label, list);
    }

    const nextCentroids: Record<string, number[]> = {};
    for (const [label, vectors] of grouped.entries()) {
      const dim = vectors[0]?.length ?? 0;
      const mean = new Array<number>(dim).fill(0);
      for (const vec of vectors) {
        for (let i = 0; i < dim; i++) {
          mean[i] = (mean[i] ?? 0) + (vec[i] ?? 0);
        }
      }
      for (let i = 0; i < dim; i++) {
        mean[i] = (mean[i] ?? 0) / vectors.length;
      }
      nextCentroids[label] = mean;
    }

    this.centroids = nextCentroids;
  }
}
