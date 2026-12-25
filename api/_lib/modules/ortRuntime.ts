import { readFile } from "node:fs/promises";
import * as ort from "onnxruntime-web/wasm";

ort.env.wasm.numThreads = 1;

const sessionCache = new Map<string, Promise<ort.InferenceSession>>();

export async function getOrCreateSession(
  cacheKey: string,
  modelPath: string,
): Promise<ort.InferenceSession> {
  if (!sessionCache.has(cacheKey)) {
    sessionCache.set(
      cacheKey,
      (async () => {
        const modelBytes = await readFile(modelPath);
        return ort.InferenceSession.create(modelBytes, {
          executionProviders: ["wasm"],
        });
      })(),
    );
  }
  return sessionCache.get(cacheKey)!;
}

export function createFloat32Tensor(data: Float32Array, dims: readonly number[]): ort.Tensor {
  return new ort.Tensor("float32", data, dims);
}
