import { readFile } from "node:fs/promises";
import sharp from "sharp";
import type { DecodedImage, ImageInput } from "../types.js";

export async function resolveImageBuffer(input: ImageInput): Promise<Buffer> {
  if (Buffer.isBuffer(input)) {
    return input;
  }
  if (input instanceof Uint8Array) {
    return Buffer.from(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input.startsWith("data:")) {
    const commaIndex = input.indexOf(",");
    if (commaIndex === -1) {
      throw new Error("Invalid data URL image input");
    }
    return Buffer.from(input.slice(commaIndex + 1), "base64");
  }
  if (input.startsWith("http://") || input.startsWith("https://")) {
    const response = await fetch(input);
    if (!response.ok) {
      throw new Error(`Failed to fetch image: HTTP ${response.status}`);
    }
    const arrayBuffer = await response.arrayBuffer();
    return Buffer.from(arrayBuffer);
  }
  return readFile(input);
}

export async function decodeImage(
  input: ImageInput,
  maxDimension = 256,
): Promise<{ full: { width: number; height: number; format: string }; resized: DecodedImage; rawBuffer: Buffer }> {
  const rawBuffer = await resolveImageBuffer(input);
  const metadata = await sharp(rawBuffer).metadata();
  const fullWidth = metadata.width ?? 0;
  const fullHeight = metadata.height ?? 0;
  const format = metadata.format ?? "unknown";

  if (fullWidth <= 0 || fullHeight <= 0) {
    throw new Error("Unable to decode image dimensions");
  }

  const { data, info } = await sharp(rawBuffer)
    .resize(maxDimension, maxDimension, { fit: "inside", withoutEnlargement: true })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  return {
    full: { width: fullWidth, height: fullHeight, format },
    resized: {
      width: info.width,
      height: info.height,
      format,
      channels: info.channels,
      data: new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    },
    rawBuffer,
  };
}

export async function resizeToSquareRgb(rawBuffer: Buffer, size: number): Promise<Uint8Array> {
  const { data } = await sharp(rawBuffer)
    .resize(size, size, { fit: "fill" })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}
