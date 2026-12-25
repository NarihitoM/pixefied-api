import { access, mkdir, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";

export function resolveCacheDir(customDir?: string): string {
  if (customDir) {
    return customDir;
  }
  if (process.env.VERCEL || process.env.AWS_LAMBDA_FUNCTION_NAME) {
    return join(tmpdir(), "pixefied");
  }
  return join(homedir(), ".cache", "pixefied");
}

async function fileExists(filePath: string): Promise<boolean> {
  try {
    await access(filePath);
    return true;
  } catch {
    return false;
  }
}

export async function ensureCachedFile(
  url: string,
  filename: string,
  cacheDir?: string,
): Promise<string> {
  const dir = resolveCacheDir(cacheDir);
  await mkdir(dir, { recursive: true });
  const target = join(dir, filename);

  if (await fileExists(target)) {
    return target;
  }

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to download model asset from ${url}: HTTP ${response.status}`);
  }
  const buffer = Buffer.from(await response.arrayBuffer());
  await writeFile(target, buffer);
  return target;
}
