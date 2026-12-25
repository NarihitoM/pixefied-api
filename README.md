<p align="center">
  <img src="./assets/logo.png" alt="pixefied" width="100%" />
</p>

# pixefied-api

Vercel Serverless machine learning API for **pixefied** — turns images into structured visual analytics, custom-trained or ONNX labels, similarity scores, and deterministic scene descriptions designed for **non-vision (text-only) AI models**, without using generative AI models.

## Features

- **Visual Analytics**: dimensions, aspect ratio, K-Means dominant colors, brightness, Laplacian sharpness, and image type classification (`photo`, `screenshot`, `document`, `illustration`, `graphic`)
- **Custom ML Trainer (`POST /api/train`)**: HOG + Color Histogram + k-NN / Nearest Centroid to train custom labels (such as anime characters, products, or icons) in milliseconds and export portable JSON models
- **Image Similarity (`POST /api/compare`)**: Color Histogram + HOG Cosine Similarity with duplicate detection
- **Optional ONNX Classification**: `general` (MobileNetV3) and `anime` (WD14/Danbooru) presets with `/tmp/pixefied` serverless caching
- **Deterministic Scene Synthesizer & LLM Prompt Formatter**: outputs ready-to-inject `markdown`, `xml`, `compact`, and `json` context blocks

## Endpoints

- `GET /api/health`
- `POST /api/analyze`
- `POST /api/compare`
- `POST /api/train`

## Deploy to Vercel

```bash
npm install
npx vercel deploy
```

## Development

```bash
npm run typecheck
npm test
```
