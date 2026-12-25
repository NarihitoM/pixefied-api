<p align="center">
  <img src="./assets/logo.png" alt="pixefied" width="100%" />
</p>

# pixefied-api

Serverless machine learning API for **pixefied** — turns images into structured visual analytics, custom-trained or ONNX labels, similarity scores, and deterministic scene descriptions designed for **non-vision (text-only) AI models**, without using generative AI models.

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

## Example Response (`POST /api/analyze`)

```json
{
  "meta": {
    "width": 640,
    "height": 640,
    "format": "jpeg",
    "aspectRatio": "1:1",
    "imageType": "photo",
    "brightness": "balanced",
    "sharpness": "sharp",
    "dominantColors": [
      { "hex": "#1b3249", "name": "charcoal", "ratio": 0.298 },
      { "hex": "#dadddf", "name": "white", "ratio": 0.282 },
      { "hex": "#7cb3e4", "name": "sky blue", "ratio": 0.26 },
      { "hex": "#4199b1", "name": "teal", "ratio": 0.161 }
    ]
  },
  "labels": [
    { "name": "seashore", "confidence": 0.297, "source": "onnx-general" },
    { "name": "sandbar", "confidence": 0.1786, "source": "onnx-general" },
    { "name": "promontory", "confidence": 0.1383, "source": "onnx-general" }
  ],
  "objects": [
    {
      "name": "person",
      "confidence": 0.9154,
      "region": "bottom-center",
      "box": { "x": 363, "y": 276, "width": 106, "height": 331 }
    },
    {
      "name": "backpack",
      "confidence": 0.3298,
      "region": "center",
      "box": { "x": 388, "y": 337, "width": 63, "height": 96 }
    }
  ],
  "text": {
    "fullText": "",
    "blocks": []
  },
  "description": "A balanced, sharp square photo (640x640, 1:1) classified as seashore (30%), sandbar (18%), promontory (14%). Detected objects: 1 person (bottom-center), 1 backpack (center). Dominant colors: charcoal, white, sky blue.",
  "timingMs": 420,
  "prompt": "[Image Analysis]\n- Summary: A balanced, sharp square photo (640x640, 1:1) classified as seashore (30%), sandbar (18%), promontory (14%). Detected objects: 1 person (bottom-center), 1 backpack (center). Dominant colors: charcoal, white, sky blue.\n- Type: photo (640x640, balanced, sharp)\n- Labels: seashore (30%), sandbar (18%), promontory (14%)\n- Objects: person (92%, bottom-center), backpack (33%, center)\n- Dominant Colors: charcoal (#1b3249, 30%), white (#dadddf, 28%), sky blue (#7cb3e4, 26%), teal (#4199b1, 16%)"
}
```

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
