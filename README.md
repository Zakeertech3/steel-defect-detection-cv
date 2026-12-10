# Steel Surface Defect Inspector

A full-stack computer vision application that detects and localizes six types of surface defects on hot-rolled steel strips using a fine-tuned **RF-DETR Small** model.

- **Live App:** [steel-defect-detection-cv.vercel.app](https://steel-defect-detection-cv.vercel.app)
- **Live API Docs:** [Modal FastAPI Swagger UI](https://zakeer1408--defect-detection-cv-defectdetector-api.us-east.modal.run/docs)
- **Model Weights:** [Zakeertechie3/rfdetr-neu-steel-defects](https://huggingface.co/Zakeertechie3/rfdetr-neu-steel-defects)
- **Dataset (Train & Validation):** [NEU Surface Defect Database on Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)

## What It Detects

Trained on the **NEU-DET** dataset (200x200 grayscale steel tiles) across 6 industrial defect classes:

`crazing` · `inclusion` · `patches` · `pitted_surface` · `rolled-in_scale` · `scratches`

**Validation performance:** `68.43% mAP@50` · `26.2 FPS` (benchmarked on T4 GPU)

## Key Features

- **One-click test samples:** Try all 6 defect classes directly in the browser without downloading images.
- **Custom image upload:** Drag and drop any `.jpg`, `.png`, or `.webp` steel surface image.
- **Live confidence filtering:** Fetches detections down to 15% and lets you adjust the confidence threshold slider instantly in the browser without extra API calls.
- **Inspection viewport:** Scroll to zoom, drag to pan micro-defects, hover detection rows to isolate bounding boxes, filter by class, export annotated PNGs, or copy the raw JSON response.
- **Clean predictions:** Class-aware Non-Maximum Suppression (NMS) on the backend merges overlapping duplicate boxes.

## Tools & Architecture

| Layer | Tools Used | Role |
| :--- | :--- | :--- |
| **Dataset** | Kaggle (NEU-DET) | Training and validation steel surface images and bounding boxes |
| **Model Training** | Google Colab (T4 GPU), RF-DETR Small | Fine-tuning and evaluating the detector |
| **Model Registry** | Hugging Face Hub | Hosting the trained checkpoint (`checkpoint_best_total.pth`) |
| **Backend & Inference** | Modal, FastAPI, OpenCV, Pillow | Serverless inference API with a persistent Modal Volume caching model weights and class-aware NMS |
| **Frontend** | React, TypeScript, Vite, Tailwind CSS v4, shadcn/ui, `react-zoom-pan-pinch` | Interactive QC inspection dashboard |
| **Hosting** | Vercel (Frontend), Modal (Backend) | Production deployment |

## Testing With Validation Images

The app includes 6 sample images from the NEU-DET validation set in the top bar. To test more images, download the dataset from [Kaggle (NEU Surface Defect Database)](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database), open the validation folder, and drag any image into the uploader.

> **Note:** Because the Modal backend scales to zero when idle, the first prediction after a quiet period takes a few seconds to warm up. Subsequent requests run in under a second.

## Running Locally

### Backend (Modal)
```bash
pip install modal
modal setup
modal deploy modal_app.py
```

### Frontend (Vite)
```bash
cd frontend
npm install
echo "VITE_API_URL=[https://zakeer1408--defect-detection-cv-defectdetector-api.us-east.modal.run](https://zakeer1408--defect-detection-cv-defectdetector-api.us-east.modal.run)" > .env
npm run dev
```
