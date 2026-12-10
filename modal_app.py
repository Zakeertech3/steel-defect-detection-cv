import io
import os
import time
import modal

app = modal.App("defect-detection-cv")

# Persistent volume to cache your Hugging Face weights (downloads only once)
weights_vol = modal.Volume.from_name("rfdetr-neu-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"
REPO_ID = "Zakeertechie3/rfdetr-neu-steel-defects"
FILENAME = "checkpoint_best_total.pth"

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "rfdetr",
        "huggingface_hub",
        "fastapi[standard]",
        "python-multipart",
        "pillow",
        "opencv-python-headless",
    )
)


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def apply_class_nms(detections: list[dict], iou_threshold: float = 0.5) -> list[dict]:
    sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    kept: list[dict] = []
    for candidate in sorted_dets:
        overlaps_same_class = any(
            k["defect_type"] == candidate["defect_type"]
            and compute_iou(k["bbox_xyxy"], candidate["bbox_xyxy"]) >= iou_threshold
            for k in kept
        )
        if not overlaps_same_class:
            kept.append(candidate)
    return kept


@app.cls(
    image=image,
    volumes={WEIGHTS_DIR: weights_vol},
    timeout=300,
    scaledown_window=120,
)
class DefectDetector:
    @modal.enter()
    def load_model(self):
        from huggingface_hub import hf_hub_download
        from rfdetr import RFDETR

        ckpt_path = os.path.join(WEIGHTS_DIR, FILENAME)
        if not os.path.exists(ckpt_path):
            print(f"Downloading {FILENAME} from {REPO_ID}...")
            hf_hub_download(
                repo_id=REPO_ID,
                filename=FILENAME,
                local_dir=WEIGHTS_DIR,
            )
            weights_vol.commit()

        native_model = RFDETR.from_checkpoint(ckpt_path, device="cpu")
        self.predictor = native_model.inference(compile=False)
        print("RF-DETR steel defect model loaded and ready.")

    @modal.asgi_app()
    def api(self):
        from fastapi import FastAPI, File, Query, UploadFile
        from fastapi.middleware.cors import CORSMiddleware
        from PIL import Image

        web_app = FastAPI(
            title="Industrial Steel Defect Detection API",
            description="RF-DETR Small fine-tuned on NEU-DET (6 steel surface defect classes).",
            version="1.1.0",
        )

        # Allow requests from local Vite dev server and deployed Vercel/Cloudflare frontend
        web_app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @web_app.get("/health")
        async def health():
            return {"status": "ok", "model": REPO_ID, "classes": CLASSES}

        @web_app.post("/predict")
        async def predict(
            file: UploadFile = File(...),
            threshold: float = Query(default=0.35, ge=0.05, le=0.95),
            iou_threshold: float = Query(default=0.50, ge=0.10, le=0.95),
        ):
            contents = await file.read()
            img = Image.open(io.BytesIO(contents)).convert("RGB")

            t0 = time.perf_counter()
            detections = self.predictor.predict(img, threshold=threshold)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            raw_results = []
            for box, conf, cid in zip(
                detections.xyxy, detections.confidence, detections.class_id
            ):
                cid_int = int(cid)
                label = (
                    CLASSES[cid_int]
                    if 0 <= cid_int < len(CLASSES)
                    else f"class_{cid_int}"
                )
                raw_results.append(
                    {
                        "defect_type": label,
                        "confidence": round(float(conf), 3),
                        "bbox_xyxy": [round(float(x), 1) for x in box],
                    }
                )

            results = apply_class_nms(raw_results, iou_threshold=iou_threshold)

            return {
                "filename": file.filename,
                "image_size": {"width": img.width, "height": img.height},
                "num_defects": len(results),
                "latency_ms": latency_ms,
                "detections": results,
            }

        return web_app
