import io
import os
import time
import modal

app = modal.App("defect-detection-cv")

# Persistent volume to cache Hugging Face weights (downloads only once)
weights_vol = modal.Volume.from_name("rfdetr-neu-weights", create_if_missing=True)
WEIGHTS_DIR = "/weights"
REPO_ID = "Zakeertechie3/rfdetr-neu-steel-defects"
FILENAME = "checkpoint_best_total.pth"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
CLIP_DIR = os.path.join(WEIGHTS_DIR, "clip-vit-base-patch32")

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

STEEL_PROMPTS = [
    "a close-up grayscale macro photograph of a rolled steel metal surface with surface texture",
    "an industrial microscopy image of sheet metal, steel plate, scratches, or pitting",
    "a monochrome texture of brushed or hot-rolled metallic steel",
]

NON_STEEL_PROMPTS = [
    "a portrait photograph of a human face or person",
    "a photograph of an animal, plant, food, vehicle, or outdoor scenery",
    "a photograph of an indoor room, everyday object, or electronic device",
    "a document, text page, chart, illustration, or computer screenshot",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "rfdetr",
        "transformers",
        "huggingface_hub",
        "fastapi[standard]",
        "python-multipart",
        "pillow",
    )
    # Remove any conflicting OpenCV 5.x wheels pulled by rfdetr/supervision,
    # then install only OpenCV 4.12 headless (verified headless + Haar cascade support)
    .run_commands(
        "pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless || true",
        "pip install --no-cache-dir opencv-python-headless==4.12.0.88",
        'python -c "import os, cv2; p = os.path.join(cv2.data.haarcascades, \'haarcascade_frontalface_default.xml\'); c = cv2.CascadeClassifier(p); assert not c.empty(), \'Failed to load Haar cascade\'; print(\'OpenCV verified:\', cv2.__version__)"',
    )
)


def extract_tensor(features):
    """Handle both transformers v4 (Tensor) and v5+ (BaseModelOutputWithPooling)."""
    return features.pooler_output if hasattr(features, "pooler_output") else features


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
    cpu=4.0,
    memory=4096,
    enable_memory_snapshot=True,
    timeout=300,
    scaledown_window=300,
)
class DefectDetector:
    @modal.enter(snap=True)
    def load_model(self):
        import cv2
        import torch
        from huggingface_hub import hf_hub_download
        from PIL import Image
        from rfdetr import RFDETR
        from transformers import CLIPModel, CLIPProcessor

        # 1. Load RF-DETR from persistent volume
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

        # 2. Load OpenCV frontal face cascade (OpenCV 4.12 headless)
        self.face_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = os.path.join(
                cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
            )
            if os.path.exists(cascade_path):
                cascade = cv2.CascadeClassifier(cascade_path)
                if not cascade.empty():
                    self.face_cascade = cascade

        # 3. Load CLIP once (verify config.json exists before using local_files_only)
        clip_config_path = os.path.join(CLIP_DIR, "config.json")
        if os.path.exists(clip_config_path):
            self.clip_model = CLIPModel.from_pretrained(CLIP_DIR, local_files_only=True)
            self.clip_processor = CLIPProcessor.from_pretrained(
                CLIP_DIR, local_files_only=True
            )
        else:
            print(f"Downloading {CLIP_MODEL_ID}...")
            self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID)
            self.clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
            os.makedirs(CLIP_DIR, exist_ok=True)
            self.clip_model.save_pretrained(CLIP_DIR)
            self.clip_processor.save_pretrained(CLIP_DIR)
            weights_vol.commit()

        self.clip_model.eval()

        # 4. Pre-compute and normalize all 7 CLIP text embeddings once at startup
        all_prompts = STEEL_PROMPTS + NON_STEEL_PROMPTS
        text_inputs = self.clip_processor(
            text=all_prompts, return_tensors="pt", padding=True
        )
        with torch.no_grad():
            text_features = extract_tensor(
                self.clip_model.get_text_features(**text_inputs)
            )
            self.text_embeds = text_features / text_features.norm(dim=-1, keepdim=True)
            self.logit_scale = self.clip_model.logit_scale.exp().detach()

            # Warm up CPU kernels before capturing the Modal memory snapshot
            dummy = Image.new("RGB", (200, 200), color=(128, 128, 128))
            _ = self.check_steel_surface(dummy)
            _ = self.predictor.predict(dummy, threshold=0.35)

        print("RF-DETR + OpenCV + CLIP gatekeeper loaded, warmed up, and ready.")

    def check_steel_surface(self, img) -> tuple[bool, str | None]:
        import cv2
        import numpy as np
        import torch

        # Downscale copy for fast OpenCV + CLIP preprocessing (leaves RF-DETR image untouched)
        max_dim = 320
        if max(img.width, img.height) > max_dim:
            scale = max_dim / max(img.width, img.height)
            small_img = img.resize(
                (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
            )
        else:
            small_img = img

        rgb = np.array(small_img)
        h, w = rgb.shape[:2]

        # Stage 1A: OpenCV HSV color saturation check (steel inspection tiles are grayscale)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mean_saturation = float(hsv[:, :, 1].mean())
        if mean_saturation > 30.0:
            return (
                False,
                f"Rejected by OpenCV color check: image appears to be a full-color photo (saturation {mean_saturation:.1f}/255), whereas NEU-DET steel inspection images are grayscale.",
            )

        # Stage 1B: OpenCV frontal face check on downscaled grayscale copy
        if self.face_cascade is not None:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            eq_gray = cv2.equalizeHist(gray)
            min_face = max(30, min(h, w) // 6)
            faces = self.face_cascade.detectMultiScale(
                eq_gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(min_face, min_face),
            )
            if len(faces) > 0:
                return (
                    False,
                    "Rejected by OpenCV face detector: human face detected in upload. Please upload a hot-rolled steel surface image.",
                )

        # Stage 2: Fast CLIP image-only embedding against pre-computed text embeddings
        image_inputs = self.clip_processor(images=small_img, return_tensors="pt")
        with torch.no_grad():
            image_features = extract_tensor(
                self.clip_model.get_image_features(**image_inputs)
            )
            image_embeds = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = (image_embeds @ self.text_embeds.T) * self.logit_scale
            probs = logits.softmax(dim=-1)[0]

        steel_score = float(probs[: len(STEEL_PROMPTS)].sum().item())
        if steel_score < 0.45:
            non_steel_probs = probs[len(STEEL_PROMPTS) :]
            best_non_steel_idx = int(torch.argmax(non_steel_probs).item())
            matched_desc = NON_STEEL_PROMPTS[best_non_steel_idx]
            return (
                False,
                f"Rejected by CLIP domain filter ({steel_score * 100:.1f}% steel match): image looks like {matched_desc}.",
            )

        return True, None

    @modal.asgi_app()
    def api(self):
        from fastapi import FastAPI, File, Query, UploadFile
        from fastapi.middleware.cors import CORSMiddleware
        from PIL import Image

        web_app = FastAPI(
            title="Industrial Steel Defect Detection API",
            description="RF-DETR Small fine-tuned on NEU-DET with OpenCV + CLIP out-of-distribution gatekeeper.",
            version="1.3.1",
        )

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
            force: bool = Query(default=False),
        ):
            contents = await file.read()
            img = Image.open(io.BytesIO(contents)).convert("RGB")

            t0 = time.perf_counter()

            if not force:
                is_steel, warning_msg = self.check_steel_surface(img)
                if not is_steel:
                    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                    return {
                        "filename": file.filename,
                        "image_size": {"width": img.width, "height": img.height},
                        "is_steel_surface": False,
                        "warning": warning_msg,
                        "num_defects": 0,
                        "latency_ms": latency_ms,
                        "detections": [],
                    }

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
                "is_steel_surface": True,
                "warning": None,
                "num_defects": len(results),
                "latency_ms": latency_ms,
                "detections": results,
            }

        return web_app
