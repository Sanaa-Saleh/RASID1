
from pathlib import Path
from contextlib import asynccontextmanager
from threading import Lock
from uuid import uuid4
from datetime import datetime, timezone
from time import perf_counter
import base64
import logging

import cv2
import numpy as np
import torch

from ultralytics import YOLO

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from cnn_engine import (
    load_cnn,
    cnn_is_loaded,
    classify_object,
)

from verifier_engine import (
    load_verifier,
    verifier_is_loaded,
    verify_object,
)

from general_detector import (
    load_general_detector,
    general_detector_is_loaded,
    detect_general_objects,
)

from object_matcher import match_objects

from decision_engine import make_decision

# ==========================================
# 1. Project Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "04_Models" / "best.pt"

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CLASS_NAMES = {
    0: "airplane",
    1: "bird",
    2: "drone",
    3: "helicopter",
}

model = None
model_lock = Lock()

logger = logging.getLogger("uvicorn.error")


# ==========================================
# 2. Load Existing Trained Model
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global model

    if not MODEL_PATH.is_file():

        raise RuntimeError(
            f"Model file not found: {MODEL_PATH}"
        )

    logger.info("Loading RASID YOLO model...")

    model = YOLO(str(MODEL_PATH))

    actual_names = {
        int(key): value
        for key, value in model.names.items()
    }

    if actual_names != CLASS_NAMES:

        raise RuntimeError(
            f"Unexpected model classes: {actual_names}"
        )

    logger.info("RASID YOLO model loaded successfully")
    logger.info(f"Device: {DEVICE}")

    logger.info("Loading RASID CNN model...")

    load_cnn()

    logger.info("CNN is ready")

    logger.info("Loading RASID Object Verifier...")

    load_verifier()

    logger.info("Object Verifier is ready")

    logger.info("Loading General Detector...")

    load_general_detector()

    logger.info("General Detector is ready")

    yield

    model = None


# ==========================================
# 3. FastAPI Application
# ==========================================

app = FastAPI(
    title="RASID API",
    description="RASID Intelligent Detection System",
    version="0.1.0",
    lifespan=lifespan,
)


# ==========================================
# 4. Local Frontend Connection
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ==========================================
# 5. System Status
# ==========================================

@app.get("/api/status")
def home():

    return {
        "project": "RASID",
        "status": "online",
        "version": "0.1.0",
    }


@app.get("/api/health")
def health():

    return {
        "backend": "online",
        "model": "YOLOv8n",
        "model_loaded": model is not None,
        "cnn_loaded": cnn_is_loaded(),
        "verifier_loaded": verifier_is_loaded(),
        "device": "GPU" if DEVICE == 0 else "CPU",
        "classes": list(CLASS_NAMES.values()),
        "authentication_enabled": False,
        "automatic_fusion": False,
    }


# ==========================================
# 6. Model Inventory
# ==========================================

@app.get("/api/models")
def models():

    return {
        "models": [
            {
                "name": "YOLOv8n",
                "role": "Object Detection",
                "loaded": model is not None,
            },
            {
                "name": "Custom CNN",
                "role": "Image Classification",
                "loaded": cnn_is_loaded(),
            },
            {
                "name": "SVM-RBF",
                "role": "Classical Classification",
                "loaded": False,
            },
            {
                "name": "KNN",
                "role": "Baseline Classification",
                "loaded": False,
            },
            {
                "name": "Random Forest",
                "role": "Ensemble Classification",
                "loaded": False,
            },
            {
                "name": "Object Verifier",
                "role": "Experimental Verification",
                "loaded": verifier_is_loaded(),
            },
        ]
    }


# ==========================================
# 7. Image Detection Endpoint
# ==========================================

@app.post("/api/detection")
def detect_image(
    file: UploadFile = File(...)
):

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Detection model is not loaded.",
        )

    if file.content_type not in ALLOWED_TYPES:

        raise HTTPException(
            status_code=415,
            detail="Only JPG, PNG and WEBP are supported.",
        )

    try:

        image_bytes = file.file.read(
            MAX_FILE_SIZE + 1
        )

    finally:

        file.file.close()

    if len(image_bytes) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB limit.",
        )

    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    # Decode original image

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8,
    )

    try:

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR,
        )

    except cv2.error:

        raise HTTPException(
            status_code=400,
            detail="Unable to decode the image.",
        )

    if image is None:

        raise HTTPException(
            status_code=400,
            detail="Unable to read the image.",
        )

    height, width = image.shape[:2]

    if width * height > MAX_IMAGE_PIXELS:

        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large.",
        )

    start_time = perf_counter()

    # Run existing YOLO model

    try:

        with model_lock:

            results = model.predict(
                source=image,
                conf=0.25,
                iou=0.70,
                imgsz=640,
                max_det=300,
                device=DEVICE,
                verbose=False,
                save=False,
            )

            result = results[0]

            detections = []

            if result.boxes is not None:

                for index, box in enumerate(result.boxes):

                    class_id = int(
                        box.cls.item()
                    )

                    confidence = float(
                        box.conf.item()
                    )

                    coordinates = (
                        box.xyxy[0]
                        .cpu()
                        .tolist()
                    )

                    x1, y1, x2, y2 = coordinates

                    detections.append({
                        "object_id": index + 1,
                        "class_id": class_id,
                        "class_name": CLASS_NAMES[class_id],
                        "detection_confidence": round(
                            confidence, 4
                        ),
                        "classification_confidence": None,
                        "verification_status": "not_run",
                        "bounding_box": {
                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),
                        },
                    })

            annotated_image = result.plot()

            inference_ms = result.speed.get(
                "inference"
            )

    except Exception:

        logger.exception("RASID detection failed")

        raise HTTPException(
            status_code=500,
            detail="Detection failed.",
        )


    # Independent CNN classification

    for detection in detections:

        try:

            cnn_result = classify_object(
                image,
                detection["bounding_box"],
            )

            detection["cnn"] = cnn_result

            detection["classification_confidence"] = (
                cnn_result["confidence"]
            )

            if cnn_result["status"] == "completed":

                detection["model_agreement"] = (
                    detection["class_name"]
                    == cnn_result["class_name"]
                )

            else:

                detection["model_agreement"] = None

        except Exception:

            logger.exception(
                "Independent CNN classification failed"
            )

            detection["cnn"] = {
                "status": "error",
                "class_name": None,
                "confidence": None,
                "probabilities": None,
                "processing_time_ms": None,
            }

            detection["classification_confidence"] = None

            detection["model_agreement"] = None

     
    # Independent Object Verification

    for detection in detections:

        try:

            verification = verify_object(
                image,
                detection["bounding_box"],
            )

            detection["verification"] = verification

            detection["verification_status"] = (
                verification["status"]
            )

        except Exception:

            logger.exception(
                "Object verification failed"
            )

            detection["verification_status"] = "error"

            detection["verification"] = {
                "status": "error",
                "accepted": None,
                "decision_score": None,
                "processing_time_ms": None,
            }


    # ==========================================
    # General Detection and Decision Engine
    # ==========================================

    general_result = detect_general_objects(image)

    matched_objects = match_objects(
        detections,
        general_result["detections"],
    )

    final_objects = []

    annotated_image = image.copy()

    for obj in matched_objects:

        rasid = obj["rasid"] or {}
        general = obj["general"] or {}

        cnn = rasid.get("cnn") or {}

        decision = make_decision(

            object_detected=True,

            rasid_class=rasid.get("class_name"),

            cnn_class=cnn.get("class_name"),

            verifier_status=rasid.get(
                "verification_status"
            ),

            general_class=general.get(
                "general_class"
            ),
        )

        final_object = {

            "object_id": obj["object_id"],

            "source": obj["source"],

            "status": decision["status"],

            "class_name": decision["class_name"],

            "alert": decision["alert"],

            "reason": decision["reason"],

            "bounding_box": obj["bounding_box"],

            "rasid": obj["rasid"],

            "general": obj["general"],

            "iou": obj["iou"],
        }

        final_objects.append(final_object)

        print(
            "RASID:", rasid.get("class_name"),
            "CNN:", cnn.get("class_name"),
            "COCO:", general.get("general_class"),
            "Verifier:", rasid.get("verification_status"),
            "Decision:", decision["status"],
            "Reason:", decision["reason"],
            flush=True
        )

        box = obj["bounding_box"]

        x1 = int(box["x1"])
        y1 = int(box["y1"])
        x2 = int(box["x2"])
        y2 = int(box["y2"])

        if decision["status"] == "known":

            color = (0, 200, 0)

            label = (
                decision["class_name"].upper()
            )

        elif decision["status"] == "unknown":

            color = (0, 0, 255)

            label = "UNKNOWN"

        else:

            color = (0, 165, 255)

            label = "UNCERTAIN"

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        cv2.putText(
            annotated_image,
            label,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    decision_summary = {

        "known": sum(
            obj["status"] == "known"
            for obj in final_objects
        ),

        "unknown": sum(
            obj["status"] == "unknown"
            for obj in final_objects
        ),

        "uncertain": sum(
            obj["status"] == "uncertain"
            for obj in final_objects
        ),

        "alert_required": any(
            obj["alert"]
            for obj in final_objects
        ),

        "total_objects": len(final_objects),
    }

    # Count verification outcomes

    verification_summary = {
        "accepted": sum(
            item["verification_status"] == "accepted"
            for item in detections
        ),
        "rejected": sum(
            item["verification_status"] == "rejected"
            for item in detections
        ),
        "unavailable": sum(
            item["verification_status"]
            not in ("accepted", "rejected")
            for item in detections
        ),
    }       

    # Encode annotated result

    success, encoded_image = cv2.imencode(
        ".jpg",
        annotated_image,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not success:

        raise HTTPException(
            status_code=500,
            detail="Unable to encode detection result.",
        )

    image_base64 = base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")

    processing_ms = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    # Build API response

    return {
        "analysis_id": str(uuid4()),
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": (
            "candidates_detected"
            if detections
            else "no_candidates"
        ),
        "model": "YOLOv8n",
        "filename": file.filename,
        "image_width": width,
        "image_height": height,
        "object_count": len(detections),
        "detections": detections,
        "inference_time_ms": (
            round(float(inference_ms), 2)
            if inference_ms is not None
            else None
        ),
        "processing_time_ms": processing_ms,
        "annotated_image": (
            f"data:image/jpeg;base64,{image_base64}"
        ),
        "automatic_fusion": False,
        "verification_enabled": verifier_is_loaded(),
        "verification_summary": verification_summary,
        "general_detection_enabled": general_detector_is_loaded(),
        "final_objects": final_objects,
        "decision_summary": decision_summary,
        "alert_required": decision_summary["alert_required"],
    }



from fastapi.staticfiles import StaticFiles

app.mount(
    "/",
    StaticFiles(
        directory=str(PROJECT_ROOT / "06_Web_Application" / "frontend" / "dist"),
        html=True
    ),
    name="frontend"
)

