
from pathlib import Path
from threading import Lock
from time import perf_counter

from ultralytics import YOLO


# ==========================================
# 1. Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"

DEVICE = "cpu"

CONFIDENCE = 0.25

general_model = None

general_lock = Lock()


# ==========================================
# 2. Load General Detection Model
# ==========================================

def load_general_detector():

    global general_model

    if general_model is not None:
        return

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"General model not found: {MODEL_PATH}"
        )

    general_model = YOLO(str(MODEL_PATH))

    if len(general_model.names) != 80:

        general_model = None

        raise RuntimeError(
            "Unexpected general detector classes."
        )

    print("General detector loaded successfully.")


def general_detector_is_loaded():

    return general_model is not None


# ==========================================
# 3. Detect General Objects
# ==========================================

def detect_general_objects(image):

    if general_model is None:

        raise RuntimeError(
            "General detector is not loaded."
        )

    start_time = perf_counter()

    with general_lock:

        results = general_model.predict(

            source=image,

            conf=CONFIDENCE,

            iou=0.50,

            imgsz=640,

            max_det=100,

            device=DEVICE,

            verbose=False,

            save=False,
        )

    result = results[0]

    detections = []

    if result.boxes is not None:

        for index, box in enumerate(result.boxes):

            class_id = int(box.cls.item())

            confidence = float(box.conf.item())

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().tolist()
            )

            detections.append({

                "object_id": index + 1,

                "source": "general_detector",

                "general_class": result.names[class_id],

                "confidence": round(confidence, 4),

                "bounding_box": {

                    "x1": round(x1, 2),

                    "y1": round(y1, 2),

                    "x2": round(x2, 2),

                    "y2": round(y2, 2),
                },
            })

    return {

        "object_count": len(detections),

        "detections": detections,

        "processing_time_ms": round(
            (perf_counter() - start_time) * 1000,
            2,
        ),
    }


# ==========================================
# 4. Independent Loading Test
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("RASID GENERAL DETECTOR TEST")
    print("=" * 50)

    load_general_detector()

    assert general_detector_is_loaded()

    print("Model path:", MODEL_PATH)

    print("Number of classes:", len(general_model.names))

    print("Device:", DEVICE)

    print("\nGENERAL DETECTOR READY")
