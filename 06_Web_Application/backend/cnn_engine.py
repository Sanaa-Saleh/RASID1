
from pathlib import Path
from threading import Lock
from time import perf_counter
from io import BytesIO
import hashlib
import math

import cv2
import numpy as np
import tensorflow as tf

from PIL import Image


# ==========================================
# 1. CNN Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CNN_PATH = (
    PROJECT_ROOT
    / "04_Models"
    / "cnn_best.keras"
)

EXPECTED_SHA256 = (
    "d76afb0eb808de48f93aa8133fb7adc01b"
    "188ce69e84cbc11483bd3d37543e99"
)

CLASS_NAMES = [
    "airplane",
    "bird",
    "drone",
    "helicopter",
]

IMAGE_SIZE = (128, 128)

cnn_model = None

cnn_lock = Lock()


# ==========================================
# 2. Load Existing CNN Model
# ==========================================

def load_cnn():

    global cnn_model

    if not CNN_PATH.is_file():

        raise RuntimeError(
            f"CNN model not found: {CNN_PATH}"
        )

    actual_hash = hashlib.sha256(
        CNN_PATH.read_bytes()
    ).hexdigest()

    if actual_hash != EXPECTED_SHA256:

        raise RuntimeError(
            "CNN model integrity check failed."
        )

    with cnn_lock:

        with tf.device("/CPU:0"):

            loaded_model = tf.keras.models.load_model(
                str(CNN_PATH),
                compile=False,
            )

            if tuple(loaded_model.input_shape[1:]) != (
                128, 128, 3
            ):

                raise RuntimeError(
                    "Unexpected CNN input shape."
                )

            if loaded_model.output_shape[-1] != 4:

                raise RuntimeError(
                    "Unexpected CNN output shape."
                )

            cnn_model = loaded_model

    print("RASID CNN model loaded successfully.")


# ==========================================
# 3. CNN Status
# ==========================================

def cnn_is_loaded():

    return cnn_model is not None


# ==========================================
# 4. Extract Object Crop
# ==========================================

def crop_object(image, bounding_box):

    height, width = image.shape[:2]

    x1 = max(
        0,
        min(width, math.floor(bounding_box["x1"]))
    )

    y1 = max(
        0,
        min(height, math.floor(bounding_box["y1"]))
    )

    x2 = max(
        0,
        min(width, math.ceil(bounding_box["x2"]))
    )

    y2 = max(
        0,
        min(height, math.ceil(bounding_box["y2"]))
    )

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop


# ==========================================
# 5. Original CNN Preprocessing
# ==========================================

def preprocess_crop(crop):

    # OpenCV BGR -> RGB

    rgb_image = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB,
    )

    # Match previously verified crop encoding

    buffer = BytesIO()

    Image.fromarray(rgb_image).save(
        buffer,
        format="JPEG",
        quality=95,
        subsampling=0,
    )

    image = tf.io.decode_jpeg(
        buffer.getvalue(),
        channels=3,
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method="bilinear",
        antialias=True,
    )

    image = tf.clip_by_value(
        image,
        0,
        255,
    )

    image = tf.cast(
        tf.round(image),
        tf.uint8,
    )

    image = tf.expand_dims(
        image,
        axis=0,
    )

    # Do NOT divide by 255.
    # CNN already contains internal rescaling.

    return image


# ==========================================
# 6. Independent Classification
# ==========================================

def classify_object(image, bounding_box):

    if cnn_model is None:

        raise RuntimeError(
            "CNN is not loaded."
        )

    start_time = perf_counter()

    crop = crop_object(
        image,
        bounding_box,
    )

    if crop is None:

        return {
            "status": "invalid_crop",
            "class_name": None,
            "confidence": None,
            "probabilities": None,
            "processing_time_ms": None,
        }

    with cnn_lock:

        with tf.device("/CPU:0"):

            prepared_image = preprocess_crop(crop)

            prediction = cnn_model(
                prepared_image,
                training=False,
            )

            probabilities = np.asarray(
                prediction.numpy()[0],
                dtype=np.float64,
            )

    if (
        probabilities.shape != (4,)
        or not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.isclose(
            probabilities.sum(),
            1.0,
            atol=0.001,
        )
    ):

        raise RuntimeError(
            "Invalid CNN probability output."
        )

    class_id = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[class_id]
    )

    processing_time_ms = (
        perf_counter() - start_time
    ) * 1000

    return {
        "status": "completed",
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "confidence": round(confidence, 6),
        "probabilities": {
            name: round(
                float(probabilities[index]),
                6,
            )
            for index, name in enumerate(CLASS_NAMES)
        },
        "processing_time_ms": round(
            processing_time_ms,
            2,
        ),
    }

