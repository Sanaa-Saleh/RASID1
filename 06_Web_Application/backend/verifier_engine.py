
from pathlib import Path
from threading import Lock
from time import perf_counter
from io import BytesIO

import cv2
import joblib
import numpy as np

from PIL import Image, ImageOps
from skimage.feature import hog

from cnn_engine import crop_object


# ==========================================
# 1. Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VERIFIER_PATH = (
    PROJECT_ROOT
    / "04_Models"
    / "object_verifier.joblib"
)

IMAGE_SIZE = (128, 128)

verifier_model = None

verifier_lock = Lock()


# ==========================================
# 2. Load Existing Trained Model
# ==========================================

def load_verifier():

    global verifier_model

    if not VERIFIER_PATH.is_file():

        raise RuntimeError(
            f"Verifier model not found: {VERIFIER_PATH}"
        )

    with verifier_lock:

        loaded_model = joblib.load(
            VERIFIER_PATH
        )

        classes = {
            int(value)
            for value in loaded_model.classes_
        }

        if classes != {0, 1}:

            raise RuntimeError(
                "Unexpected verifier classes."
            )

        feature_count = getattr(
            loaded_model,
            "n_features_in_",
            None,
        )

        if (
            feature_count is not None
            and feature_count != 1764
        ):

            raise RuntimeError(
                f"Unexpected feature count: {feature_count}"
            )

        verifier_model = loaded_model

    print("RASID Object Verifier loaded successfully.")


# ==========================================
# 3. Model Status
# ==========================================

def verifier_is_loaded():

    return verifier_model is not None


# ==========================================
# 4. Original HOG Preprocessing
# ==========================================

def preprocess_verifier_crop(crop):

    success, encoded = cv2.imencode(
        ".jpg",
        crop,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not success:

        raise RuntimeError(
            "Unable to encode object crop."
        )

    with Image.open(
        BytesIO(encoded.tobytes())
    ) as source:

        image = source.convert("L")

        image = ImageOps.pad(
            image,
            IMAGE_SIZE,
            method=Image.Resampling.BILINEAR,
            color=0,
            centering=(0.5, 0.5),
        )

    image_array = (
        np.asarray(
            image,
            dtype=np.float32,
        ) / 255.0
    )

    features = hog(
        image_array,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True,
    )

    features = np.asarray(
        features,
        dtype=np.float32,
    ).reshape(1, -1)

    if features.shape != (1, 1764):

        raise RuntimeError(
            "Invalid verifier feature shape."
        )

    if not np.all(np.isfinite(features)):

        raise RuntimeError(
            "Invalid HOG feature values."
        )

    return features


# ==========================================
# 5. Object Verification
# ==========================================

def verify_object(image, bounding_box):

    if verifier_model is None:

        raise RuntimeError(
            "Object Verifier is not loaded."
        )

    start_time = perf_counter()

    crop = crop_object(
        image,
        bounding_box,
    )

    if (
        crop is None
        or crop.shape[0] < 16
        or crop.shape[1] < 16
    ):

        return {
            "status": "invalid_crop",
            "accepted": None,
            "decision_score": None,
            "processing_time_ms": None,
        }

    features = preprocess_verifier_crop(
        crop
    )

    with verifier_lock:

        prediction = int(
            verifier_model.predict(features)[0]
        )

        decision_score = None

        if hasattr(
            verifier_model,
            "decision_function",
        ):

            scores = np.asarray(
                verifier_model.decision_function(
                    features
                )
            ).reshape(-1)

            if (
                scores.size == 1
                and np.isfinite(scores[0])
            ):

                decision_score = round(
                    float(scores[0]),
                    6,
                )

    if prediction not in (0, 1):

        raise RuntimeError(
            "Unexpected verifier prediction."
        )

    accepted = prediction == 1

    processing_time_ms = round(
        (perf_counter() - start_time) * 1000,
        2,
    )

    return {
        "status": (
            "accepted"
            if accepted
            else "rejected"
        ),
        "accepted": accepted,
        "decision_score": decision_score,
        "processing_time_ms": processing_time_ms,
    }
