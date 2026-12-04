
import os
import tempfile
import fcntl
from pathlib import Path
from typing import List

import cv2
import numpy as np

from app.config import (
    OUTPUT_DB_PATH,
    YUNET_MODEL,
    SFACE_MODEL,
    DETECTOR_SCORE_THRESHOLD,
    MIN_FACE_SIZE,
)


def build_models():
    if not YUNET_MODEL.is_file():
        raise FileNotFoundError(f"YuNet model not found: {YUNET_MODEL}")

    if not SFACE_MODEL.is_file():
        raise FileNotFoundError(f"SFace model not found: {SFACE_MODEL}")

    yunet = cv2.FaceDetectorYN.create(
        str(YUNET_MODEL),
        "",
        (320, 320),
        score_threshold=DETECTOR_SCORE_THRESHOLD,
        nms_threshold=0.3,
        top_k=5000,
    )

    sface = cv2.FaceRecognizerSF.create(str(SFACE_MODEL), "")

    return yunet, sface


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)

    if norm == 0:
        return vec

    return vec / norm


def get_embedding_from_bytes(yunet, sface, image_bytes: bytes):
    """
    Same YuNet + SFace embedding algorithm as the original script.
    Accepts uploaded image bytes instead of a local image path.
    """

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if img is None:
        return None

    h, w = img.shape[:2]

    yunet.setInputSize((w, h))
    _, faces = yunet.detect(img)

    if faces is None or len(faces) == 0:
        return None

    # Select the largest detected face.
    def area(face):
        return face[2] * face[3]

    faces_sorted = sorted(faces, key=area, reverse=True)
    face = faces_sorted[0]

    bw, bh = face[2], face[3]

    if min(bw, bh) < MIN_FACE_SIZE:
        return None

    aligned = sface.alignCrop(img, face)
    embedding = sface.feature(aligned)

    return l2_normalize(embedding.flatten())


def generate_person_embedding(
    yunet,
    sface,
    image_bytes_list: List[bytes],
):
    """
    Generate one representative embedding from multiple photos.
    """

    embeddings = []

    for image_bytes in image_bytes_list:
        embedding = get_embedding_from_bytes(
            yunet,
            sface,
            image_bytes,
        )

        if embedding is not None:
            embeddings.append(embedding)

    if not embeddings:
        raise ValueError("No usable face embeddings were generated.")

    # Preserve original averaging algorithm.
    avg_embedding = l2_normalize(
        np.mean(embeddings, axis=0)
    )

    return avg_embedding.astype(np.float32), len(embeddings)


def update_embeddings_database(
    employee_code: str,
    embedding: np.ndarray,
    replace_existing: bool = False,
):
    """
    Safely add or replace one employee embedding.

    Existing employee embeddings are preserved.
    The original NPZ format and employee keys are maintained.
    """

    output_path = Path(OUTPUT_DB_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lock_path = output_path.with_suffix(
        output_path.suffix + ".lock"
    )

    with open(lock_path, "a+b") as lock_file:

        # Protect against concurrent registration processes.
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

        try:
            database = {}

            if output_path.exists():
                with np.load(output_path, allow_pickle=False) as data:
                    database = {
                        key: data[key].copy()
                        for key in data.files
                    }

            if employee_code in database and not replace_existing:
                raise ValueError(
                    f"Employee '{employee_code}' is already registered."
                )

            database[employee_code] = np.asarray(
                embedding,
                dtype=np.float32,
            )

            # Create temporary file in the same directory.
            # os.replace is atomic on the same filesystem.
            fd, temp_path = tempfile.mkstemp(
                prefix=".embeddings_",
                suffix=".npz",
                dir=str(output_path.parent),
            )

            try:
                with os.fdopen(fd, "wb") as temp_file:
                    np.savez(temp_file, **database)
                    temp_file.flush()
                    os.fsync(temp_file.fileno())

                os.replace(temp_path, output_path)

            except Exception:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                raise

            return {
                "employee_code": employee_code,
                "total_registered": len(database),
                "database_path": str(output_path),
            }

        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def register_employee(
    employee_code: str,
    image_bytes_list: List[bytes],
    replace_existing: bool = False,
):
    """
    Complete registration operation.
    """

    yunet, sface = build_models()

    embedding, processed_count = generate_person_embedding(
        yunet,
        sface,
        image_bytes_list,
    )

    result = update_embeddings_database(
        employee_code=employee_code,
        embedding=embedding,
        replace_existing=replace_existing,
    )

    result["images_received"] = len(image_bytes_list)
    result["images_processed"] = processed_count

    return result
