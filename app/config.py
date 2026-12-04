
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Local development defaults; production paths supplied through environment.
KNOWN_FACES_DIR = Path(
    os.getenv("KNOWN_FACES_DIR", BASE_DIR / "known_faces")
)

OUTPUT_DB_PATH = Path(
    os.getenv("OUTPUT_DB_PATH", BASE_DIR / "storage" / "embeddings.npz")
)

YUNET_MODEL = Path(
    os.getenv(
        "YUNET_MODEL",
        BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
    )
)

SFACE_MODEL = Path(
    os.getenv(
        "SFACE_MODEL",
        BASE_DIR / "models" / "face_recognition_sface_2021dec.onnx"
    )
)

DETECTOR_SCORE_THRESHOLD = float(
    os.getenv("DETECTOR_SCORE_THRESHOLD", "0.8")
)

MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "60"))

MAX_EMPLOYEES_PER_BATCH = 25

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
