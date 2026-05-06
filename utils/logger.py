import csv
import os
from datetime import datetime
from typing import Optional

import cv2

DETECTIONS_DIR = "detections"
LOG_FILE = "logs.csv"


def _ensure_paths() -> None:
    os.makedirs(DETECTIONS_DIR, exist_ok=True)


def save_detection_image(face_img, name: str) -> Optional[str]:
    """
    Save detected face crop and return saved image path.
    """
    if face_img is None or face_img.size == 0:
        return None

    _ensure_paths()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_name = (name or "unknown").replace(" ", "_")
    filename = f"{timestamp}_{safe_name}.jpg"
    path = os.path.join(DETECTIONS_DIR, filename)
    cv2.imwrite(path, face_img)
    return path


def append_log(name: str, label: str, confidence: float, image_path: str) -> None:
    """
    Append one detection entry to logs.csv (without overwrite).
    """
    file_exists = os.path.exists(LOG_FILE)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = [timestamp, name, label, f"{confidence:.2f}", image_path or ""]

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "name", "label", "confidence", "image_path"])
        writer.writerow(row)
