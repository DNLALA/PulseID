from __future__ import annotations

from threading import Lock
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


class FaceCropper:
    def __init__(self, min_confidence: float = 0.5) -> None:
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_confidence,
        )
        self._lock = Lock()

    def detect_and_crop(self, frame_bgr: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with self._lock:
            results = self._detector.process(image_rgb)

        if not results.detections:
            return None

        best = max(
            results.detections,
            key=lambda detection: float(detection.score[0]) if detection.score else 0.0,
        )
        score = float(best.score[0]) if best.score else 0.0
        bbox = best.location_data.relative_bounding_box
        height, width = frame_bgr.shape[:2]

        x1 = max(int(bbox.xmin * width), 0)
        y1 = max(int(bbox.ymin * height), 0)
        x2 = min(int((bbox.xmin + bbox.width) * width), width)
        y2 = min(int((bbox.ymin + bbox.height) * height), height)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame_bgr[y1:y2, x1:x2].copy()
        return crop, score
