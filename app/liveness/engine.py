from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Iterable, List, Optional

import cv2
import mediapipe as mp
import numpy as np

from app.session import SessionState


LEFT_EYE_INDEXES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDEXES = [362, 385, 387, 263, 373, 380]
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
NOSE_TIP = 1


@dataclass
class EngineResult:
    status: str
    message: str
    confidence: float
    ear: Optional[float] = None


class BlinkDetector:
    def __init__(self, ear_threshold: float = 0.21, min_closed_frames: int = 2) -> None:
        self.ear_threshold = ear_threshold
        self.min_closed_frames = min_closed_frames
        self.closed_frames = 0
        self.blinked = False

    def update(self, ear: float) -> bool:
        if ear < self.ear_threshold:
            self.closed_frames += 1
        else:
            if self.closed_frames >= self.min_closed_frames:
                self.blinked = True
            self.closed_frames = 0
        return self.blinked


class DirectionDetector:
    def __init__(self, min_frames: int = 3) -> None:
        self.min_frames = min_frames
        self.hit_frames = 0

    def update(self, hit: bool) -> bool:
        if hit:
            self.hit_frames += 1
        else:
            self.hit_frames = 0
        return self.hit_frames >= self.min_frames


class LivenessEngine:
    def __init__(self) -> None:
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._lock = Lock()

    def process(self, session: SessionState, frame_bgr: np.ndarray) -> EngineResult:
        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with self._lock:
            results = self._face_mesh.process(image_rgb)
        if not results.multi_face_landmarks:
            return EngineResult(
                status="IN_PROGRESS",
                message="No face detected",
                confidence=0.0,
            )

        landmarks = results.multi_face_landmarks[0].landmark
        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE_INDEXES)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE_INDEXES)
        ear = (left_ear + right_ear) / 2.0

        challenge = session.challenge
        if challenge == "blink":
            detector = self._get_blink_detector(session)
            blinked = detector.update(ear)

            if blinked:
                return EngineResult(
                    status="PASSED",
                    message="Blink detected",
                    confidence=0.9,
                    ear=ear,
                )

            return EngineResult(
                status="IN_PROGRESS",
                message="Waiting for blink",
                confidence=0.2,
                ear=ear,
            )

        yaw, pitch = estimate_head_direction(landmarks)
        direction_detector = self._get_direction_detector(session)

        if challenge == "turn_left":
            hit = yaw < -0.15
            if direction_detector.update(hit):
                return EngineResult(
                    status="PASSED",
                    message="Head turn left detected",
                    confidence=min(abs(yaw) / 0.3, 1.0),
                    ear=ear,
                )
            return EngineResult(
                status="IN_PROGRESS",
                message="Turn head left",
                confidence=min(abs(yaw) / 0.3, 1.0),
                ear=ear,
            )

        if challenge == "turn_right":
            hit = yaw > 0.15
            if direction_detector.update(hit):
                return EngineResult(
                    status="PASSED",
                    message="Head turn right detected",
                    confidence=min(abs(yaw) / 0.3, 1.0),
                    ear=ear,
                )
            return EngineResult(
                status="IN_PROGRESS",
                message="Turn head right",
                confidence=min(abs(yaw) / 0.3, 1.0),
                ear=ear,
            )

        if challenge == "look_up":
            hit = pitch < -0.08
            if direction_detector.update(hit):
                return EngineResult(
                    status="PASSED",
                    message="Look up detected",
                    confidence=min(abs(pitch) / 0.2, 1.0),
                    ear=ear,
                )
            return EngineResult(
                status="IN_PROGRESS",
                message="Look up",
                confidence=min(abs(pitch) / 0.2, 1.0),
                ear=ear,
            )

        if challenge == "look_down":
            hit = pitch > 0.12
            if direction_detector.update(hit):
                return EngineResult(
                    status="PASSED",
                    message="Look down detected",
                    confidence=min(abs(pitch) / 0.25, 1.0),
                    ear=ear,
                )
            return EngineResult(
                status="IN_PROGRESS",
                message="Look down",
                confidence=min(abs(pitch) / 0.25, 1.0),
                ear=ear,
            )

        return EngineResult(
            status="FAILED",
            message=f"Unsupported challenge: {challenge}",
            confidence=0.0,
            ear=ear,
        )

    def _get_blink_detector(self, session: SessionState) -> BlinkDetector:
        detector = session.engine_state.get("blink_detector")
        if isinstance(detector, BlinkDetector):
            return detector
        detector = BlinkDetector()
        session.engine_state["blink_detector"] = detector
        return detector

    def _get_direction_detector(self, session: SessionState) -> DirectionDetector:
        detector = session.engine_state.get("direction_detector")
        if isinstance(detector, DirectionDetector):
            return detector
        detector = DirectionDetector()
        session.engine_state["direction_detector"] = detector
        return detector


def estimate_head_direction(landmarks: Iterable) -> tuple[float, float]:
    left_eye = landmarks[LEFT_EYE_OUTER]
    right_eye = landmarks[RIGHT_EYE_OUTER]
    nose = landmarks[NOSE_TIP]

    eye_mid_x = (left_eye.x + right_eye.x) / 2.0
    eye_mid_y = (left_eye.y + right_eye.y) / 2.0
    eye_dist = float(np.hypot(left_eye.x - right_eye.x, left_eye.y - right_eye.y))
    if eye_dist == 0:
        return 0.0, 0.0

    yaw = (nose.x - eye_mid_x) / eye_dist
    pitch = (nose.y - eye_mid_y) / eye_dist
    return yaw, pitch


def eye_aspect_ratio(landmarks: Iterable, indices: List[int]) -> float:
    points = [landmarks[i] for i in indices]
    p1, p2, p3, p4, p5, p6 = points

    def dist(a, b) -> float:
        return float(np.hypot(a.x - b.x, a.y - b.y))

    vertical_1 = dist(p2, p6)
    vertical_2 = dist(p3, p5)
    horizontal = dist(p1, p4)

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)
