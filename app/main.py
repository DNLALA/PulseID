from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.id_verification import IdField as IdFieldData
from app.id_verification import IdVerificationEngine
from app.liveness.engine import LivenessEngine
from app.session import SessionManager
from app.vision.face_cropper import FaceCropper

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "data"
SESSION_DATA_DIR = DATA_DIR / "sessions"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SESSION_DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Realtime Face Liveness Verification")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/data", StaticFiles(directory=DATA_DIR), name="data")

session_manager = SessionManager(ttl_seconds=120)
engine = LivenessEngine()
face_cropper = FaceCropper()
id_engine = IdVerificationEngine()


class SessionCreateRequest(BaseModel):
    verification_type: str = "liveness"


class IdFieldModel(BaseModel):
    label: str
    value: str
    confidence: Optional[float]
    source: str


class SessionCreateResponse(BaseModel):
    session_id: str
    verification_type: str
    websocket_url: Optional[str]
    challenge: Optional[str]
    challenge_sequence: list[str]
    challenge_index: int
    expires_at: str


class SessionStatusResponse(BaseModel):
    session_id: str
    status: str
    verification_type: str
    challenge: Optional[str]
    challenge_sequence: list[str]
    challenge_index: int
    confidence: Optional[float]
    message: Optional[str]
    frames_processed: int
    last_frame_ts: Optional[int]
    updated_at: str
    id_status: Optional[str]
    id_fields: list[IdFieldModel]
    id_raw_text: list[str]
    id_front_url: Optional[str]
    id_back_url: Optional[str]
    id_face_url: Optional[str]
    live_face_url: Optional[str]


class IdVerificationRequest(BaseModel):
    front_image: Optional[str] = None
    back_image: Optional[str] = None


class IdVerificationResponse(BaseModel):
    session_id: str
    status: str
    fields: list[IdFieldModel]
    raw_text: list[str]
    id_front_url: Optional[str]
    id_back_url: Optional[str]
    id_face_url: Optional[str]


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/liveness/session", response_model=SessionCreateResponse)
async def create_session(request: Request) -> SessionCreateResponse:
    return await create_verification_session(request, None)


@app.post("/api/verification/session", response_model=SessionCreateResponse)
async def create_verification_session(
    request: Request, payload: Optional[SessionCreateRequest] = Body(None)
) -> SessionCreateResponse:
    verification_type = (payload.verification_type if payload else "liveness").lower()
    if verification_type not in {"liveness", "id", "both"}:
        raise HTTPException(status_code=400, detail="Invalid verification_type")

    challenge_sequence = (
        build_challenge_sequence() if verification_type in {"liveness", "both"} else []
    )
    session = session_manager.create(
        verification_type=verification_type, challenge_sequence=challenge_sequence
    )
    scheme = "wss" if request.url.scheme == "https" else "ws"
    host = request.headers.get("host", "localhost:8000")
    websocket_url = (
        f"{scheme}://{host}/ws/liveness/{session.session_id}"
        if verification_type in {"liveness", "both"}
        else None
    )

    return SessionCreateResponse(
        session_id=session.session_id,
        verification_type=session.verification_type,
        websocket_url=websocket_url,
        challenge=session.challenge,
        challenge_sequence=session.challenge_sequence,
        challenge_index=session.challenge_index,
        expires_at=session.expires_at.isoformat(),
    )


@app.get("/api/liveness/session/{session_id}", response_model=SessionStatusResponse)
async def get_session(session_id: str) -> SessionStatusResponse:
    return await get_verification_session(session_id)


@app.get("/api/verification/session/{session_id}", response_model=SessionStatusResponse)
async def get_verification_session(session_id: str) -> SessionStatusResponse:
    session = session_manager.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    id_fields = [
        IdFieldModel(**field) if isinstance(field, dict) else field
        for field in session.id_fields
    ]

    return SessionStatusResponse(
        session_id=session.session_id,
        status=session.status,
        verification_type=session.verification_type,
        challenge=session.challenge,
        challenge_sequence=session.challenge_sequence,
        challenge_index=session.challenge_index,
        confidence=session.confidence,
        message=session.message,
        frames_processed=session.frames_processed,
        last_frame_ts=session.last_frame_ts,
        updated_at=session.updated_at.isoformat(),
        id_status=session.id_status,
        id_fields=id_fields,
        id_raw_text=session.id_raw_text,
        id_front_url=session.id_front_url,
        id_back_url=session.id_back_url,
        id_face_url=session.id_face_url,
        live_face_url=session.live_face_url,
    )


@app.post(
    "/api/verification/session/{session_id}/id", response_model=IdVerificationResponse
)
async def verify_id(session_id: str, payload: IdVerificationRequest) -> IdVerificationResponse:
    session = session_manager.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if not payload.front_image and not payload.back_image:
        raise HTTPException(status_code=400, detail="Missing front or back image")

    session_dir = SESSION_DATA_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    fields: list[IdFieldData] = []
    raw_text: list[str] = []

    if payload.front_image:
        front_frame = decode_image(payload.front_image)
        if front_frame is None:
            raise HTTPException(status_code=400, detail="Invalid front image")
        front_path = session_dir / "id_front.jpg"
        cv2.imwrite(str(front_path), front_frame)
        session.id_front_url = f"/data/sessions/{session_id}/id_front.jpg"

        ocr_lines = id_engine.read_text(front_frame)
        front_fields, front_raw = id_engine.extract_fields(ocr_lines)
        fields.extend(front_fields)
        raw_text.extend(front_raw)

        face_result = face_cropper.detect_and_crop(front_frame)
        if face_result:
            face_crop, _score = face_result
            face_path = session_dir / "id_face.jpg"
            cv2.imwrite(str(face_path), face_crop)
            session.id_face_url = f"/data/sessions/{session_id}/id_face.jpg"

    if payload.back_image:
        back_frame = decode_image(payload.back_image)
        if back_frame is None:
            raise HTTPException(status_code=400, detail="Invalid back image")
        back_path = session_dir / "id_back.jpg"
        cv2.imwrite(str(back_path), back_frame)
        session.id_back_url = f"/data/sessions/{session_id}/id_back.jpg"

        ocr_lines = id_engine.read_text(back_frame)
        back_fields, back_raw = id_engine.extract_fields(ocr_lines)
        fields.extend(back_fields)
        raw_text.extend(back_raw)

    session.id_fields = [field.__dict__ for field in fields]
    session.id_raw_text = raw_text
    session.id_status = "COMPLETED"
    if session.verification_type == "id":
        session.status = "PASSED"
    if session.verification_type == "both" and session.status == "LIVENESS_PASSED":
        session.status = "PASSED"

    session_manager.update(session)

    return IdVerificationResponse(
        session_id=session.session_id,
        status=session.id_status or "COMPLETED",
        fields=[IdFieldModel(**field.__dict__) for field in fields],
        raw_text=raw_text,
        id_front_url=session.id_front_url,
        id_back_url=session.id_back_url,
        id_face_url=session.id_face_url,
    )


@app.websocket("/ws/liveness/{session_id}")
async def liveness_ws(websocket: WebSocket, session_id: str) -> None:
    session = session_manager.get(session_id)
    if not session:
        await websocket.accept()
        await websocket.send_json({"type": "error", "message": "Invalid session"})
        await websocket.close(code=1008)
        return

    if session.verification_type not in {"liveness", "both"}:
        await websocket.accept()
        await websocket.send_json({"type": "error", "message": "Liveness not enabled"})
        await websocket.close(code=1008)
        return

    await websocket.accept()
    session.status = "IN_PROGRESS"
    session_manager.update(session)

    try:
        while True:
            message = await websocket.receive_text()
            payload = json.loads(message)
            frame_data = payload.get("frame")
            if not frame_data:
                await websocket.send_json(
                    {"type": "error", "message": "Missing frame"}
                )
                continue

            timestamp = payload.get("timestamp")
            frame_bytes = decode_base64_image(frame_data)
            if frame_bytes is None:
                await websocket.send_json(
                    {"type": "error", "message": "Invalid base64 frame"}
                )
                continue

            frame = cv2.imdecode(
                np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if frame is None:
                await websocket.send_json(
                    {"type": "error", "message": "Failed to decode frame"}
                )
                continue

            session.frames_processed += 1
            session.last_frame_ts = timestamp

            if session.live_face_url is None:
                face_result = face_cropper.detect_and_crop(frame)
                if face_result:
                    face_crop, score = face_result
                    best_score = session.engine_state.get("live_face_score", 0.0)
                    if score >= best_score:
                        session_dir = SESSION_DATA_DIR / session_id
                        session_dir.mkdir(parents=True, exist_ok=True)
                        face_path = session_dir / "live_face.jpg"
                        cv2.imwrite(str(face_path), face_crop)
                        session.live_face_url = (
                            f"/data/sessions/{session_id}/live_face.jpg"
                        )
                        session.engine_state["live_face_score"] = score

            result = engine.process(session, frame)
            session.message = result.message
            session.confidence = result.confidence
            session.updated_at = datetime.now(timezone.utc)
            session_manager.update(session)

            if result.status == "PASSED":
                if session.challenge_index < len(session.challenge_sequence) - 1:
                    session.challenge_index += 1
                    session.challenge = session.challenge_sequence[session.challenge_index]
                    reset_challenge_state(session)
                    session_manager.update(session)
                    await websocket.send_json(
                        {
                            "type": "challenge",
                            "challenge": session.challenge,
                            "challenge_index": session.challenge_index,
                            "challenge_sequence": session.challenge_sequence,
                            "message": "Next challenge",
                        }
                    )
                    continue

                if session.verification_type == "both" and session.id_status != "COMPLETED":
                    session.status = "LIVENESS_PASSED"
                    final_status = "LIVENESS_PASSED"
                else:
                    session.status = "PASSED"
                    final_status = "PASSED"

                session.result = "PASSED"
                session_manager.update(session)
                await websocket.send_json(
                    {
                        "type": "result",
                        "status": final_status,
                        "confidence": result.confidence,
                        "message": result.message,
                        "ear": result.ear,
                    }
                )
                await websocket.close()
                break

            await websocket.send_json(
                {
                    "type": "progress",
                    "message": result.message,
                    "confidence": result.confidence,
                    "ear": result.ear,
                }
            )
    except WebSocketDisconnect:
        session.status = "DISCONNECTED"
        session_manager.update(session)


def decode_base64_image(frame_data: str) -> Optional[bytes]:
    if "," in frame_data:
        frame_data = frame_data.split(",", 1)[1]
    try:
        return base64.b64decode(frame_data)
    except (ValueError, TypeError):
        return None


def decode_image(frame_data: str) -> Optional[np.ndarray]:
    frame_bytes = decode_base64_image(frame_data)
    if frame_bytes is None:
        return None
    frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    return frame


def build_challenge_sequence() -> list[str]:
    challenges = ["blink", "turn_left", "turn_right", "look_up", "look_down"]
    return challenges


def reset_challenge_state(session) -> None:
    session.engine_state.pop("blink_detector", None)
    session.engine_state.pop("direction_detector", None)
