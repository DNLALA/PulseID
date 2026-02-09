from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Dict, List, Optional
from uuid import uuid4


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class SessionState:
    session_id: str
    verification_type: str
    challenge: Optional[str]
    challenge_sequence: List[str]
    challenge_index: int
    status: str
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    result: Optional[str] = None
    confidence: Optional[float] = None
    message: Optional[str] = None
    frames_processed: int = 0
    last_frame_ts: Optional[int] = None
    engine_state: Dict[str, object] = field(default_factory=dict)
    last_progress_message: Optional[str] = None
    id_status: Optional[str] = None
    id_fields: List[Dict[str, object]] = field(default_factory=list)
    id_raw_text: List[str] = field(default_factory=list)
    id_front_url: Optional[str] = None
    id_back_url: Optional[str] = None
    id_face_url: Optional[str] = None
    live_face_url: Optional[str] = None


class SessionManager:
    def __init__(self, ttl_seconds: int = 120) -> None:
        self._ttl_seconds = ttl_seconds
        self._lock = Lock()
        self._sessions: Dict[str, SessionState] = {}

    def create(self, verification_type: str, challenge_sequence: List[str]) -> SessionState:
        session_id = str(uuid4())
        now = utcnow()
        expires_at = now + timedelta(seconds=self._ttl_seconds)
        challenge = challenge_sequence[0] if challenge_sequence else None
        state = SessionState(
            session_id=session_id,
            verification_type=verification_type,
            challenge=challenge,
            challenge_sequence=challenge_sequence,
            challenge_index=0 if challenge_sequence else -1,
            status="PENDING",
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
            id_status="PENDING" if verification_type in {"id", "both"} else None,
        )
        with self._lock:
            self._sessions[session_id] = state
        return state

    def get(self, session_id: str) -> Optional[SessionState]:
        self.cleanup()
        with self._lock:
            return self._sessions.get(session_id)

    def update(self, state: SessionState) -> None:
        state.updated_at = utcnow()
        with self._lock:
            self._sessions[state.session_id] = state

    def cleanup(self) -> None:
        now = utcnow()
        with self._lock:
            expired = [
                session_id
                for session_id, state in self._sessions.items()
                if state.expires_at <= now
            ]
            for session_id in expired:
                del self._sessions[session_id]
