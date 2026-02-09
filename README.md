# PulseID — Realtime Liveness + ID Verification (FastAPI)

PulseID is a real‑time verification backend for mobile and web clients. It supports active liveness challenges via WebSockets and ID document verification via REST, with image capture and OCR‑based field extraction. It is designed for low‑latency, mobile‑friendly streaming.

## What This Provides

- Real‑time liveness verification (blink, head turns, look up/down)
- ID verification for any country (OCR + MRZ parsing when available)
- Session‑based flow with clear status transitions
- Capture and storage of live face, ID front/back, and ID face crop
- Minimal test UI for quick iteration

## Tech Stack

- FastAPI + Uvicorn
- WebSockets for liveness frame streaming
- OpenCV + MediaPipe for face landmarks and detection
- EasyOCR for text extraction

## Architecture (High Level)

Client (Web/Mobile)
- WebSocket for liveness frames
- REST for session + ID verification

FastAPI Backend
- Session manager (in‑memory)
- Liveness engine (MediaPipe + EAR)
- ID verification engine (OCR + MRZ parsing)
- Static UI + stored image serving

## Quick Start (Local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://localhost:8000`.

## Docker

```bash
docker compose up --build
```

Open `http://localhost:8000`. Captured data persists in `./data`.

## Verification Types

You can start sessions with one of these types:

- `liveness`
- `id`
- `both`

The test UI lets the user choose the type before starting.

## API Endpoints

Create session:

- `POST /api/verification/session`
- Body: `{ "verification_type": "liveness" | "id" | "both" }`

Get session status:

- `GET /api/verification/session/{session_id}`

Upload ID images:

- `POST /api/verification/session/{session_id}/id`
- Body: `{ "front_image": "<base64>", "back_image": "<base64>" }`

Liveness WebSocket:

- `WS /ws/liveness/{session_id}`

Legacy (kept for compatibility):

- `POST /api/liveness/session`
- `GET /api/liveness/session/{session_id}`

## WebSocket Protocol

Client → Server:

```json
{
  "frame": "<base64-jpeg>",
  "timestamp": 1730000000
}
```

Server → Client (progress):

```json
{
  "type": "progress",
  "message": "Waiting for blink",
  "confidence": 0.2,
  "ear": 0.28
}
```

Server → Client (challenge change):

```json
{
  "type": "challenge",
  "challenge": "turn_left",
  "challenge_index": 1,
  "challenge_sequence": ["blink", "turn_left", "turn_right", "look_up", "look_down"],
  "message": "Next challenge"
}
```

Server → Client (result):

```json
{
  "type": "result",
  "status": "PASSED",
  "confidence": 0.91,
  "message": "Blink detected",
  "ear": 0.19
}
```

## Liveness Challenges

Default sequence:

- blink
- turn_left
- turn_right
- look_up
- look_down

## ID Verification Details

- Works with ID cards and passports globally using OCR.
- MRZ parsing is applied when MRZ lines are present.
- Extracted fields are returned as an array of objects:

```json
{
  "label": "date_of_birth",
  "value": "1990-01-01",
  "confidence": 0.87,
  "source": "ocr"
}
```

### Image Storage

Images are stored under:

- `data/sessions/<session_id>/id_front.jpg`
- `data/sessions/<session_id>/id_back.jpg`
- `data/sessions/<session_id>/id_face.jpg`
- `data/sessions/<session_id>/live_face.jpg`

Static access is exposed under `/data`.

## Frontend Capture Optimizations

- Liveness stream downsamples to 320×240, JPEG quality 0.6, ~7 FPS
- ID capture uses a higher resolution (target width 960, JPEG quality 0.85)

## Environment Variables

- `OCR_LANGS` — comma‑separated list for EasyOCR languages (default: `en`)

Example:

```bash
export OCR_LANGS="en,fr,es,ar,hi,ru,pt,de"
```

## Status Semantics (Both Mode)

- Liveness success while ID is pending sets `status = LIVENESS_PASSED`
- Final success after ID upload sets `status = PASSED`

## Troubleshooting

- First run of MediaPipe downloads models and may log warnings; this is normal.
- If `opencv-python` fails to install on Python 3.13, use Python 3.11.
- ID OCR quality depends on lighting and focus. Use the rear camera when possible.

## Roadmap Ideas

- Challenge randomization and timeouts
- Anti‑spoofing (texture analysis, motion variance)
- Face match (live vs ID face)
- Redis‑backed session storage
- Mobile SDK wrappers
