const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const uploadIdBtn = document.getElementById("uploadIdBtn");
const startIdCamBtn = document.getElementById("startIdCamBtn");
const stopIdCamBtn = document.getElementById("stopIdCamBtn");
const captureFrontBtn = document.getElementById("captureFrontBtn");
const captureBackBtn = document.getElementById("captureBackBtn");
const verificationTypeEl = document.getElementById("verificationType");
const idVideo = document.getElementById("idVideo");
const idCanvas = document.getElementById("idCanvas");
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const statusEl = document.getElementById("status");
const sessionIdEl = document.getElementById("sessionId");
const challengeEl = document.getElementById("challenge");
const challengeSequenceEl = document.getElementById("challengeSequence");
const wsUrlEl = document.getElementById("wsUrl");
const logEl = document.getElementById("log");
const idFieldsEl = document.getElementById("idFields");
const liveFaceImg = document.getElementById("liveFaceImg");
const idFaceImg = document.getElementById("idFaceImg");
const idFrontImg = document.getElementById("idFrontImg");
const idBackImg = document.getElementById("idBackImg");

const FPS = 7;
const JPEG_QUALITY = 0.6;
const TARGET_WIDTH = 320;
const TARGET_HEIGHT = 240;
const ID_TARGET_WIDTH = 960;
const ID_JPEG_QUALITY = 0.85;

let socket = null;
let captureTimer = null;
let stream = null;
let sending = false;
let activeVerificationType = "liveness";
let idStream = null;
let capturedFront = null;
let capturedBack = null;

function formatChallenge(challenge) {
  if (!challenge) return "-";
  return challenge.replace(/_/g, " ");
}

function renderSequence(sequence, index) {
  if (!Array.isArray(sequence) || sequence.length === 0) {
    return "-";
  }
  return sequence
    .map((item, i) => (i === index ? `[${formatChallenge(item)}]` : formatChallenge(item)))
    .join(" → ");
}

function log(message, payload) {
  const entry = document.createElement("div");
  entry.className = "log-entry";
  const time = new Date().toLocaleTimeString();
  entry.innerHTML = `<strong>${time}</strong> ${message}`;
  if (payload) {
    entry.innerHTML += ` <span>${payload}</span>`;
  }
  logEl.prepend(entry);
}

function setStatus(text) {
  statusEl.textContent = text;
}

function clearResults() {
  idFieldsEl.innerHTML = "";
  liveFaceImg.removeAttribute("src");
  idFaceImg.removeAttribute("src");
  idFrontImg.removeAttribute("src");
  idBackImg.removeAttribute("src");
  capturedFront = null;
  capturedBack = null;
}

function updateImage(img, url) {
  if (url) {
    img.src = url;
  }
}

function renderFields(fields) {
  idFieldsEl.innerHTML = "";
  if (!Array.isArray(fields) || fields.length === 0) {
    idFieldsEl.textContent = "No fields extracted yet.";
    return;
  }
  fields.forEach((field) => {
    const row = document.createElement("div");
    row.className = "field-row";
    const label = document.createElement("strong");
    label.textContent = field.label;
    const value = document.createElement("span");
    value.textContent = field.value;
    row.appendChild(label);
    row.appendChild(value);
    idFieldsEl.appendChild(row);
  });
}

async function startSession() {
  startBtn.disabled = true;
  stopBtn.disabled = false;
  uploadIdBtn.disabled = true;
  startIdCamBtn.disabled = true;
  stopIdCamBtn.disabled = true;
  captureFrontBtn.disabled = true;
  captureBackBtn.disabled = true;
  logEl.innerHTML = "";
  clearResults();
  setStatus("Requesting session...");

  const verificationType = verificationTypeEl.value;
  activeVerificationType = verificationType;
  const response = await fetch("/api/verification/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ verification_type: verificationType }),
  });
  if (!response.ok) {
    setStatus("Failed to create session");
    startBtn.disabled = false;
    stopBtn.disabled = true;
    return;
  }

  const data = await response.json();
  sessionIdEl.textContent = data.session_id;
  challengeEl.textContent = formatChallenge(data.challenge);
  challengeSequenceEl.textContent = renderSequence(
    data.challenge_sequence,
    data.challenge_index
  );
  wsUrlEl.textContent = data.websocket_url || "-";

  uploadIdBtn.disabled = verificationType === "liveness";
  startIdCamBtn.disabled = verificationType === "liveness";

  if (verificationType === "liveness" || verificationType === "both") {
    await startCamera();
    connectWebSocket(data.websocket_url);
  } else {
    stopBtn.disabled = true;
    setStatus("Session ready for ID upload");
  }
}

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "user",
      width: { ideal: 640 },
      height: { ideal: 480 },
    },
    audio: false,
  });

  video.srcObject = stream;
  await video.play();
  await new Promise((resolve) => {
    if (video.readyState >= 2) {
      resolve();
    } else {
      video.onloadedmetadata = () => resolve();
    }
  });

  resizeCanvas();
  setStatus("Camera ready");
}

function resizeCanvas() {
  const aspect = video.videoWidth / video.videoHeight;
  let width = TARGET_WIDTH;
  let height = Math.round(width / aspect);
  if (height > TARGET_HEIGHT) {
    height = TARGET_HEIGHT;
    width = Math.round(height * aspect);
  }
  canvas.width = width;
  canvas.height = height;
}

function connectWebSocket(url) {
  socket = new WebSocket(url);

  socket.onopen = () => {
    setStatus("WebSocket connected");
    log("WebSocket connected");
    startCapture();
  };

  socket.onmessage = (event) => {
    const payload = JSON.parse(event.data);
    if (payload.type === "progress") {
      log(`Progress: ${payload.message}`, `conf=${payload.confidence?.toFixed(2)}`);
      setStatus(payload.message);
    }
    if (payload.type === "challenge") {
      challengeEl.textContent = formatChallenge(payload.challenge);
      challengeSequenceEl.textContent = renderSequence(
        payload.challenge_sequence,
        payload.challenge_index
      );
      log(`Next challenge: ${formatChallenge(payload.challenge)}`);
      setStatus(`Next: ${formatChallenge(payload.challenge)}`);
    }
    if (payload.type === "result") {
      log(`Result: ${payload.status}`, `conf=${payload.confidence?.toFixed(2)}`);
      setStatus(`Result: ${payload.status}`);
      refreshSession();
      stopSession(true, true);
      if (activeVerificationType === "both") {
        startBtn.disabled = true;
        stopBtn.disabled = true;
      }
    }
    if (payload.type === "error") {
      log(`Error: ${payload.message}`);
      setStatus(payload.message);
    }
  };

  socket.onclose = () => {
    log("WebSocket closed");
    setStatus("Disconnected");
  };
}

function startCapture() {
  if (captureTimer) {
    clearInterval(captureTimer);
  }
  const interval = Math.round(1000 / FPS);
  captureTimer = setInterval(captureFrame, interval);
}

function captureFrame() {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    return;
  }
  if (sending) {
    return;
  }

  sending = true;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(
    (blob) => {
      if (!blob) {
        sending = false;
        return;
      }

      const reader = new FileReader();
      reader.onloadend = () => {
        const dataUrl = reader.result;
        const base64 = dataUrl.split(",")[1];
        const payload = {
          frame: base64,
          timestamp: Date.now(),
        };
        if (socket && socket.readyState === WebSocket.OPEN) {
          socket.send(JSON.stringify(payload));
        }
        sending = false;
      };
      reader.readAsDataURL(blob);
    },
    "image/jpeg",
    JPEG_QUALITY
  );
}

function stopSession(resetButtons = true, keepStatus = false) {
  if (captureTimer) {
    clearInterval(captureTimer);
    captureTimer = null;
  }
  if (socket) {
    socket.close();
    socket = null;
  }
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  if (resetButtons) {
    if (!keepStatus) {
      setStatus("Stopped");
    }
    startBtn.disabled = false;
    stopBtn.disabled = true;
  }
}

async function startIdCamera() {
  if (idStream) {
    return;
  }
  idStream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: { ideal: "environment" },
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
    audio: false,
  });
  idVideo.srcObject = idStream;
  await idVideo.play();
  await new Promise((resolve) => {
    if (idVideo.readyState >= 2) {
      resolve();
    } else {
      idVideo.onloadedmetadata = () => resolve();
    }
  });
  resizeIdCanvas();
  captureFrontBtn.disabled = false;
  captureBackBtn.disabled = false;
  stopIdCamBtn.disabled = false;
  setStatus("ID camera ready");
}

function stopIdCamera() {
  if (idStream) {
    idStream.getTracks().forEach((track) => track.stop());
    idStream = null;
  }
  captureFrontBtn.disabled = true;
  captureBackBtn.disabled = true;
  stopIdCamBtn.disabled = true;
}

function resizeIdCanvas() {
  const aspect = idVideo.videoWidth / idVideo.videoHeight;
  let width = ID_TARGET_WIDTH;
  let height = Math.round(width / aspect);
  idCanvas.width = width;
  idCanvas.height = height;
}

function captureId(side) {
  if (!idStream) {
    log("Error: Start ID camera first");
    return;
  }
  const ctx = idCanvas.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(idVideo, 0, 0, idCanvas.width, idCanvas.height);
  const dataUrl = idCanvas.toDataURL("image/jpeg", ID_JPEG_QUALITY);
  const base64 = dataUrl.split(",")[1];
  if (side === "front") {
    capturedFront = base64;
    updateImage(idFrontImg, dataUrl);
  } else {
    capturedBack = base64;
    updateImage(idBackImg, dataUrl);
  }
}

async function uploadId() {
  const sessionId = sessionIdEl.textContent;
  if (!sessionId || sessionId === "-") {
    log("Error: Start a session first");
    return;
  }

  uploadIdBtn.disabled = true;
  setStatus("Uploading ID images...");

  const frontImage = capturedFront;
  const backImage = capturedBack;

  if (!frontImage && !backImage) {
    setStatus("Capture ID front/back images first");
    uploadIdBtn.disabled = false;
    return;
  }

  const response = await fetch(`/api/verification/session/${sessionId}/id`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ front_image: frontImage, back_image: backImage }),
  });

  if (!response.ok) {
    setStatus("ID verification failed");
    uploadIdBtn.disabled = false;
    return;
  }

  const data = await response.json();
  log("ID verification completed");
  setStatus("ID verification completed");
  renderFields(data.fields);
  updateImage(idFrontImg, data.id_front_url);
  updateImage(idBackImg, data.id_back_url);
  updateImage(idFaceImg, data.id_face_url);
  await refreshSession();
  if (activeVerificationType === "id" || activeVerificationType === "both") {
    startBtn.disabled = false;
    stopBtn.disabled = true;
  }
  uploadIdBtn.disabled = false;
}

async function refreshSession() {
  const sessionId = sessionIdEl.textContent;
  if (!sessionId || sessionId === "-") {
    return;
  }
  try {
    const response = await fetch(`/api/verification/session/${sessionId}`);
    if (!response.ok) {
      return;
    }
    const data = await response.json();
    if (data.live_face_url) {
      updateImage(liveFaceImg, data.live_face_url);
    }
    if (data.id_face_url) {
      updateImage(idFaceImg, data.id_face_url);
    }
    if (data.id_front_url) {
      updateImage(idFrontImg, data.id_front_url);
    }
    if (data.id_back_url) {
      updateImage(idBackImg, data.id_back_url);
    }
    if (data.id_fields) {
      renderFields(data.id_fields);
    }
  } catch (error) {
    console.error(error);
  }
}

startBtn.addEventListener("click", () => {
  startSession().catch((error) => {
    console.error(error);
    log(`Error: ${error.message}`);
    setStatus("Failed to start session");
    startBtn.disabled = false;
    stopBtn.disabled = true;
  });
});

stopBtn.addEventListener("click", () => {
  stopSession();
});

uploadIdBtn.addEventListener("click", () => {
  uploadId().catch((error) => {
    console.error(error);
    log(`Error: ${error.message}`);
    setStatus("ID upload failed");
    uploadIdBtn.disabled = false;
  });
});

startIdCamBtn.addEventListener("click", () => {
  startIdCamera().catch((error) => {
    console.error(error);
    log(`Error: ${error.message}`);
    setStatus("Failed to start ID camera");
  });
});

stopIdCamBtn.addEventListener("click", () => {
  stopIdCamera();
});

captureFrontBtn.addEventListener("click", () => {
  captureId("front");
});

captureBackBtn.addEventListener("click", () => {
  captureId("back");
});
