import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { normalize } from "./normalize.js";
import { loadClassifier, loadMobileNet } from "./model.js";
import { computeCropBox } from "./crop.js";
import { SentenceBuilder } from "./sentence.js";
import { Speaker } from "./speech.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const SMOOTH_WINDOW = 5; // average the last N predictions

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const els = {
  stage: $("stage"),
  start: $("startBtn"),
  camSel: $("cameraSelect"),
  fps: $("fps"),
  demo: $("demoBadge"),
  status: $("status"),
  placeholder: $("placeholder"),
  ring: $("ring"),
  letter: $("letter"),
  predLabel: $("predLabel"),
  confFill: $("confFill"),
  confText: $("confText"),
  sentence: $("sentence"),
  voice: $("voiceSelect"),
  modelSel: $("modelSelect"),
};

// Open the page as index.html?loose to accept low-confidence predictions
// (useful to test the sentence builder with the demo model).
const LOOSE = new URLSearchParams(location.search).has("loose");

let landmarker = null;
let classifier = null;
let mobilenet = null; // loaded at start-up (default model)
let activeModel = "mobilenet"; // default; falls back to "mlp" if it fails to load
let drawer = null;
let stream = null;
let running = false;
let lastVideoTime = -1;
const history = [];
let frames = 0;
let fpsStart = performance.now();

const sentence = new SentenceBuilder({
  minConf: LOOSE ? 0 : 0.8,
  onChange: (text) => {
    els.sentence.value = text;
  },
});
const speaker = new Speaker(els.voice);

function setStatus(msg, isError = false) {
  els.status.textContent = msg;
  els.status.classList.toggle("error", isError);
}

function createLandmarker(vision, delegate) {
  return HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate },
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}

async function init() {
  try {
    if (!(await tf.setBackend("webgl"))) await tf.setBackend("cpu");
    await tf.ready();

    setStatus("Loading hand tracker…");
    const vision = await FilesetResolver.forVisionTasks(WASM_URL);
    try {
      landmarker = await createLandmarker(vision, "GPU");
    } catch (err) {
      console.warn("GPU hand tracking failed, using CPU.", err);
      landmarker = await createLandmarker(vision, "CPU");
    }

    setStatus("Loading sign classifier…");
    classifier = await loadClassifier();
    els.demo.hidden = !classifier.isDemo;

    // MobileNetV2 is the default model. If it fails to load, fall back to the landmark MLP.
    setStatus("Loading MobileNetV2…");
    try {
      mobilenet = await loadMobileNet();
      activeModel = "mobilenet";
    } catch (err) {
      console.warn("MobileNetV2 failed to load; using the landmark MLP.", err);
      activeModel = "mlp";
    }
    els.modelSel.value = activeModel;
    drawer = new DrawingUtils(ctx);

    els.start.disabled = false;
    els.start.textContent = "Start camera";
    setStatus(
      `Ready: ${activeModel === "mobilenet" ? "MobileNetV2" : "landmark MLP"}, ${classifier.labels.length} classes, ${tf.getBackend()} backend` +
        (classifier.isDemo ? " (demo model: predictions are random)" : "") +
        ". Press Start camera."
    );
  } catch (err) {
    console.error(err);
    setStatus(`Failed to load: ${err.message}. Check your internet connection and the console (F12).`, true);
  }
}

async function listCameras(currentStream) {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const currentId = currentStream.getVideoTracks()[0]?.getSettings().deviceId;
  els.camSel.innerHTML = "";
  devices.forEach((d, i) => {
    const opt = document.createElement("option");
    opt.value = d.deviceId;
    opt.textContent = d.label || `Camera ${i + 1}`;
    if (d.deviceId === currentId) opt.selected = true;
    els.camSel.appendChild(opt);
  });
}

async function startCamera(deviceId) {
  stopCamera();
  const size = { width: { ideal: 640 }, height: { ideal: 480 } };
  const constraints = {
    audio: false,
    video: deviceId ? { deviceId: { exact: deviceId }, ...size } : { facingMode: "user", ...size },
  };
  try {
    stream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (err) {
    const msg =
      err.name === "NotAllowedError"
        ? "Camera permission denied. Click the camera icon in the address bar, allow access, then reload."
        : err.name === "NotFoundError"
        ? "No camera found on this device."
        : `Camera error: ${err.message}`;
    setStatus(msg, true);
    return;
  }
  video.srcObject = stream;
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  els.stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  els.placeholder.hidden = true;
  await listCameras(stream);

  running = true;
  lastVideoTime = -1;
  els.start.textContent = "Stop camera";
  setStatus("Camera on. Sign a letter with one hand, palm facing the camera.");
  requestAnimationFrame(loop);
}

function stopCamera() {
  running = false;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  els.placeholder.hidden = false;
  els.start.textContent = "Start camera";
  history.length = 0;
  resetPrediction();
}

function smoothedArgmax() {
  const n = history[0].length;
  const avg = new Float32Array(n);
  for (const p of history) for (let i = 0; i < n; i++) avg[i] += p[i] / history.length;
  let index = 0;
  for (let i = 1; i < n; i++) if (avg[i] > avg[index]) index = i;
  return { index, conf: avg[index] };
}

function loop() {
  if (!running) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const result = landmarker.detectForVideo(video, performance.now());
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (result.landmarks && result.landmarks.length > 0) {
      const lm = result.landmarks[0];
      drawer.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: "#6366f1", lineWidth: 4 });
      drawer.drawLandmarks(lm, { color: "#f59e0b", lineWidth: 1, radius: 4 });

      const useMobile = activeModel === "mobilenet" && mobilenet;
      let probs;
      if (useMobile) {
        const box = computeCropBox(lm, video.videoWidth, video.videoHeight);
        probs = mobilenet.predictFrame(video, box);
      } else {
        const hand = (result.handedness || result.handednesses)?.[0]?.[0]?.categoryName;
        probs = classifier.predict(normalize(lm, hand === "Left", video.videoWidth, video.videoHeight));
      }
      history.push(probs);
      if (history.length > SMOOTH_WINDOW) history.shift();

      const { index, conf } = smoothedArgmax();
      const label = (useMobile ? mobilenet : classifier).labels[index];
      const progress = sentence.update(label, conf);
      showPrediction(label, conf, progress);
    } else {
      history.length = 0;
      sentence.update(null, 0);
      resetPrediction();
    }
    countFps();
  }
  requestAnimationFrame(loop);
}

function showPrediction(label, conf, progress) {
  els.letter.textContent = label;
  els.letter.classList.toggle("long", label.length > 1);
  els.predLabel.textContent = conf >= sentence.minConf ? "Hold steady to add" : "Not sure yet";
  els.confFill.style.width = `${Math.round(conf * 100)}%`;
  els.confText.textContent = `confidence ${Math.round(conf * 100)}%`;
  els.ring.style.setProperty("--p", `${Math.round(progress * 360)}deg`);
}

function resetPrediction() {
  els.letter.textContent = "–";
  els.letter.classList.remove("long");
  els.predLabel.textContent = "Show your hand";
  els.confFill.style.width = "0%";
  els.confText.textContent = "confidence –";
  els.ring.style.setProperty("--p", "0deg");
}

function countFps() {
  frames++;
  const now = performance.now();
  if (now - fpsStart >= 1000) {
    els.fps.textContent = `${Math.round((frames * 1000) / (now - fpsStart))} FPS`;
    frames = 0;
    fpsStart = now;
  }
}

// Buttons: blur after clicking so the Space key doesn't click them again.
function onButton(id, fn) {
  $(id).addEventListener("click", (e) => {
    fn();
    e.currentTarget.blur();
  });
}

onButton("startBtn", () => (running ? stopCamera() : startCamera(els.camSel.value || undefined)));
onButton("spaceBtn", () => sentence.space());
onButton("backBtn", () => sentence.backspace());
onButton("clearBtn", () => sentence.clear());
onButton("speakBtn", () => speaker.speak(sentence.text));
onButton("copyBtn", async () => {
  try {
    await navigator.clipboard.writeText(sentence.text);
    setStatus("Copied to clipboard.");
  } catch {
    setStatus("Copy failed. Select the text and press Ctrl+C.", true);
  }
});
els.camSel.addEventListener("change", () => {
  if (running) startCamera(els.camSel.value);
});
els.modelSel.addEventListener("change", async () => {
  const want = els.modelSel.value;
  if (want === "mobilenet" && !mobilenet) {
    setStatus("Loading MobileNetV2 (about 4.6 MB)…");
    els.modelSel.disabled = true;
    try {
      mobilenet = await loadMobileNet();
    } catch (err) {
      console.error(err);
      setStatus(`Could not load MobileNetV2: ${err.message}`, true);
      els.modelSel.value = "mlp";
      activeModel = "mlp";
      els.modelSel.disabled = false;
      return;
    }
    els.modelSel.disabled = false;
  }
  activeModel = want;
  history.length = 0;
  resetPrediction();
  setStatus(want === "mobilenet" ? "Using MobileNetV2 (image model)." : "Using the landmark MLP (default).");
});
els.sentence.addEventListener("input", () => sentence.setText(els.sentence.value));

document.addEventListener("keydown", (e) => {
  const tag = e.target.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT" || tag === "INPUT") return;
  if (e.code === "Space") {
    e.preventDefault();
    sentence.space();
  } else if (e.code === "Backspace") {
    e.preventDefault();
    sentence.backspace();
  } else if (e.code === "Enter") {
    e.preventDefault();
    speaker.speak(sentence.text);
  }
});

init();
