# 03. Build Guide (complete code)

Copy each block into the file named above it, save, and test after each step. All the code is complete; you don't need to write anything yourself.

**Libraries (loaded from the internet, nothing to install):**
- TensorFlow.js 4.22.0: runs the sign classifier.
- MediaPipe Tasks Vision 0.10.14 (`HandLandmarker`): finds the 21 hand points.

The page needs internet access the first time it loads (to download these libraries and the hand tracker, about 10 MB in total).

---

## Step 1. `js/normalize.js`

Turns 21 hand points into the 63 numbers the model expects. **This must match Taieba's Python code exactly** (see `02_INTERFACE_CONTRACT.md`). Don't change it without telling her.

```js
// Converts 21 MediaPipe hand landmarks into the 63-number model input.
// MUST match the Python normalize() used for training (see 02_INTERFACE_CONTRACT.md).
//   landmarks: array of 21 {x, y, z} in normalized image coordinates (0..1)
//   isLeft:    true if MediaPipe's handedness label is "Left"
//   width, height: size of the image the landmarks came from (video.videoWidth / videoHeight)
export function normalize(landmarks, isLeft, width, height) {
  // 1. pixel units, so the image aspect ratio doesn't squash the hand
  const pts = landmarks.map((p) => [p.x * width, p.y * height, p.z * width]);
  // 2. mirror left hands into right hands
  if (isLeft) for (const p of pts) p[0] = -p[0];
  // 3. move the wrist (point 0) to the origin
  const [wx, wy, wz] = pts[0];
  const rel = pts.map(([x, y, z]) => [x - wx, y - wy, z - wz]);
  // 4. scale by the largest 2D distance from the wrist
  let scale = 0;
  for (const [x, y] of rel) scale = Math.max(scale, Math.hypot(x, y));
  if (scale === 0) scale = 1;
  // 5. flatten to [x0, y0, z0, x1, y1, z1, ...]
  const out = new Float32Array(63);
  rel.forEach(([x, y, z], i) => {
    out[i * 3] = x / scale;
    out[i * 3 + 1] = y / scale;
    out[i * 3 + 2] = z / scale;
  });
  return out;
}
```

## Step 2. `js/model.js`

Loads the real model from `models/mlp/`. If it isn't there yet, it builds a **demo model** with random weights so you can build and test everything else now.

```js
// Loads the sign classifier. Falls back to a random-weight DEMO model when
// models/mlp/model.json is missing, so the website can be built before training finishes.
const MODEL_DIR = "./models/mlp/";
const DEFAULT_LABELS = [
  "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
  "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "del", "nothing", "space",
];

function buildDemoModel(numClasses) {
  return tf.sequential({
    layers: [
      tf.layers.dense({ inputShape: [63], units: 64, activation: "relu" }),
      tf.layers.dense({ units: numClasses, activation: "softmax" }),
    ],
  });
}

export async function loadClassifier() {
  let model;
  let labels = DEFAULT_LABELS;
  let isDemo = false;

  try {
    model = await tf.loadLayersModel(`${MODEL_DIR}model.json`);
    const res = await fetch(`${MODEL_DIR}labels.json`);
    if (res.ok) labels = await res.json();
    else console.warn("labels.json not found; using the default label order.");
  } catch (err) {
    console.warn("No real model in models/mlp/ yet. Using a DEMO model with random weights.", err);
    model = buildDemoModel(labels.length);
    isDemo = true;
  }

  const outSize = model.outputs[0].shape[model.outputs[0].shape.length - 1];
  if (outSize !== labels.length) {
    throw new Error(`Model has ${outSize} outputs but labels.json has ${labels.length} labels.`);
  }

  // Warm-up run so the first real prediction isn't slow.
  tf.tidy(() => {
    model.predict(tf.zeros([1, 63]));
  });

  return {
    labels,
    isDemo,
    // features: Float32Array(63) -> Float32Array of class probabilities
    predict(features) {
      const out = tf.tidy(() => model.predict(tf.tensor2d(features, [1, 63])));
      const probs = out.dataSync().slice();
      out.dispose();
      return probs;
    },
  };
}
```

## Step 3. `js/sentence.js`

Adds a letter only when the same sign is held steadily, so flickering predictions don't spam the text.

```js
// Turns a stream of (label, confidence) predictions into text.
// A letter is added when the same label stays on top with confidence >= minConf
// for holdFrames predictions in a row. After adding, the same letter can only be
// added again once the hand leaves the frame or a different sign is held.
export class SentenceBuilder {
  constructor({ holdFrames = 12, minConf = 0.8, cooldownMs = 800, onChange = () => {} } = {}) {
    this.holdFrames = holdFrames;
    this.minConf = minConf;
    this.cooldownMs = cooldownMs;
    this.onChange = onChange;
    this.text = "";
    this.candidate = null;
    this.count = 0;
    this.lastCommitted = null;
    this.cooldownUntil = 0;
  }

  // Call once per prediction. label = null when no hand is visible.
  // Returns hold progress from 0 to 1 (for the progress ring).
  update(label, conf) {
    const now = performance.now();
    if (label === null) {
      this.candidate = null;
      this.count = 0;
      this.lastCommitted = null;
      return 0;
    }
    if (conf < this.minConf) {
      this.candidate = null;
      this.count = 0;
      return 0;
    }
    if (label !== this.candidate) {
      this.candidate = label;
      this.count = 0;
    }
    this.count++;

    if (label === this.lastCommitted) return 0; // wait for a new sign or for the hand to leave
    if (this.lastCommitted !== null && this.count >= 3) this.lastCommitted = null; // a different sign is held
    if (now < this.cooldownUntil) return 0;

    if (this.count >= this.holdFrames) {
      this.commit(label);
      this.lastCommitted = label;
      this.cooldownUntil = now + this.cooldownMs;
      this.count = 0;
      return 1;
    }
    return this.count / this.holdFrames;
  }

  commit(label) {
    if (label === "nothing") return;
    if (label === "space") this.text += " ";
    else if (label === "del") this.text = this.text.slice(0, -1);
    else this.text += label;
    this.onChange(this.text);
  }

  space() { this.text += " "; this.onChange(this.text); }
  backspace() { this.text = this.text.slice(0, -1); this.onChange(this.text); }
  clear() { this.text = ""; this.onChange(this.text); }
  setText(t) { this.text = t; } // when the user types in the box
}
```

## Step 4. `js/speech.js`

Reads the sentence aloud with the browser's built-in voices (free, works offline in most browsers).

```js
// Text-to-speech with the browser's built-in voices.
export class Speaker {
  constructor(selectEl) {
    this.select = selectEl;
    this.voices = [];
    this.supported = "speechSynthesis" in window;
    if (!this.supported) {
      selectEl.disabled = true;
      return;
    }
    this.loadVoices();
    window.speechSynthesis.onvoiceschanged = () => this.loadVoices();
  }

  loadVoices() {
    this.voices = window.speechSynthesis.getVoices();
    this.select.innerHTML = "";
    this.voices.forEach((v, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `${v.name} (${v.lang})`;
      if (v.default) opt.selected = true;
      this.select.appendChild(opt);
    });
  }

  speak(text) {
    if (!this.supported || !text.trim()) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const voice = this.voices[Number(this.select.value)];
    if (voice) utter.voice = voice;
    window.speechSynthesis.speak(utter);
  }
}
```

## Step 5. `js/app.js`

The main file: camera, hand tracking, prediction loop and buttons.

```js
import {
  FilesetResolver,
  HandLandmarker,
  DrawingUtils,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { normalize } from "./normalize.js";
import { loadClassifier } from "./model.js";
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
};

// Open the page as index.html?loose to accept low-confidence predictions
// (useful to test the sentence builder with the demo model).
const LOOSE = new URLSearchParams(location.search).has("loose");

let landmarker = null;
let classifier = null;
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
    drawer = new DrawingUtils(ctx);

    els.start.disabled = false;
    els.start.textContent = "Start camera";
    setStatus(
      `Ready: ${classifier.labels.length} classes, ${tf.getBackend()} backend` +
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

      const hand = (result.handedness || result.handednesses)?.[0]?.[0]?.categoryName;
      const features = normalize(lm, hand === "Left", video.videoWidth, video.videoHeight);
      history.push(classifier.predict(features));
      if (history.length > SMOOTH_WINDOW) history.shift();

      const { index, conf } = smoothedArgmax();
      const label = classifier.labels[index];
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
```

## Step 6. `index.html`

One page: landing section, the live translator, how it works, results and about. Replace the bracketed placeholders (`[Your Name]` etc.).

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SignSpeak: ASL Alphabet to Text in Your Browser</title>
  <meta name="description" content="Real-time American Sign Language alphabet recognition that runs entirely in your browser." />
  <link rel="stylesheet" href="css/style.css" />
  <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js"></script>
</head>
<body>
  <header class="topbar">
    <a class="brand" href="#">SignSpeak</a>
    <nav>
      <a href="#translate">Translator</a>
      <a href="#how">How it works</a>
      <a href="#results">Results</a>
      <a href="#about">About</a>
    </nav>
  </header>

  <section class="hero">
    <h1>Sign the alphabet. See it as text. Hear it spoken.</h1>
    <p class="lead">SignSpeak recognizes American Sign Language letters from your webcam in real time, entirely inside your browser.</p>
    <a class="btn primary big" href="#translate">Try it now</a>
    <p class="privacy">Your video never leaves your device. No server, no upload, no account.</p>
  </section>

  <section id="translate" class="translator">
    <div class="camera-col">
      <div class="viewport">
        <div class="stage" id="stage">
          <video id="video" playsinline muted autoplay></video>
          <canvas id="overlay"></canvas>
        </div>
        <div class="placeholder" id="placeholder">Camera is off</div>
      </div>
      <div class="controls">
        <button id="startBtn" class="btn primary" disabled>Loading…</button>
        <select id="cameraSelect" title="Choose camera"></select>
        <span id="fps" class="muted">-- FPS</span>
        <span id="demoBadge" class="badge" hidden>DEMO MODEL</span>
      </div>
      <p id="status" class="status">Loading models…</p>
    </div>

    <div class="panel">
      <div class="prediction">
        <div class="ring" id="ring"><span id="letter">–</span></div>
        <div class="pred-info">
          <div id="predLabel" class="pred-label">Show your hand</div>
          <div class="confbar"><div id="confFill"></div></div>
          <div id="confText" class="muted">confidence –</div>
        </div>
      </div>

      <label for="sentence" class="muted">Sentence</label>
      <textarea id="sentence" rows="3" placeholder="Letters you sign appear here…"></textarea>

      <div class="buttons">
        <button id="spaceBtn" class="btn">Space</button>
        <button id="backBtn" class="btn">Backspace</button>
        <button id="clearBtn" class="btn">Clear</button>
        <button id="copyBtn" class="btn">Copy</button>
      </div>
      <div class="buttons">
        <button id="speakBtn" class="btn primary">Speak</button>
        <select id="voiceSelect" title="Choose voice"></select>
      </div>
      <p class="muted small">Hold a letter steady for about half a second to add it. Keyboard: Space, Backspace, Enter to speak.</p>
    </div>
  </section>

  <section id="how" class="section">
    <h2>How it works</h2>
    <div class="cards">
      <div class="card"><div class="step">1</div><h3>Camera</h3><p>Your webcam video is read by the browser. Nothing is uploaded.</p></div>
      <div class="card"><div class="step">2</div><h3>Hand landmarks</h3><p>MediaPipe finds 21 points on your hand in every frame.</p></div>
      <div class="card"><div class="step">3</div><h3>Deep learning</h3><p>A neural network trained on thousands of ASL images classifies the hand shape into one of 29 classes.</p></div>
      <div class="card"><div class="step">4</div><h3>Text and speech</h3><p>Stable predictions become text, and the browser reads it aloud.</p></div>
    </div>
  </section>

  <section id="results" class="section">
    <h2>Results</h2>
    <p class="muted">Two models were trained on the Kaggle ASL Alphabet dataset and tested on held-out Kaggle images and on our own webcam photos.</p>
    <table class="results">
      <thead>
        <tr><th>Model</th><th>Input</th><th>Kaggle test accuracy</th><th>Own-hand accuracy</th><th>Size</th></tr>
      </thead>
      <tbody>
        <tr><td>Landmark MLP (ANN)</td><td>63 hand-landmark values</td><td>[fill]</td><td>[fill]</td><td>[fill]</td></tr>
        <tr><td>MobileNetV2 (CNN)</td><td>Hand image</td><td>[fill]</td><td>[fill]</td><td>[fill]</td></tr>
      </tbody>
    </table>
    <p class="muted small">The live translator uses the landmark MLP because it is smaller, faster and more robust to different backgrounds and lighting.</p>
  </section>

  <section id="about" class="section">
    <h2>About</h2>
    <p>Built for the Deep Learning Lab course at Chittagong University of Engineering and Technology (CUET) by [Taieba] and [Your Name].</p>
    <p class="muted small">Dataset: ASL Alphabet (Kaggle). Hand tracking: Google MediaPipe. Inference: TensorFlow.js. Limitations: J and Z involve motion, so a single-frame model can't recognize them reliably.</p>
  </section>

  <footer class="footer">SignSpeak · runs 100% in your browser</footer>

  <script type="module" src="js/app.js"></script>
</body>
</html>
```

## Step 7. `css/style.css`

```css
:root {
  --bg: #f8fafc;
  --card: #ffffff;
  --text: #0f172a;
  --muted: #64748b;
  --line: #e2e8f0;
  --accent: #4f46e5;
  --accent-soft: #eef2ff;
  --error: #dc2626;
  --radius: 14px;
}

* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}

.topbar {
  position: sticky; top: 0; z-index: 10;
  display: flex; justify-content: space-between; align-items: center;
  padding: 14px 24px; background: rgba(255,255,255,0.9);
  backdrop-filter: blur(6px); border-bottom: 1px solid var(--line);
}
.brand { font-weight: 800; font-size: 20px; color: var(--accent); text-decoration: none; }
.topbar nav a { margin-left: 18px; color: var(--muted); text-decoration: none; font-weight: 500; }
.topbar nav a:hover { color: var(--accent); }

.hero { text-align: center; padding: 72px 24px 48px; max-width: 820px; margin: 0 auto; }
.hero h1 { font-size: clamp(30px, 5vw, 48px); line-height: 1.15; margin: 0 0 16px; }
.lead { font-size: 18px; color: var(--muted); margin: 0 0 28px; }
.privacy { margin-top: 18px; color: var(--muted); font-size: 14px; }

.btn {
  border: 1px solid var(--line); background: var(--card); color: var(--text);
  padding: 10px 16px; border-radius: 10px; font-size: 15px; font-weight: 600;
  cursor: pointer; text-decoration: none; display: inline-block;
}
.btn:hover { border-color: var(--accent); }
.btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
.btn.primary:hover { filter: brightness(1.08); }
.btn.big { padding: 14px 28px; font-size: 17px; }
.btn:disabled { opacity: 0.6; cursor: wait; }

select { padding: 9px 10px; border-radius: 10px; border: 1px solid var(--line); background: var(--card); max-width: 220px; }

.translator {
  display: grid; grid-template-columns: 1.4fr 1fr; gap: 24px;
  max-width: 1180px; margin: 0 auto; padding: 24px;
}
@media (max-width: 900px) { .translator { grid-template-columns: 1fr; } }

.viewport { position: relative; border-radius: var(--radius); overflow: hidden; background: #0f172a; }
.stage { position: relative; width: 100%; aspect-ratio: 4 / 3; transform: scaleX(-1); }
.stage video, .stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
.placeholder {
  position: absolute; inset: 0; display: grid; place-items: center;
  color: #cbd5e1; font-size: 18px;
}
.controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-top: 12px; }
.status { color: var(--muted); font-size: 14px; min-height: 1.5em; }
.status.error { color: var(--error); font-weight: 600; }
.badge { background: #fef3c7; color: #92400e; font-size: 12px; font-weight: 700; padding: 4px 8px; border-radius: 6px; }

.panel { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); padding: 20px; }
.prediction { display: flex; align-items: center; gap: 20px; margin-bottom: 20px; }
.ring {
  --p: 0deg;
  width: 128px; height: 128px; border-radius: 50%; flex-shrink: 0;
  background: conic-gradient(var(--accent) var(--p), var(--line) 0);
  display: grid; place-items: center;
}
.ring span {
  width: 108px; height: 108px; border-radius: 50%; background: var(--card);
  display: grid; place-items: center; font-size: 60px; font-weight: 800;
}
.ring span.long { font-size: 22px; }
.pred-info { flex: 1; }
.pred-label { font-weight: 700; margin-bottom: 8px; }
.confbar { height: 10px; background: var(--line); border-radius: 5px; overflow: hidden; margin-bottom: 6px; }
.confbar div { height: 100%; width: 0; background: var(--accent); transition: width 0.15s; }

textarea {
  width: 100%; font-size: 22px; font-family: inherit; padding: 12px;
  border-radius: 10px; border: 1px solid var(--line); resize: vertical; margin: 6px 0 12px;
}
.buttons { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }

.muted { color: var(--muted); }
.small { font-size: 13px; }

.section { max-width: 1000px; margin: 0 auto; padding: 48px 24px; }
.section h2 { font-size: 28px; margin: 0 0 20px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius); padding: 20px; }
.card h3 { margin: 10px 0 6px; }
.card p { margin: 0; color: var(--muted); }
.step {
  width: 32px; height: 32px; border-radius: 50%; background: var(--accent-soft);
  color: var(--accent); font-weight: 800; display: grid; place-items: center;
}

table.results { width: 100%; border-collapse: collapse; background: var(--card); border-radius: var(--radius); overflow: hidden; }
.results th, .results td { padding: 12px 14px; border-bottom: 1px solid var(--line); text-align: left; }
.results th { background: var(--accent-soft); }

.footer { text-align: center; padding: 32px; color: var(--muted); font-size: 14px; }
```

## Step 8. `test.html` and `js/test.js`

The match test page (see `04_TESTING.md`). Open it at `http://127.0.0.1:5500/test.html` once Taieba sends the model.

`test.html`:

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>SignSpeak: model match test</title>
  <link rel="stylesheet" href="css/style.css" />
  <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js"></script>
  <style>
    .pass { color: #15803d; font-weight: 700; }
    .fail { color: #dc2626; font-weight: 700; }
  </style>
</head>
<body>
  <section class="section">
    <h2>Model match test</h2>
    <p class="muted">Checks that the browser gives the same answers as Taieba's Python code for the samples in <code>models/mlp/test_samples.json</code>.</p>
    <p id="summary">Running…</p>
    <table class="results">
      <thead>
        <tr><th>#</th><th>True label</th><th>Python</th><th>Browser</th><th>Normalization diff</th><th>Result</th></tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </section>
  <script type="module" src="js/test.js"></script>
</body>
</html>
```

`js/test.js`:

```js
import { normalize } from "./normalize.js";
import { loadClassifier } from "./model.js";

const summary = document.getElementById("summary");
const rows = document.getElementById("rows");

async function run() {
  if (!(await tf.setBackend("webgl"))) await tf.setBackend("cpu");
  await tf.ready();

  const clf = await loadClassifier();
  if (clf.isDemo) {
    summary.innerHTML = '<span class="fail">No real model found in models/mlp/. Put Taieba\'s files there first.</span>';
    return;
  }

  const res = await fetch("./models/mlp/test_samples.json");
  if (!res.ok) {
    summary.innerHTML = '<span class="fail">models/mlp/test_samples.json not found.</span>';
    return;
  }
  const samples = await res.json();

  let passed = 0;
  samples.forEach((s, i) => {
    const landmarks = s.landmarks.map(([x, y, z]) => ({ x, y, z }));
    const features = normalize(landmarks, s.is_left, s.width, s.height);
    let maxDiff = 0;
    for (let k = 0; k < 63; k++) maxDiff = Math.max(maxDiff, Math.abs(features[k] - s.features[k]));

    const probs = clf.predict(features);
    let best = 0;
    for (let k = 1; k < probs.length; k++) if (probs[k] > probs[best]) best = k;
    const browserPred = clf.labels[best];

    const normOk = maxDiff < 1e-4;
    const predOk = browserPred === s.python_pred;
    const ok = normOk && predOk;
    if (ok) passed++;

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${i + 1}</td>
      <td>${s.label}</td>
      <td>${s.python_pred}</td>
      <td>${browserPred} (${(probs[best] * 100).toFixed(1)}%)</td>
      <td class="${normOk ? "pass" : "fail"}">${maxDiff.toExponential(2)}</td>
      <td class="${ok ? "pass" : "fail"}">${ok ? "PASS" : "FAIL"}</td>`;
    rows.appendChild(tr);
  });

  const allOk = passed === samples.length;
  summary.innerHTML = `<span class="${allOk ? "pass" : "fail"}">${passed} / ${samples.length} samples match.</span> ` +
    (allOk ? "The browser and Python agree. Ready for the demo."
           : "See 04_TESTING.md, section 'If the match test fails'.");
}

run().catch((err) => {
  console.error(err);
  summary.innerHTML = `<span class="fail">Error: ${err.message}</span>`;
});
```

## Step 9. First run

1. Right-click `index.html` > **Open with Live Server**.
2. Wait for "Ready…" under the video box, then press **Start camera** and allow access.
3. You should see your hand skeleton drawn in purple and orange, the FPS counter, and a yellow **DEMO MODEL** badge. Letters are random until the real model arrives; that's expected.
4. To test the sentence builder with the demo model, open `http://127.0.0.1:5500/index.html?loose`. Random letters should get added every half second while your hand is visible.

## Step 10. When Taieba sends the model

1. Copy all her files into `models/mlp/` (`model.json`, every `.bin` file, `labels.json`, `test_samples.json`).
2. Reload `index.html`. The DEMO MODEL badge must disappear.
3. Open `test.html`. Every row must say PASS.
4. Commit and push (see `05_DEPLOYMENT.md`).

Next: [04_TESTING.md](04_TESTING.md)
