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
const RING_LEN = 2 * Math.PI * 26; // circumference of the hold ring (r = 26)
const ADDED_MS = 700; // how long the "Added" confirmation stays visible

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");
const els = {
  frame: $("cameraFrame"),
  viewport: $("viewport"),
  stage: $("stage"),
  start: $("startBtn"),
  camAction: $("camAction"),
  camIcon: $("camIcon"),
  camTitle: $("camTitle"),
  camText: $("camText"),
  loadSteps: $("loadSteps"),
  switchCam: $("switchCamBtn"),
  confChip: $("confChip"),
  confChipVal: $("confChipVal"),
  signKind: $("signKind"),
  holdLabel: $("holdLabel"),
  speechStatus: $("speechStatus"),
  footText: $("footText"),
  footIcon: $("footIcon"),
  modelSel: $("modelSelect"),
  fps: $("fps"),
  handHint: $("handHint"),
  demo: $("demoBadge"),
  status: $("status"),
  mirror: $("mirrorBtn"),
  landmarks: $("landmarksBtn"),
  readiness: $("readiness"),
  readinessText: $("readinessText"),
  recog: $("recog"),
  letter: $("letter"),
  ringArc: $("ringArc"),
  stateIcon: $("stateIcon"),
  stateText: $("stateText"),
  predLabel: $("predLabel"),
  confTrack: $("confTrack"),
  confFill: $("confFill"),
  confText: $("confText"),
  confThreshold: $("confThreshold"),
  sentence: $("sentence"),
  counts: $("counts"),
  space: $("spaceBtn"),
  back: $("backBtn"),
  clear: $("clearBtn"),
  speak: $("speakBtn"),
  speakLabel: $("speakLabel"),
  stop: $("stopBtn"),
  voice: $("voiceSelect"),
  copy: $("copyBtn"),
  download: $("downloadBtn"),
  speechNote: $("speechNote"),
  theme: $("themeBtn"),
  guide: $("guide"),
  guideBtn: $("guideBtn"),
  guideClose: $("guideClose"),
  alphabet: $("alphabet"),
  toast: $("toast"),
  sr: $("srAnnounce"),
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
let everStarted = false;
let lastVideoTime = -1;
const history = [];
let frames = 0;
let fpsStart = performance.now();
let showLandmarks = true;
let handVisible = null;
let addedUntil = 0;
let addedMsg = "";
let camActionMode = "start"; // "start" | "reload"
let toastTimer = 0;

const sentence = new SentenceBuilder({
  minConf: LOOSE ? 0 : 0.8,
  onChange: (text) => {
    els.sentence.value = text;
    els.sentence.scrollTop = els.sentence.scrollHeight;
    onTextChange();
  },
});
const speaker = new Speaker(els.voice, { onStateChange: setSpeaking });

// Custom dropdowns wrap the existing <select> elements, which stay the source of truth.
// Loaded dynamically so a missing or broken dropdown.js can never stop the app
// from starting: the native <select> elements keep working without it.
import("./dropdown.js")
  .then(({ Dropdown }) => {
    new Dropdown(els.modelSel, {
      title: () => "Recognition model",
      triggerIcon: "cpu",
      describe: (o) => ({ title: o.dataset.title || o.textContent, sub: o.dataset.sub, icon: o.dataset.icon }),
    });
    new Dropdown(els.voice, {
      title: (n) => `Voice · ${n} available`,
      triggerIcon: "volume",
      describe: (o) => {
        // speech.js labels each voice "Name (lang)"; split it for a two-line option.
        const m = /^(.*) \(([^()]+)\)$/.exec(o.textContent);
        if (!m) return { title: o.textContent, sub: "", badge: "··" };
        const [name, lang] = [m[1], m[2]];
        const [title, detail] = name.split(" - ");
        return { title: title.trim(), sub: detail ? `${detail} · ${lang}` : lang, badge: lang.split(/[-_]/)[0].toUpperCase() };
      },
    });
  })
  .catch((err) => console.error("Custom dropdowns unavailable; using the native selects.", err));

/* ------------------------------------------------------------------
   Small UI helpers
------------------------------------------------------------------ */
const ICON = (name) => `#i-${name}`;
const modelName = (m) => (m === "mobilenet" ? "MobileNetV2" : "Landmark MLP");
const backendName = () => ({ webgl: "WebGL", cpu: "CPU", wasm: "WASM" }[tf.getBackend()] || tf.getBackend());

function setStatus(msg, isError = false) {
  // Screen-reader status; errors are also shown as a toast.
  els.status.textContent = msg;
  if (isError) toast(msg, true);
}

function toast(msg, isError = false) {
  clearTimeout(toastTimer);
  els.toast.textContent = msg;
  els.toast.classList.toggle("error", isError);
  els.toast.classList.add("show");
  toastTimer = setTimeout(() => els.toast.classList.remove("show"), 2200);
}

// Screen-reader announcement (recognition commits, camera changes).
function announce(msg) {
  els.sr.textContent = "";
  setTimeout(() => (els.sr.textContent = msg), 30);
}

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

const camInner = document.querySelector(".cam-state-inner");

function setReadiness(state, text) {
  els.readiness.dataset.state = state;
  els.readinessText.textContent = text;
}

function updateReadiness() {
  if (!landmarker || !classifier) return;
  if (activeModel === "mlp" && classifier.isDemo) {
    setReadiness("demo", "Demo model: predictions are random");
  } else {
    setReadiness("ready", `Ready · ${modelName(activeModel)} · ${backendName()}`);
  }
  els.demo.hidden = !(activeModel === "mlp" && classifier.isDemo);
}

function setLoadStep(step, status) {
  const li = els.loadSteps.querySelector(`[data-step="${step}"]`);
  if (li) li.dataset.status = status;
}

function setStartButton(label, icon, disabled = false) {
  els.start.querySelector("span").textContent = label;
  els.start.querySelector("use").setAttribute("href", ICON(icon));
  els.start.disabled = disabled;
}

// Camera area states: loading | off | error | live
function setCamState(state, { icon = "camera", title = "", text = "", action = null, steps = false } = {}) {
  const changed = els.viewport.dataset.state !== state;
  els.viewport.dataset.state = state;
  if (changed && state !== "live" && !reduceMotion.matches) {
    camInner?.animate(
      [{ opacity: 0, transform: "translateY(8px)" }, { opacity: 1, transform: "none" }],
      { duration: 280, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)" }
    );
  }
  const live = state === "live";
  els.footText.textContent = live
    ? "Tracking 21 hand landmarks · Hold steady to confirm"
    : "Video is processed on this device and never uploaded.";
  els.footIcon.querySelector("use").setAttribute("href", ICON(live ? "landmarks" : "lock"));
  els.fps.classList.toggle("live", live);
  if (live) return;
  els.camIcon.querySelector("use").setAttribute("href", ICON(icon));
  els.camTitle.textContent = title;
  els.camText.textContent = text;
  els.loadSteps.hidden = !steps;
  els.camAction.hidden = !action;
  if (action) els.camAction.querySelector("span").textContent = action;
}

function showCameraOff() {
  camActionMode = "start";
  if (everStarted) {
    setCamState("off", {
      icon: "camera-off",
      title: "Camera paused",
      text: "Your translation is kept. Start the camera again to keep signing.",
      action: "Resume camera",
    });
  } else {
    setCamState("off", {
      icon: "camera",
      title: "Start the camera to begin",
      text: "Your browser will ask for camera access. The video is processed on this device and never uploaded.",
      action: "Start camera",
    });
  }
}

function showCameraError(err) {
  camActionMode = "start";
  const name = err?.name || err;
  const blocked = "Allow camera access for this site (the camera icon in the address bar), then try again.";
  const map = {
    insecure: ["Camera needs a secure page", "Open SignSpeak over https:// or http://localhost. Opening the file directly blocks the camera.", null],
    NotAllowedError: ["Camera access is blocked", blocked, "Try again"],
    SecurityError: ["Camera access is blocked", blocked, "Try again"],
    NotFoundError: ["No camera found", "Connect a camera to this device, then try again.", "Try again"],
    OverconstrainedError: ["That camera isn't available", "Pick another camera from the menu, or try again.", "Try again"],
    NotReadableError: ["The camera is busy", "Another app or tab may be using it. Close it, then try again.", "Try again"],
  };
  const [title, text, action] = map[name] || ["Couldn't start the camera", err?.message || String(err), "Try again"];
  setCamState("error", { icon: "alert", title, text, action });
  setStatus(title + "."); // already shown in the camera area
  announce(title);
}

/* ------------------------------------------------------------------
   Start-up
------------------------------------------------------------------ */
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
  let step = "tracker";
  try {
    if (!(await tf.setBackend("webgl"))) await tf.setBackend("cpu");
    await tf.ready();

    setLoadStep("tracker", "active");
    setStatus("Loading hand tracker…");
    const vision = await FilesetResolver.forVisionTasks(WASM_URL);
    try {
      landmarker = await createLandmarker(vision, "GPU");
    } catch (err) {
      console.warn("GPU hand tracking failed, using CPU.", err);
      landmarker = await createLandmarker(vision, "CPU");
    }
    setLoadStep("tracker", "done");

    step = "mlp";
    setLoadStep("mlp", "active");
    setStatus("Loading landmark model…");
    classifier = await loadClassifier();
    setLoadStep("mlp", "done");

    // MobileNetV2 is the default model. If it fails to load, fall back to the landmark MLP.
    step = "mobilenet";
    setLoadStep("mobilenet", "active");
    setStatus("Loading MobileNetV2…");
    try {
      mobilenet = await loadMobileNet();
      activeModel = "mobilenet";
      setLoadStep("mobilenet", "done");
    } catch (err) {
      console.warn("MobileNetV2 failed to load; using the landmark MLP.", err);
      activeModel = "mlp";
      setLoadStep("mobilenet", "failed");
    }
    els.modelSel.value = activeModel;
    drawer = new DrawingUtils(ctx);

    setStartButton("Start camera", "camera");
    showCameraOff();
    updateReadiness();
    setRecogIdle();
    setStatus(
      `${classifier.labels.length} classes · ${backendName()} backend` +
        (classifier.isDemo ? " · landmark model is a demo with random weights" : "") +
        (!mobilenet ? " · MobileNetV2 failed to load, using the landmark MLP" : "")
    );
  } catch (err) {
    console.error(err);
    setLoadStep(step, "failed");
    setReadiness("error", "Models failed to load");
    setStartButton("Unavailable", "alert", true);
    camActionMode = "reload";
    setCamState("error", {
      icon: "alert",
      title: "Couldn't load SignSpeak",
      text: `${err.message}. Check your internet connection, then reload the page.`,
      action: "Reload page",
      steps: true,
    });
    setStatus(`Failed to load: ${err.message}. See the console (F12) for details.`, true);
  }
}

/* ------------------------------------------------------------------
   Camera
------------------------------------------------------------------ */
// Real camera list; the switch button only appears when there is more than one.
let cameras = [];
let currentDeviceId = undefined;

async function listCameras(currentStream) {
  cameras = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  currentDeviceId = currentStream.getVideoTracks()[0]?.getSettings().deviceId;
  els.switchCam.hidden = cameras.length < 2;
  if (cameras.length > 1) {
    const next = nextCamera();
    const name = next?.label || "the next camera";
    els.switchCam.setAttribute("aria-label", `Switch to ${name}`);
    els.switchCam.title = `Switch to ${name}`;
  }
}

function nextCamera() {
  const i = cameras.findIndex((d) => d.deviceId === currentDeviceId);
  return cameras[(i + 1) % cameras.length];
}

async function startCamera(deviceId) {
  if (!landmarker) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    showCameraError("insecure");
    return;
  }
  stopCamera(true);
  setCamState("loading", {
    icon: "camera",
    title: "Starting the camera…",
    text: "If your browser asks, allow camera access.",
  });
  setStartButton("Starting…", "camera", true);

  const size = { width: { ideal: 640 }, height: { ideal: 480 } };
  const constraints = {
    audio: false,
    video: deviceId ? { deviceId: { exact: deviceId }, ...size } : { facingMode: "user", ...size },
  };
  try {
    stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    console.warn(err);
    stopCamera(true);
    setStartButton("Start camera", "camera");
    showCameraError(err);
    return;
  }
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  els.frame.style.setProperty("--ar", (video.videoWidth / video.videoHeight).toFixed(4));
  await listCameras(stream);

  // A rear camera should not be mirrored; a front camera should.
  const facing = stream.getVideoTracks()[0]?.getSettings().facingMode;
  if (facing === "environment") setMirror(false);
  else if (facing === "user") setMirror(true);

  running = true;
  everStarted = true;
  lastVideoTime = -1;
  handVisible = null;
  frames = 0;
  fpsStart = performance.now();
  setCamState("live");
  setStartButton("Stop camera", "camera-off");
  setStatus("Camera on. Sign a letter with one hand, palm facing the camera.");
  announce("Camera on.");
  requestAnimationFrame(loop);
}

// silent = true when restarting (no "paused" screen in between).
function stopCamera(silent = false) {
  const wasRunning = running;
  running = false;
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  history.length = 0;
  sentence.update(null, 0);
  els.fps.textContent = "-- FPS";
  els.handHint.hidden = true;
  if (silent) return;
  setStartButton("Start camera", "camera");
  showCameraOff();
  setRecogIdle();
  if (wasRunning) {
    setStatus("Camera off. Your translation is kept.");
    announce("Camera off.");
  }
}

function setMirror(on) {
  els.stage.classList.toggle("mirrored", on);
  els.mirror.setAttribute("aria-pressed", String(on));
}

/* ------------------------------------------------------------------
   Prediction loop (pipeline unchanged)
------------------------------------------------------------------ */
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
      if (showLandmarks) {
        drawer.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: "rgba(13, 148, 136, 0.9)", lineWidth: 3 });
        drawer.drawLandmarks(lm, { color: "#0D9488", fillColor: "#FFFFFF", lineWidth: 2, radius: 3.5 });
      }
      setHandVisible(true);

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
      setHandVisible(false);
      resetPrediction();
    }
    countFps();
  }
  requestAnimationFrame(loop);
}

/* ------------------------------------------------------------------
   Recognition display
------------------------------------------------------------------ */
const STATES = {
  loading: ["dots", "Loading"],
  idle: ["dots", "Camera off"],
  searching: ["hand", "Looking for a hand"],
  uncertain: ["alert", "Low confidence"],
  nothing: ["dots", "No sign"],
  holding: ["hand", "Hold steady"],
  repeat: ["check", "Already added"],
  added: ["check", "Added"],
};
const shown = {}; // last values written, to avoid needless DOM work every frame

function put(key, value, apply) {
  if (shown[key] === value) return;
  shown[key] = value;
  apply(value);
}

function setRecogState(state) {
  put("state", state, (s) => {
    els.recog.dataset.state = s;
    const [icon, text] = STATES[s];
    els.stateIcon.setAttribute("href", ICON(icon));
    els.stateText.textContent = text;
  });
}

function setGlyph(label) {
  put("glyph", label, (l) => {
    els.letter.textContent = l;
    els.letter.classList.toggle("long", l.length > 1);
    // A new sign slides in. Web Animations avoid a forced layout; skipped for reduced motion.
    if (!reduceMotion.matches && l !== "–") {
      els.letter.animate(
        [{ opacity: 0.25, transform: "translateY(6px) scale(0.94)" }, { opacity: 1, transform: "none" }],
        { duration: 200, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)" }
      );
    }
    els.signKind.textContent =
      l === "–" ? "ASL alphabet" : l === "space" ? "Space" : l === "del" ? "Delete" : l === "nothing" ? "No sign" : "Letter · ASL";
  });
}

function setRing(progress) {
  put("ring", progress, (p) => {
    els.ringArc.style.strokeDashoffset = String(RING_LEN * (1 - p));
    els.ringArc.style.opacity = p > 0 ? "1" : "0"; // a round cap would leave a dot at 0
    els.holdLabel.textContent = p >= 1 ? "Done" : p > 0 ? `${Math.round(p * 100)}%` : "hold";
  });
}

function setConfidence(conf) {
  const pct = conf == null ? null : Math.round(conf * 100);
  put("conf", pct, (p) => {
    const high = p != null && p >= sentence.minConf * 100;
    els.confFill.style.width = `${p ?? 0}%`;
    els.confText.textContent = p == null ? "—" : `${p}%`;
    els.confTrack.classList.toggle("high", high);
    els.confChip.hidden = p == null;
    els.confChip.classList.toggle("low", !high);
    els.confChipVal.textContent = p == null ? "—" : `${p}%`;
  });
}

function setHint(text) {
  put("hint", text, (t) => (els.predLabel.textContent = t));
}

function setHandVisible(on) {
  if (handVisible === on) return;
  handVisible = on;
  els.handHint.hidden = on;
}

function showPrediction(label, conf, progress) {
  const now = performance.now();
  if (progress === 1 && label !== "nothing") onCommitted(label, now);

  setGlyph(label);
  setConfidence(conf);

  if (now < addedUntil) {
    setRecogState("added");
    setRing(1);
    setHint(addedMsg);
  } else if (conf < sentence.minConf) {
    setRecogState("uncertain");
    setRing(0);
    setHint("Not sure yet. Adjust your hand shape or lighting.");
  } else if (label === "nothing") {
    setRecogState("nothing");
    setRing(0);
    setHint("No sign detected. Make a letter shape.");
  } else if (label === sentence.lastCommitted) {
    setRecogState("repeat");
    setRing(0);
    setHint("To repeat it, lower your hand or sign another letter.");
  } else {
    setRecogState("holding");
    setRing(progress);
    setHint("Hold steady to add it.");
  }
}

function onCommitted(label, now) {
  addedUntil = now + ADDED_MS;
  addedMsg = label === "space" ? "Added a space." : label === "del" ? "Deleted the last character." : `Added “${label}”.`;
  announce(addedMsg);
  const box = els.sentence.parentElement;
  box.classList.remove("flash");
  void box.offsetWidth; // restart the animation
  box.classList.add("flash");
}

function resetPrediction() {
  if (performance.now() < addedUntil) return; // let the confirmation finish
  setGlyph("–");
  setConfidence(null);
  setRing(0);
  setRecogState("searching");
  setHint("Show one hand, palm toward the camera.");
}

function setRecogIdle() {
  addedUntil = 0;
  setGlyph("–");
  setConfidence(null);
  setRing(0);
  setRecogState(landmarker ? "idle" : "loading");
  setHint(landmarker ? "Start the camera to begin." : "Loading models…");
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

/* ------------------------------------------------------------------
   Translation, speech and export
------------------------------------------------------------------ */
function onTextChange() {
  const text = sentence.text;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const chars = text.length;
  els.counts.textContent = `${words} ${words === 1 ? "word" : "words"} · ${chars} ${chars === 1 ? "char" : "chars"}`;
  const empty = text.length === 0;
  const blank = !text.trim();
  els.back.disabled = empty;
  els.clear.disabled = empty;
  els.copy.disabled = blank;
  els.download.disabled = blank;
  els.speak.disabled = blank || !speaker.supported;
  updateSpeechStatus();
}

// Real speech state: unavailable / empty / ready / speaking.
function updateSpeechStatus() {
  const state = !speaker.supported ? "unavailable" : speaker.speaking ? "speaking" : sentence.text.trim() ? "ready" : "empty";
  const text = { unavailable: "Speech unavailable", speaking: "Speaking…", ready: "Ready for speech", empty: "Nothing to speak yet" }[state];
  els.speechStatus.dataset.state = state;
  els.speechStatus.textContent = text;
}

function setSpeaking(on) {
  els.speak.classList.toggle("speaking", on);
  els.speakLabel.textContent = on ? "Speaking…" : "Speak Aloud";
  els.stop.hidden = !on;
  els.copy.hidden = on; // Stop takes Copy's place while speaking
  updateSpeechStatus();
}

function speak() {
  if (!speaker.supported) return;
  if (!sentence.text.trim()) {
    toast("Nothing to speak yet. Sign or type some text first.");
    return;
  }
  speaker.speak(sentence.text);
}

async function copyText() {
  if (!sentence.text.trim()) return;
  try {
    await navigator.clipboard.writeText(sentence.text);
    toast("Copied to clipboard.");
  } catch {
    toast("Copy failed. Select the text and press Ctrl+C.", true);
  }
}

function downloadTranscript() {
  const text = sentence.text;
  if (!text.trim()) return;
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const stamp = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}`;
  const body = [
    "SignSpeak transcript",
    `Saved: ${now.toLocaleString()}`,
    "Sign language: ASL fingerspelling",
    `Model in use: ${modelName(activeModel)}`,
    "",
    text,
    "",
  ].join("\n");
  const url = URL.createObjectURL(new Blob([body], { type: "text/plain;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = `signspeak-transcript-${stamp}.txt`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast("Transcript downloaded.");
}

/* ------------------------------------------------------------------
   Theme and guide
------------------------------------------------------------------ */
function applyTheme(theme, animate = false) {
  const root = document.documentElement;
  if (animate && !reduceMotion.matches) {
    root.classList.add("theme-anim");
    clearTimeout(applyTheme.timer);
    applyTheme.timer = setTimeout(() => root.classList.remove("theme-anim"), 360);
  }
  root.dataset.theme = theme;
  els.theme.setAttribute("aria-pressed", String(theme === "dark"));
  document.querySelector('meta[name="theme-color"]').setAttribute("content", theme === "dark" ? "#0B1120" : "#F8FAFC");
}

function buildAlphabet() {
  els.alphabet.innerHTML = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    .split("")
    .map((l) => (l === "J" || l === "Z" ? `<li class="motion" aria-label="${l}, needs motion, not reliably recognized">${l}</li>` : `<li>${l}</li>`))
    .join("");
}

/* ------------------------------------------------------------------
   Sign-language menu (header). The options come from the markup; ASL is
   the only language the models recognize, so it is the only option.
------------------------------------------------------------------ */
function setupLanguageMenu() {
  const btn = $("langBtn");
  const pop = $("langPop");
  const list = $("langList");
  const label = $("langText");
  const options = () => [...list.querySelectorAll('[role="option"]')];
  let active = 0;

  const setActive = (i) => {
    const opts = options();
    active = (i + opts.length) % opts.length;
    opts.forEach((o, j) => o.classList.toggle("active", j === active));
    list.setAttribute("aria-activedescendant", opts[active].id);
  };
  const open = () => {
    pop.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    setActive(Math.max(0, options().findIndex((o) => o.getAttribute("aria-selected") === "true")));
    list.focus();
  };
  const close = (returnFocus = true) => {
    if (pop.hidden) return;
    pop.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    if (returnFocus) btn.focus();
  };
  const choose = (opt) => {
    options().forEach((o) => o.setAttribute("aria-selected", String(o === opt)));
    const { short, long } = opt.dataset;
    label.innerHTML = "";
    label.append(short, " ");
    const longEl = document.createElement("span");
    longEl.className = "lang-long";
    longEl.textContent = `· ${long}`;
    label.append(longEl);
    btn.setAttribute("aria-label", `Sign language: ${short}, ${opt.querySelector(".lang-option-text span").textContent}`);
    announce(`${short} selected.`);
    close();
  };

  btn.addEventListener("click", () => (pop.hidden ? open() : close()));
  btn.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      open();
    }
  });
  list.addEventListener("click", (e) => {
    const opt = e.target.closest('[role="option"]');
    if (opt) choose(opt);
  });
  list.addEventListener("mousemove", (e) => {
    const i = options().indexOf(e.target.closest('[role="option"]'));
    if (i >= 0 && i !== active) setActive(i);
  });
  list.addEventListener("keydown", (e) => {
    const n = options().length;
    if (e.key === "ArrowDown") setActive(active + 1);
    else if (e.key === "ArrowUp") setActive(active - 1);
    else if (e.key === "Home") setActive(0);
    else if (e.key === "End") setActive(n - 1);
    else if (e.key === "Enter" || e.key === " ") choose(options()[active]);
    else if (e.key === "Escape") close();
    else if (e.key === "Tab") return close(false);
    else return;
    e.preventDefault();
  });
  document.addEventListener("pointerdown", (e) => {
    if (!pop.hidden && !e.target.closest("#langMenu")) close(false);
  });
}

/* ------------------------------------------------------------------
   Events
------------------------------------------------------------------ */
// Mouse clicks drop focus so the Space shortcut doesn't press the button again.
// Keyboard activation (detail === 0) keeps focus where the user put it.
function onButton(el, fn) {
  el.addEventListener("click", (e) => {
    fn();
    if (e.detail > 0) e.currentTarget.blur();
  });
}

onButton(els.start, () => (running ? stopCamera() : startCamera(currentDeviceId)));
onButton(els.camAction, () => (camActionMode === "reload" ? location.reload() : startCamera(currentDeviceId)));
onButton(els.switchCam, () => {
  const next = nextCamera();
  if (next) startCamera(next.deviceId);
});
onButton(els.space, () => sentence.space());
onButton(els.back, () => sentence.backspace());
onButton(els.clear, () => {
  sentence.clear();
  announce("Translation cleared.");
});
onButton(els.speak, speak);
onButton(els.stop, () => speaker.stop());
onButton(els.copy, copyText);
onButton(els.download, downloadTranscript);
onButton(els.mirror, () => setMirror(els.mirror.getAttribute("aria-pressed") !== "true"));
onButton(els.landmarks, () => {
  showLandmarks = !showLandmarks;
  els.landmarks.setAttribute("aria-checked", String(showLandmarks));
  canvas.classList.toggle("off", !showLandmarks);
});
onButton(els.theme, () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(next, true);
  try { localStorage.setItem("signspeak-theme", next); } catch {}
});
els.guideBtn.addEventListener("click", () => els.guide.showModal());
setupLanguageMenu();
els.guideClose.addEventListener("click", () => els.guide.close());
els.guide.addEventListener("click", (e) => {
  if (e.target === els.guide) els.guide.close(); // click on the backdrop
});

els.modelSel.addEventListener("change", async () => {
  const want = els.modelSel.value;
  if (want === "mobilenet" && !mobilenet) {
    setStatus("Loading MobileNetV2 (about 4.6 MB)…");
    setReadiness("loading", "Loading MobileNetV2…");
    els.modelSel.disabled = true;
    try {
      mobilenet = await loadMobileNet();
    } catch (err) {
      console.error(err);
      setStatus(`Could not load MobileNetV2: ${err.message}`, true);
      els.modelSel.value = "mlp";
      activeModel = "mlp";
      els.modelSel.disabled = false;
      updateReadiness();
      return;
    }
    els.modelSel.disabled = false;
  }
  activeModel = want;
  history.length = 0;
  if (running) resetPrediction();
  updateReadiness();
  setStatus(want === "mobilenet" ? "Using MobileNetV2 (image model)." : "Using the landmark MLP (light model).");
  toast(`Switched to ${modelName(want)}.`);
});
els.sentence.addEventListener("input", () => {
  sentence.setText(els.sentence.value);
  onTextChange();
});

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || els.guide.open) return;
  const tag = e.target.tagName;
  if (["TEXTAREA", "SELECT", "INPUT", "BUTTON", "A"].includes(tag) || e.target.isContentEditable) return;
  if (e.target.closest?.("#langMenu")) return; // the language menu handles its own keys
  if (e.code === "Space") {
    e.preventDefault();
    sentence.space();
  } else if (e.code === "Backspace") {
    e.preventDefault();
    sentence.backspace();
  } else if (e.code === "Enter") {
    e.preventDefault();
    speak();
  }
});

/* ------------------------------------------------------------------
   Boot
------------------------------------------------------------------ */
applyTheme(document.documentElement.dataset.theme === "dark" ? "dark" : "light");
els.confThreshold.style.left = `${sentence.minConf * 100}%`;
els.confThreshold.hidden = sentence.minConf <= 0;
buildAlphabet();
onTextChange();
setRecogIdle();
if (!speaker.supported) {
  els.speechNote.hidden = false;
  els.speechNote.textContent = "Speech isn't available in this browser. You can still copy or download the text.";
}
init();
