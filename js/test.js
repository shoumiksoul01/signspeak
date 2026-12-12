import { normalize } from "./normalize.js";
import { loadClassifier, loadMobileNet } from "./model.js";
import { computeCropBox } from "./crop.js";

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
           : "See docs/04_TESTING.md, section 'If the match test fails'.");
}

run().catch((err) => {
  console.error(err);
  summary.innerHTML = `<span class="fail">Error: ${err.message}</span>`;
});

// ---- MobileNetV2 (optional second model) ----
const summary2 = document.getElementById("summary2");
const rows2 = document.getElementById("rows2");

function loadImage(b64) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("could not decode a sample image"));
    img.src = "data:image/png;base64," + b64;
  });
}

async function runMobile() {
  const res = await fetch("./models/mobilenet/test_samples.json");
  if (!res.ok) {
    summary2.textContent = "No MobileNetV2 files in models/mobilenet/ (optional).";
    return;
  }
  const samples = await res.json();
  const mob = await loadMobileNet();
  const argmax = (p) => p.reduce((b, v, i) => (v > p[b] ? i : b), 0);

  let passed = 0;
  for (const [i, s] of samples.entries()) {
    const img = await loadImage(s.image_png_b64);
    const landmarks = s.landmarks.map(([x, y, z]) => ({ x, y, z }));
    const box = computeCropBox(landmarks, s.width, s.height);
    let boxDiff = 0;
    for (let k = 0; k < 4; k++) boxDiff = Math.max(boxDiff, Math.abs(box[k] - s.crop_box[k]));

    const crop = mob.cropFrame(img, box);
    let cropDiff = 0;
    for (let k = 0; k < crop.length; k++) cropDiff = Math.max(cropDiff, Math.abs(crop[k] - s.input[k]));

    const fromInput = mob.labels[argmax(mob.predictInput(s.input))];
    const fromFrame = mob.labels[argmax(mob.predictFrame(img, box))];

    const boxOk = boxDiff < 1e-4;
    const cropOk = cropDiff < 2;
    const predOk = fromInput === s.python_pred && fromFrame === s.python_pred;
    const ok = boxOk && cropOk && predOk;
    if (ok) passed++;

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${i + 1}</td>
      <td>${s.label}</td>
      <td>${s.python_pred}</td>
      <td>${fromFrame}</td>
      <td class="${boxOk ? "pass" : "fail"}">${boxDiff.toExponential(2)}</td>
      <td class="${cropOk ? "pass" : "fail"}">${cropDiff.toFixed(3)}</td>
      <td class="${ok ? "pass" : "fail"}">${ok ? "PASS" : "FAIL"}</td>`;
    rows2.appendChild(tr);
  }
  const allOk = passed === samples.length;
  summary2.innerHTML = `<span class="${allOk ? "pass" : "fail"}">${passed} / ${samples.length} samples match.</span>`;
}

runMobile().catch((err) => {
  console.error(err);
  summary2.innerHTML = `<span class="fail">MobileNetV2 test error: ${err.message}</span>`;
});
