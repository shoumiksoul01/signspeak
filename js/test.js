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
           : "See docs/04_TESTING.md, section 'If the match test fails'.");
}

run().catch((err) => {
  console.error(err);
  summary.innerHTML = `<span class="fail">Error: ${err.message}</span>`;
});
