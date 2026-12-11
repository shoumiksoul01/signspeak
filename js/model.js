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
