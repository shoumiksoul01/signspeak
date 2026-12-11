# 02. Interface Contract (read this together)

This file is the agreement between the **model side (Taieba)** and the **web side**. If both follow it exactly, the real model drops into the website with zero code changes. If either side changes something here, tell the other person immediately.

## 1. Folder and file names

Taieba delivers one folder. The web teammate puts it in the website as `models/mlp/`:

```text
models/mlp/
├── model.json            # from tensorflowjs_converter
├── group1-shard1of1.bin  # weights (may be several .bin files; keep them all)
├── labels.json           # class names, in model output order
└── test_samples.json     # 10+ samples for the match test (see section 5)
```

The website loads everything with **relative paths** (`./models/mlp/model.json`), because GitHub Pages serves the site from a subfolder.

## 2. Class labels

`labels.json` is a JSON array. Its order is the order of the model's output neurons. With the Kaggle ASL Alphabet dataset (folders sorted alphabetically), it is:

```json
["A","B","C","D","E","F","G","H","I","J","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y","Z","del","nothing","space"]
```

- The website **always reads labels from this file**; it never hardcodes the order.
- The model output size must equal the number of labels (29).
- `nothing` has no hand in its images, so it usually gets no training samples. That's fine: keep the 29 outputs anyway. When no hand is visible, the website doesn't call the model at all.

## 3. Model input: 63 normalized numbers

One hand = 21 landmarks x (x, y, z) = 63 numbers. Both sides compute them **identically**:

1. Get the 21 landmarks from MediaPipe Hands (normalized coordinates: x and y in 0..1).
2. **Convert to pixel units** so the image's aspect ratio doesn't distort the hand shape:
   `x = x * width`, `y = y * height`, `z = z * width`
   (Kaggle images are 200x200; a webcam is usually 640x480. Without this step, the same hand looks squashed on the webcam and accuracy drops.)
3. If MediaPipe's handedness label is **"Left"**, mirror it: `x = -x` for all 21 points.
4. Subtract the wrist (landmark 0) from every point (x, y and z).
5. `scale` = the largest 2D distance `sqrt(x² + y²)` of any point from the wrist. If `scale` is 0, use 1.
6. Divide every x, y, z by `scale`.
7. Flatten in this order: `[x0, y0, z0, x1, y1, z1, ..., x20, y20, z20]`.

Both sides feed MediaPipe the **unmirrored** image (Kaggle images as they are; the webcam frame as it comes from the camera). The website mirrors the video **only visually** with CSS. This keeps the handedness labels consistent between training and the browser.

### Python reference (Taieba's side)

```python
import numpy as np

def normalize(landmarks, is_left, width, height):
    """landmarks: 21 MediaPipe landmarks with .x .y .z (normalized). Returns (63,) float32."""
    pts = np.array([[p.x * width, p.y * height, p.z * width] for p in landmarks], dtype=np.float32)
    if is_left:
        pts[:, 0] = -pts[:, 0]
    pts -= pts[0]
    scale = float(np.max(np.linalg.norm(pts[:, :2], axis=1)))
    if scale == 0:
        scale = 1.0
    return (pts / scale).flatten()

# With the legacy MediaPipe Python API:
# hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
# res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
# lm = res.multi_hand_landmarks[0].landmark
# is_left = res.multi_handedness[0].classification[0].label == "Left"
# feats = normalize(lm, is_left, img.shape[1], img.shape[0])
```

### JavaScript reference (web side)

This is `js/normalize.js` from the build guide:

```js
export function normalize(landmarks, isLeft, width, height) {
  const pts = landmarks.map((p) => [p.x * width, p.y * height, p.z * width]);
  if (isLeft) for (const p of pts) p[0] = -p[0];
  const [wx, wy, wz] = pts[0];
  const rel = pts.map(([x, y, z]) => [x - wx, y - wy, z - wz]);
  let scale = 0;
  for (const [x, y] of rel) scale = Math.max(scale, Math.hypot(x, y));
  if (scale === 0) scale = 1;
  const out = new Float32Array(63);
  rel.forEach(([x, y, z], i) => {
    out[i * 3] = x / scale;
    out[i * 3 + 1] = y / scale;
    out[i * 3 + 2] = z / scale;
  });
  return out;
}
```

## 4. Model output

A softmax vector of length 29, in `labels.json` order. The website takes the average of the last 5 outputs, then the highest class.

### How Taieba exports it

Train and save with **TensorFlow 2.15** (Keras 2) as `.h5`. Newer Keras 3 files often fail to convert.

```bash
pip install tensorflow==2.15.* tensorflowjs==4.17.*
tensorflowjs_converter --input_format=keras mlp_best.h5 models/mlp/
```

This produces a **layers model**, which the website loads with `tf.loadLayersModel`. Don't use `--input_format=tf_saved_model` (that makes a graph model, which needs different loading code).

Model architecture rule: input shape `(63,)`, output `Dense(29, activation="softmax")`. No Lambda layers or custom layers.

## 5. `test_samples.json` (the match test)

This proves that the browser gets the same answer as Python. Taieba makes it from 10 or more Kaggle test images (a few different letters, both hands if possible):

```python
import json
samples = []
for img_path, label in chosen_images:            # 10-20 images
    img = cv2.imread(img_path)
    res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_hand_landmarks:
        continue
    lm = res.multi_hand_landmarks[0].landmark
    is_left = res.multi_handedness[0].classification[0].label == "Left"
    h, w = img.shape[:2]
    feats = normalize(lm, is_left, w, h)
    probs = model.predict(feats[None], verbose=0)[0]
    samples.append({
        "label": label,
        "landmarks": [[p.x, p.y, p.z] for p in lm],
        "is_left": is_left,
        "width": w,
        "height": h,
        "features": feats.tolist(),
        "python_pred": labels[int(np.argmax(probs))],
        "python_conf": float(np.max(probs)),
    })
json.dump(samples, open("models/mlp/test_samples.json", "w"))
```

The website's `test.html` checks two things for every sample:

1. **Normalization match:** the JS `normalize()` of `landmarks` equals `features` (max difference < 0.0001).
2. **Model match:** the browser's prediction equals `python_pred`.

Both must pass before the demo.

## 6. Optional second model (only if time allows)

If MobileNetV2 is converted too, it goes in `models/mobilenet/` with its own `labels.json`. Input: a 128x128x3 hand crop with raw 0-255 pixel values (the rescaling is a layer inside the model). The demo runs on the MLP either way; the MobileNetV2 numbers go in the report's comparison table.
