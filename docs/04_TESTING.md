# 04. Testing

Run these checks on Saturday, after the real model is in `models/mlp/`. Keep the console open (F12) the whole time.

## 1. Match test (most important)

Open `http://127.0.0.1:5500/test.html`.

- **All PASS:** the browser and Python agree. Move on.
- **Any FAIL:** don't demo until it's fixed. Use the table below.

### If the match test fails

| What you see | Likely cause | Fix |
| --- | --- | --- |
| "No real model found" | Files aren't in `models/mlp/`, or `model.json` was renamed | Check the folder; names must be exactly `model.json`, `labels.json` |
| Console: `404` for a `.bin` file | A weight shard is missing | Copy **all** `.bin` files Taieba sent |
| Console: "Unknown layer" or "className" error | Converted from Keras 3, or the model has a custom/Lambda layer | Taieba re-saves with TF 2.15 as `.h5` and converts again |
| Console: "Model has N outputs but labels.json has M labels" | Labels file doesn't match the model | Taieba re-sends a matching `labels.json` |
| Normalization diff is red (≥ 0.0001) | `normalize.js` and her Python `normalize()` differ | Compare both line by line against `02_INTERFACE_CONTRACT.md` |
| Normalization diff is green, but predictions differ | Wrong `labels.json` order, or she sent an old model | Ask her for the files from the same training run |

## 2. Live checks

Tick each one:

- [ ] DEMO MODEL badge is gone.
- [ ] The hand skeleton follows your hand closely.
- [ ] **Right hand:** sign A, B, C, L, V, Y. Each shows the right letter most of the time.
- [ ] **Left hand:** sign the same letters. If the right hand works and the left doesn't, the mirroring differs between Python and JS. Tell Taieba; the fix is in `normalize` on both sides.
- [ ] Holding a letter fills the ring and adds the letter once (not twice).
- [ ] Holding the same letter after it's added doesn't add it again. Removing your hand and signing it again does.
- [ ] Space, Backspace, Clear, Copy and Speak buttons work.
- [ ] Keyboard Space, Backspace and Enter work (click on an empty part of the page first).
- [ ] Removing the hand shows "Show your hand".
- [ ] FPS is 15 or more. If it's lower, close other tabs; if still low, see section 4.
- [ ] No red errors in the console after 2 minutes of use.

### Memory check

In the console, run this twice, one minute apart, with the camera on:

```js
tf.memory().numTensors
```

The number should stay about the same. If it keeps growing, a tensor isn't being disposed: check that `predict()` in `model.js` is unchanged.

## 3. Letters that are expected to be weak

These are limitations to mention in the report, not bugs:

- **J and Z** involve motion, and the model sees one frame at a time.
- **M, N, S, T, A** are all closed-fist shapes with small differences.
- **U, V, R, K** and **G, H** look alike from some angles.
- Accuracy drops in dim light or when the hand is partly outside the frame.

Tips for the demo: good lighting, plain background, hand fully in frame, palm toward the camera, about 50-70 cm from the webcam.

## 4. If it's slow

1. Check the backend: in the console, `tf.getBackend()` should say `webgl`. If it says `cpu`, the laptop's GPU drivers are blocking WebGL; try Chrome instead of Edge or the reverse.
2. Lower the camera resolution: in `app.js`, change `ideal: 640` and `ideal: 480` to `ideal: 480` and `ideal: 360`.
3. Run the demo on the faster laptop.

## 5. Browsers

- [ ] Chrome (main)
- [ ] Edge
- [ ] Firefox (optional)
- [ ] Phone, using the live GitHub Pages link (needs HTTPS, so test after deployment)

Next: [05_DEPLOYMENT.md](05_DEPLOYMENT.md)
