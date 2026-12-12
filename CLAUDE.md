# CLAUDE.md: SignSpeak project context (for any teammate)

Read this first. It is the full state of the project as of Sat 12 Dec 2026, 16:15 (Dhaka). The evaluation is **Sunday 13 Dec 2026**. Anyone on the team, or any Claude session working for them, can start from here.

## What this project is

SignSpeak recognizes American Sign Language (ASL) alphabet letters from a webcam and turns them into text and speech, **entirely in the browser** (no server, video never uploaded). It is a Deep Learning Lab project at CUET.

- Live site: https://shoumiksoul01.github.io/signspeak/
- Match test page: https://shoumiksoul01.github.io/signspeak/test.html
- Repo: https://github.com/shoumiksoul01/signspeak (public, GitHub Pages from `main`, folder `/`)

People:
- **Shoumik**: built the web side and owns the repo, the report doc and the GitHub Pages settings.
- **Taieba**: ML side. Trains the models in Python on her own PC and sends TensorFlow.js files. Owns slides 5 to 8.
- **Maliha**: continues the web side with Shoumik.
- Anyone else: ask Shoumik to add you as a collaborator (repo Settings > Collaborators).

## How the system works

Plain static site: HTML, CSS, JavaScript ES modules. **No build step, no npm, no bundler.** Libraries load from jsDelivr (TensorFlow.js 4.22.0, MediaPipe Tasks Vision 0.10.14).

Pipeline in the browser: webcam frame -> MediaPipe HandLandmarker (21 points) -> one of two models -> softmax over 29 classes -> average of the last 5 outputs -> sentence builder -> text and browser text-to-speech.

- **Landmark MLP:** landmarks -> `js/normalize.js` (63 numbers) -> `models/mlp/`.
- **MobileNetV2:** landmarks -> hand box (`js/crop.js`) -> `tf.image.cropAndResize` to 128x128 -> `models/mobilenet/`.

```text
index.html, test.html, css/style.css
js/app.js        camera, hand tracking, prediction loop, UI, model dropdown
js/model.js      loads the MLP (random DEMO model if missing) and MobileNetV2
js/normalize.js  landmark normalization. MUST match Taieba's Python
js/crop.js       hand crop box for MobileNetV2 (must match her training crop)
js/sentence.js   stable predictions -> text (12 steady frames, >= 80% confidence, 0.8 s cooldown)
js/speech.js     text-to-speech
js/test.js       logic for test.html (Python-vs-browser match tests for both models)
models/mlp/      model.json, group1-shard1of1.bin, labels.json, test_samples.json
models/mobilenet/ model.json, 2 .bin shards, labels.json, test_samples.json (6 MB, only fetched by test.html)
docs/            the original guides (00 to 08). Start with docs/02_INTERFACE_CONTRACT.md
```

## The interface contract (do not change without telling Taieba)

Full text: `docs/02_INTERFACE_CONTRACT.md`. Short version:
- `labels.json` is 29 classes in model output order: A to Z, then `del`, `nothing`, `space`. The site always reads labels from the file.
- MLP input is Float32 `[1, 63]`. Normalization: landmarks to pixel units (`x*width`, `y*height`, `z*width`); if MediaPipe handedness is "Left", `x = -x`; subtract the wrist (landmark 0); divide by the largest 2D distance from the wrist (1 if 0); flatten as `[x0, y0, z0, ...]`.
- MobileNetV2 input is `[1, 128, 128, 3]`, raw 0 to 255 RGB (rescaling is inside the model). Crop: square box, side = 1.5 x the larger side of the landmark bounding box (pixels), centered on it, given as `[y1, x1, y2, x2]` normalized, bilinear, zero fill outside the frame, no flip.
- MediaPipe gets the UNMIRRORED video frame. The video is mirrored only with CSS.
- Output is softmax `[1, 29]`. Models are TensorFlow.js **layers models** (`tf.loadLayersModel`), no Lambda or custom layers.

If `normalize.js`, `crop.js` or the model files change, `test.html` must show all PASS before any demo.

## Current status (verified)

Done:
- Site built from `docs/03_BUILD_GUIDE.md` and deployed on GitHub Pages.
- Both models are live: Taieba's landmark MLP (Dense 256, BN, ReLU, Dropout, Dense 128, BN, ReLU, Dropout, Dense 64, Dense 29 softmax; 245 KB) and her MobileNetV2 hand-crop model (4.7 MB, float16).
- Match tests: MLP **53/53** PASS (normalization diff about 1e-6); MobileNetV2 **16/16** PASS (box diff < 1e-6, crop diff 0.016 on a 0 to 255 scale). Run in Node with TensorFlow.js 4.22 and in headless Chrome, and Shoumik saw both tables all PASS on the live `test.html`.
- Camera and hand tracking worked live at about 25 FPS on Shoumik's laptop (checked before MobileNetV2 became default).
- Fixed a CSS bug: the `hidden` attribute was overridden, so "Camera is off" showed over the live video. Fixed with `[hidden] { display: none !important; }`.
- Results table in `index.html` is filled with the Kaggle numbers below.
- Report sections (introduction, related work, system design, screenshot checklist, limitations) are drafted in a Claude doc: "SignSpeak report: web sections". Ask Shoumik to share it.

## Model results (from Taieba's CSV)

Same 2,998 held-out Kaggle test hands for both, 27 classes in the test set:

| Model | Accuracy | Macro-F1 | Size |
| --- | --- | --- | --- |
| Landmark MLP | 96.96% | 0.925 | 245 KB |
| MobileNetV2 (hand crops, on the site) | 95.00% | 0.887 | 4.7 MB |
| MobileNetV2 (whole image, first version, not used) | 83.34% | 0.828 | n/a |

- **Own-webcam accuracy is not measured for any model.** Taieba has not collected webcam photos yet.
- MobileNetV2 most confused pairs: V as K (43), R as K (23), K as V (19), R as U (15), N as M (9).
- Kaggle numbers likely overestimate real use (few signers, near-duplicate frames). Say so in the report.

**Which model is the default?** The site uses **MobileNetV2 by default** because Shoumik found it more reliable in informal live webcam tests. That is an impression, not a measurement, and it goes against the Kaggle numbers. State it that way in the report and slides. It is chosen at start-up and falls back to the MLP if it fails to load. The MLP is selectable in the "Model" dropdown next to the camera picker. The page loads both models at start. If MobileNetV2 is slow (under about 15 FPS) on the demo laptop, make the MLP the default again: change `activeModel` in `js/app.js` and the `selected` option in `index.html`.

## What to do next (in priority order)

1. **Get set up.** Ask Shoumik for collaborator access, clone the repo, run `git config user.name` and `git config user.email`, and commit and push as your own GitHub account.
2. **Run it locally.** `python3 -m http.server 5500` from the repo root, then open http://localhost:5500. Never open `index.html` through `file://` (camera and model loading break).
3. **Live checks** (not yet verified by hand with MobileNetV2 as default). With the camera on, sign A, B, C, L, V, Y with the right hand, then the left, for each model. If one hand is wrong, the mirroring differs between Python and JS: tell Taieba, because the fix goes in `normalize` on both sides. Hold one letter and confirm it is added once. Check Space, Backspace, Clear, Copy and Speak. Check there are no red console errors after 2 minutes. Check `tf.memory().numTensors` stays flat. Try a phone on the live link.
4. **Webcam tally for the Results table.** About 10 letters, 5 seconds each, per model, counting correct commits. Also try a messy background and dim light. Fill the "Not measured yet" cells in `index.html` and keep the report wording the same. Or get Taieba's webcam photos and score both models.
5. **Measure for the report:** FPS on the demo laptop, page load time, model sizes. Fill the TBD cells in the report's system-design table.
6. **Screenshots and backup video** (list in `docs/06_REPORT_AND_SLIDES.md` and in the report doc): hero, translator with a high-confidence letter, ring half-filled, a finished word, `test.html` all PASS, DevTools Network tab showing no uploads, GitHub repo and Pages settings. Record a 30 to 60 second screen video of spelling a word and pressing Speak.
7. **Slides** (10 to 12 slides, about 10 minutes). Outline is in `docs/06_REPORT_AND_SLIDES.md`. Not started. Taieba writes slides 5 to 8, the web side writes the rest.
8. **Rehearse** with `docs/07_DEMO_DAY.md`: use the faster laptop, good light, plain background, spell a short word (avoid J and Z), then press Speak.
9. **Verify the report's related-work references and the "70 million" figure.** They were written from memory.

Open questions for Taieba:
- For non-square frames (webcam is 640x480), was her crop a square in pixels (what the code assumes) or in normalized units? Her samples are all 200x200, so they cannot tell.
- Please send confusion-matrix and training-curve PNGs, training details for the MLP, and whether any own-webcam images were used in training.

## Known facts and caveats

- Weak letters: P was predicted as T (51% confidence) and R about 88% in the MLP samples. Expect weaker results on a real webcam than on Kaggle. J and Z need motion, so a single-frame model cannot do them.
- Do not commit the `.h5` files or anything large. GitHub Pages is case-sensitive: keep file names exactly as they are.
- Someone named Arafat Islam edited the README through a merged pull request in this repo. It was harmless, but check who that is.
- Shoumik pasted a GitHub token into a chat earlier. It must be revoked (github.com/settings/tokens). Never put tokens in files or commits.
- GitHub Pages updates about a minute after each push. Use Ctrl+Shift+R if you see an old version.
- Always `git pull --rebase origin main` before pushing; others edit this repo too.

## Working rules for Claude (when helping any teammate)

- Keep it static: no npm, no build step, no frameworks. Keep it light, since the demo laptops are weak.
- Never change the interface contract, `js/normalize.js` or `js/crop.js` unless the teammate says to, and remind them to tell Taieba.
- After any model, normalization or crop change, confirm `test.html` shows all PASS.
- Keep accuracy claims honest: Kaggle numbers are Kaggle numbers, webcam impressions are impressions.
- Give exact file names and replacements for any code change, with a one-line reason.
- Commit with clear messages and push only when the teammate asks.
