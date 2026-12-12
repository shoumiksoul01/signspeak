# CLAUDE.md: SignSpeak project context (handover to Maliha)

Read this first. It is the full state of the project as of Sat 12 Dec 2026, 16:00 (Dhaka). The evaluation is **Sunday 13 Dec 2026**.

## What this project is

SignSpeak recognizes American Sign Language (ASL) alphabet letters from a webcam and turns them into text and speech, **entirely in the browser** (no server, video never uploaded). It is a Deep Learning Lab project at CUET.

- Live site: https://shoumiksoul01.github.io/signspeak/
- Match test page: https://shoumiksoul01.github.io/signspeak/test.html
- Repo: https://github.com/shoumiksoul01/signspeak (public, GitHub Pages from `main`, folder `/`)

People:
- **Shoumik**: web side (this repo), previous owner of this work. Maliha takes over his part.
- **Taieba**: ML side. Trains the models in Python on her own PC and sends TensorFlow.js files.

## How the system works

Plain static site: HTML, CSS, JavaScript ES modules. **No build step, no npm, no bundler.** Libraries load from jsDelivr (TensorFlow.js 4.22.0, MediaPipe Tasks Vision 0.10.14).

Pipeline in the browser: webcam frame -> MediaPipe HandLandmarker (21 points) -> `js/normalize.js` (63 numbers) -> landmark MLP (`models/mlp/`) -> softmax over 29 classes -> average of the last 5 outputs -> sentence builder -> text and browser text-to-speech.

```text
index.html, test.html, css/style.css
js/app.js        camera, hand tracking, prediction loop, UI
js/model.js      loads models/mlp (or a random DEMO model if missing)
js/normalize.js  landmark normalization. MUST match Taieba's Python
js/crop.js       hand crop box for the optional MobileNetV2 (must match her training crop)
js/sentence.js   stable predictions -> text (12 steady frames, >= 80% confidence, 0.8 s cooldown)
js/speech.js     text-to-speech
js/test.js       logic for test.html (Python-vs-browser match test)
models/mlp/      model.json, group1-shard1of1.bin, labels.json, test_samples.json
models/mobilenet/ model.json, 2 .bin shards, labels.json, test_samples.json (6 MB, only fetched by test.html)
docs/            the original guides (01 to 08). Start with docs/02_INTERFACE_CONTRACT.md
```

## The interface contract (do not change without telling Taieba)

Full text: `docs/02_INTERFACE_CONTRACT.md`. Short version:
- `labels.json` is 29 classes in model output order: A to Z, then `del`, `nothing`, `space`. The site always reads labels from the file.
- Model input is Float32 `[1, 63]`. Normalization: landmarks to pixel units (`x*width`, `y*height`, `z*width`); if MediaPipe handedness is "Left", `x = -x`; subtract the wrist (landmark 0); divide by the largest 2D distance from the wrist (1 if 0); flatten as `[x0, y0, z0, ...]`.
- MediaPipe gets the UNMIRRORED video frame. The video is mirrored only with CSS.
- Output is softmax `[1, 29]`. Models are TensorFlow.js **layers models** (`tf.loadLayersModel`), no Lambda or custom layers.

If `normalize.js` or the model files change, `test.html` must show all PASS before any demo.

## Current status (verified)

Done:
- Site built from `docs/03_BUILD_GUIDE.md` and deployed on GitHub Pages.
- Taieba's real landmark MLP is in `models/mlp/` and live. Layers: Dense 256, BN, ReLU, Dropout, Dense 128, BN, ReLU, Dropout, Dense 64, Dense 29 softmax. About 244 kB of weights.
- Match test: all **53/53** samples PASS (normalization difference about 1e-6). It was run in Node with TensorFlow.js 4.22, and Shoumik saw all PASS on the live `test.html`.
- Camera and hand tracking work live at about 25 FPS on Shoumik's laptop. The DEMO MODEL badge is gone.
- Fixed a CSS bug: the `hidden` attribute was overridden, so "Camera is off" showed over the live video. Fixed with `[hidden] { display: none !important; }`.
- Report sections (introduction, related work, system design, screenshot checklist, limitations) are drafted in a Claude doc: "SignSpeak report: web sections". Ask Shoumik to share it with you.

The site uses **MobileNetV2 by default** (Shoumik found it more reliable in informal live webcam tests; this is an impression, not a measurement. On the Kaggle test split the MLP is higher: 96.96% vs 95.00% on the same 2,998 hands, and 245 KB vs 4.7 MB. Own-webcam accuracy is not measured for either model. It is chosen at start-up and falls back to the MLP if it fails to load). The landmark MLP (244 kB) is selectable in the "Model" dropdown next to the camera picker. MobileNetV2 is 4.6 MB, so the page loads both models at start. Pipeline for it: hand box from the landmarks (`js/crop.js`: square, side = 1.5 x the larger side of the landmark box, centered, `[y1,x1,y2,x2]`) -> `tf.image.cropAndResize` to 128x128 (bilinear, zero fill outside the frame) -> model (rescaling is inside) -> same smoothing and sentence builder. Verified with Taieba's 16 samples: box diff < 1e-6, crop diff 0.016 on a 0 to 255 scale, 16/16 predictions match. `test.html` now has a second table for it. Both tables passed in headless Chrome (53/53 and 16/16).

## What Maliha should do next (in priority order)

1. **Get access.** Ask Shoumik to add you as a collaborator (repo Settings > Collaborators), then clone the repo. Commit and push as your own GitHub account. Run `git config user.name` and `git config user.email` first.
2. **Run it locally.** `python3 -m http.server 5500` from the repo root, then open http://localhost:5500. Never open `index.html` through `file://` (camera and model loading break).
3. **Live checks** (the part not yet verified by hand). With the camera on, sign A, B, C, L, V, Y with the right hand, then the left. If one hand is wrong, the mirroring differs between Python and JS: tell Taieba, because the fix goes in `normalize` on both sides. Hold one letter and confirm it is added once. Check Space, Backspace, Clear, Copy and Speak. Check there are no red console errors after 2 minutes. Check `tf.memory().numTensors` stays flat. Try a phone on the live link.
4. **Measure for the report:** FPS on the demo laptop, model size (244 kB for the MLP weights), page load time. Fill the TBD cells in the report's system-design table.
5. **Results table in `index.html`**: Kaggle numbers are filled in. Still "Not measured yet": own-webcam accuracy for both models. Do a tally (about 10 letters, 5 s each, per model) or get Taieba's webcam photos, then fill the cells. Keep the report and site honest: MLP wins on Kaggle, MobileNetV2 is the default only because of live impressions.
6. **Screenshots and backup video** (list in `docs/06_REPORT_AND_SLIDES.md` and in the report doc): hero, translator with a high-confidence letter, ring half-filled, a finished word, `test.html` all PASS, DevTools Network tab showing no uploads, GitHub repo and Pages settings. Record a 30 to 60 second screen video of spelling a word and pressing Speak.
7. **Slides** (10 to 12 slides, about 10 minutes). Outline is in `docs/06_REPORT_AND_SLIDES.md`. Taieba writes slides 5 to 8, the web side writes the rest.
8. **Rehearse** with `docs/07_DEMO_DAY.md`: use the faster laptop, good light, plain background, spell a short word (avoid J and Z), then press Speak.
9. **Compare the two models live** (MobileNetV2 is the default; switch to the MLP in the dropdown). Check FPS and accuracy on the demo laptop, including a messy background and dim light. If MobileNetV2 is slow on that laptop, make the MLP the default again (`activeModel` in `js/app.js`, and the `selected` option in `index.html`). Make sure the Results text in `index.html` and the report say what Taieba's numbers show. Ask Taieba one thing: for non-square frames (webcam is 640x480) did her crop use a square in pixels (what the code assumes) or in normalized units? Her samples are all 200x200, so they cannot tell.

## Known facts and caveats

- The test samples show some weak letters: P was predicted as T (51% confidence) and R about 88%. Expect weaker results on a real webcam than on Kaggle. Mention it honestly in the report. J and Z need motion, so a single-frame model cannot do them.
- Do not commit the `.h5` files or anything large. GitHub Pages is case-sensitive: keep file names exactly as they are.
- Someone named Arafat Islam edited the README through a merged pull request in this repo. It was harmless, but check who that is.
- Shoumik pasted a GitHub token into a chat earlier. It should have been revoked. Never put tokens in files or commits.
- GitHub Pages updates about a minute after each push. Use Ctrl+Shift+R if you see an old version.

## Working rules for Claude (when helping Maliha)

- Keep it static: no npm, no build step, no frameworks. Keep it light, since the demo laptops are weak.
- Never change the interface contract or `js/normalize.js` unless Maliha says to, and remind her to tell Taieba.
- After any model or normalization change, confirm `test.html` shows all PASS.
- Give exact file names and replacements for any code change, with a one-line reason.
- Commit with clear messages and push only when Maliha asks.
