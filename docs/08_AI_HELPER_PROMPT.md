# 08. AI Helper Prompt

If you get stuck, paste this into Claude or ChatGPT, then add your question and the exact error from the browser console (F12). Attach or paste the file you're working on.

```text
I'm building the web half of a university deep learning project called SignSpeak, due Sunday 13 December. It's a static website (plain HTML/CSS/JavaScript ES modules, no build step, no npm) that recognizes ASL alphabet letters from a webcam, entirely in the browser, hosted on GitHub Pages. My teammate trains the model in Python and sends me TensorFlow.js files. I'm on a weak laptop, so solutions must stay lightweight.

Stack:
- TensorFlow.js 4.22.0 from jsDelivr (global `tf`)
- MediaPipe Tasks Vision 0.10.14 HandLandmarker (vision_bundle.mjs from jsDelivr), runningMode VIDEO, numHands 1
- VS Code Live Server for local testing (http://127.0.0.1:5500)

Files: index.html, test.html, css/style.css, js/app.js (camera + loop + UI), js/model.js (loads models/mlp/model.json with tf.loadLayersModel, falls back to a random demo model), js/normalize.js, js/sentence.js, js/speech.js, js/test.js, models/mlp/ (model.json, *.bin, labels.json, test_samples.json).

FIXED interface with the Python side (do NOT suggest changing it unless I ask):
- labels.json = 29 classes: A-Z, "del", "nothing", "space", in model output order.
- Model input: Float32 [1, 63]. Normalization: landmarks to pixel units (x*width, y*height, z*width); if MediaPipe handedness is "Left", x = -x; subtract landmark 0 (wrist); divide everything by the max 2D distance sqrt(x²+y²) from the wrist (1 if 0); flatten as [x0,y0,z0,...,x20,y20,z20]. Landmarks come from the UNMIRRORED video frame; the video is mirrored only with CSS.
- Model output: softmax [1, 29]. I average the last 5 outputs; a letter is added after 12 steady frames with confidence >= 0.8.

Please give exact code changes (which file, what to replace) and explain briefly why. My problem:

[describe the problem here]

Console error:
[paste the error here]
```
