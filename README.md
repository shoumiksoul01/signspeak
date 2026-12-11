# SignSpeak: ASL Alphabet to Text, in the Browser

SignSpeak reads American Sign Language (ASL) alphabet letters from a webcam and turns them into text and speech. Everything runs inside the browser, so there is no server, no cost, and the video never leaves the user's device. Hosted free on GitHub Pages.

## Run locally

Serve the folder over HTTP (the camera needs `localhost` or HTTPS), e.g. VS Code Live Server at `http://127.0.0.1:5500`, or:

```bash
python3 -m http.server 5500
```

Do not open `index.html` via `file://`.

## Layout

```text
signspeak/
├── index.html        # landing + live translator
├── test.html         # Python-vs-browser match test
├── css/style.css
├── js/
│   ├── app.js        # camera, hand tracking, prediction loop, UI
│   ├── model.js      # loads models/mlp, or a random demo model
│   ├── normalize.js  # landmark normalization (MUST match Python)
│   ├── sentence.js   # stable predictions -> text
│   ├── speech.js     # text-to-speech
│   └── test.js       # logic for test.html
└── models/mlp/       # model.json, *.bin, labels.json, test_samples.json (from Taieba)
```

Until the trained model is added, the site runs a random-weight **DEMO MODEL** (yellow badge). Drop the real files into `models/mlp/` and no code changes are needed. The input/output contract is in `docs/02_INTERFACE_CONTRACT.md`.

## Credits

Dataset: ASL Alphabet (Kaggle). Hand tracking: Google MediaPipe. Inference: TensorFlow.js.
