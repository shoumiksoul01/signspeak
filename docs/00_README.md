# SignSpeak: ASL Alphabet to Text, in the Browser

SignSpeak reads American Sign Language (ASL) alphabet letters from a webcam and turns them into text and speech. Everything runs inside the browser, so there is no server, no cost, and the video never leaves the user's device. The site is hosted free on GitHub Pages.

**Evaluation:** Sunday, 13 December 2026.

## Who does what

| Person | Machine | Responsibility |
| --- | --- | --- |
| Taieba (ML) | Desktop PC | Dataset, landmark extraction, training the MLP (and MobileNetV2), evaluation numbers, converting models to TensorFlow.js, sending the model files |
| Web teammate | Laptop | Website, camera and hand tracking, sentence builder, speech, GitHub Pages deployment, testing, report/slides sections, demo |

The web teammate never trains anything. The site works from the first hour with a built-in **demo model**. When Taieba sends the real model, it gets dropped into `models/mlp/` and works with zero code changes.

## Read these files in order

| File | What it is | Time |
| --- | --- | --- |
| [01_SETUP.md](01_SETUP.md) | Install tools, create the project folder | 20 min |
| [02_INTERFACE_CONTRACT.md](02_INTERFACE_CONTRACT.md) | The fixed rules both of you must follow (labels, normalization, file names) | 10 min, **read it with Taieba** |
| [03_BUILD_GUIDE.md](03_BUILD_GUIDE.md) | Every file of the website, complete code, copy-paste | 2-3 h |
| [04_TESTING.md](04_TESTING.md) | How to prove it works, including the Python-vs-browser match test | 1 h |
| [05_DEPLOYMENT.md](05_DEPLOYMENT.md) | Put it live on GitHub Pages | 30 min |
| [06_REPORT_AND_SLIDES.md](06_REPORT_AND_SLIDES.md) | What to write and which screenshots to take | 2-3 h |
| [07_DEMO_DAY.md](07_DEMO_DAY.md) | Sunday checklist and backup plan | 15 min |
| [08_AI_HELPER_PROMPT.md](08_AI_HELPER_PROMPT.md) | Paste into Claude/ChatGPT if you get stuck | as needed |

## Schedule to Sunday

| When | Web teammate | Taieba |
| --- | --- | --- |
| Fri night | Setup, build the page with the demo model, deploy a first version | Landmark extraction, train MLP, convert to TF.js, send `models/mlp/` |
| Sat morning | Drop in the real model, run the match test, fix bugs | Train MobileNetV2 (subset or Kaggle GPU), collect own-hand test photos |
| Sat afternoon | Landing text, screenshots, report sections (intro, system design, limitations) | Evaluation table, confusion matrices, methods and results sections |
| Sat evening | Merge slides together, rehearse, record a backup video | Same |
| Sun morning | Final test on the presentation laptop | Same |

## Final folder layout

```text
signspeak/
├── index.html              # landing + live translator (one page)
├── test.html               # Python-vs-browser match test
├── css/
│   └── style.css
├── js/
│   ├── app.js              # camera, hand tracking, prediction loop, UI
│   ├── model.js            # loads the real model, or a demo model
│   ├── normalize.js        # landmark normalization (MUST match Python)
│   ├── sentence.js         # turns stable predictions into text
│   ├── speech.js           # text-to-speech
│   └── test.js             # logic for test.html
├── models/
│   └── mlp/                # Taieba drops model.json, *.bin, labels.json, test_samples.json here
├── docs/                   # these .md guides (optional to keep in the repo)
└── README.md
```
