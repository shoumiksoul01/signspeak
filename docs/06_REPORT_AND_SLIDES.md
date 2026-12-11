# 06. Report and Slides

The course values a **clear contribution** over high accuracy. Our contribution: we compare an image CNN (MobileNetV2) with a hand-landmark ANN (MLP), show how much each one drops when tested on real webcam hands instead of the uniform Kaggle images, and deploy the more robust one as a free, private, in-browser app.

## Who writes what

| Section | Writer |
| --- | --- |
| 1. Introduction and problem statement | Web teammate |
| 2. Related work (3-5 short references) | Web teammate |
| 3. Dataset | Taieba |
| 4. Methodology: both models, training setup | Taieba |
| 5. Results: tables, confusion matrices, comparison | Taieba |
| 6. System design and deployment | Web teammate |
| 7. Demo screenshots | Web teammate |
| 8. Limitations and future work | Web teammate (Taieba checks) |
| 9. Conclusion | Together |

## Draft text for the web teammate's sections

Edit these into your own words.

### 1. Introduction

> About 70 million deaf people worldwide use sign language (World Federation of the Deaf; check and cite the current figure), yet most hearing people cannot understand it, which creates a daily communication barrier. Fingerspelling, signing words letter by letter, is a core part of American Sign Language (ASL). This project builds SignSpeak, a system that recognizes ASL alphabet signs from a webcam and converts them into text and speech in real time.
>
> Many published ASL alphabet classifiers report around 99% accuracy on the popular Kaggle dataset but perform poorly on real webcams, because the dataset has few signers, uniform backgrounds and near-duplicate frames. We compare two deep learning approaches, an image-based CNN and a hand-landmark-based neural network, test both on our own webcam images, and deploy the more robust model as a web app that runs entirely in the browser at zero cost, with no video ever leaving the user's device.

**Problem statement:** Can a lightweight deep learning model recognize ASL alphabet signs reliably on everyday webcams, outside the conditions of its training dataset, while running in real time inside a web browser?

**Contributions (3 bullets):**
- A comparison of a MobileNetV2 CNN on raw images and an MLP on MediaPipe hand landmarks, on both the Kaggle test split and our own webcam photos.
- Evidence of how much accuracy drops from dataset images to real-world hands for each model.
- A free, privacy-preserving, real-time web app (SignSpeak) with a sentence builder and text-to-speech.

### 6. System design and deployment

> SignSpeak has three stages. (1) Training runs offline in Python: MediaPipe Hands extracts 21 landmarks from each image, the landmarks are normalized for position, scale, aspect ratio and handedness, and two TensorFlow/Keras models are trained. (2) The chosen model is converted to TensorFlow.js format and stored as static files in a GitHub repository, served by GitHub Pages over HTTPS. (3) In the user's browser, MediaPipe HandLandmarker tracks the hand in each webcam frame, the same normalization is applied in JavaScript, and the TensorFlow.js model predicts one of 29 classes. Predictions are averaged over 5 frames; a letter is added to the sentence only after it stays on top with at least 80% confidence for 12 consecutive frames. The browser's built-in speech synthesis reads the sentence aloud.
>
> Because all processing happens on the user's device, the system needs no server, costs nothing to host, works with low latency, and never transmits video.

Include the architecture diagram from the design doc: Training (desktop) → GitHub Pages (static files) → Browser (webcam → hand landmarks → classifier → text and speech).

Add these numbers after testing: FPS on your laptop, model size in KB/MB, page load time.

### 8. Limitations and future work

**Limitations**
- J and Z are dynamic signs; a single-frame model cannot recognize motion.
- Similar hand shapes (M/N/S/T/A, U/V/R) are confused more often.
- The Kaggle dataset has few signers and plain backgrounds, so real-world accuracy is lower than test-set accuracy.
- Only one hand and only the static alphabet; no words or grammar.
- Performance depends on lighting and how fully the hand is in view.

**Future work**
- An LSTM/GRU on sequences of landmarks to recognize J, Z and common words.
- A larger, more diverse dataset with many signers and backgrounds.
- Bangla Sign Language (BdSL) support.
- Word suggestions to correct misspelled fingerspelling.
- An offline-capable app (PWA).

## Screenshots to take (web teammate)

Take these on the live site with good lighting:

1. Landing section (hero).
2. Translator with your hand skeleton and a high-confidence letter (e.g. "B" at 95%).
3. The progress ring half-filled while holding a letter.
4. A finished word or name in the sentence box (e.g. "HELLO" or your names).
5. `test.html` with all PASS.
6. Browser DevTools showing no network uploads (Network tab while signing), to prove privacy.
7. The GitHub repo page and the Pages settings.

Also record a **30-60 second screen video** of spelling a word and pressing Speak (Windows: Win+Alt+R with Xbox Game Bar; or OBS Studio). This is the backup if the live demo fails.

## Slide outline (10-12 slides, about 10 minutes)

1. Title: SignSpeak, names, course, date
2. Problem: the communication barrier; why fingerspelling
3. The catch: 99% on Kaggle, poor on real webcams (show 2-3 Kaggle sample images: same background, same hand)
4. Our approach: two models compared (diagram: image → MobileNetV2 vs image → MediaPipe landmarks → MLP)
5. Dataset and preprocessing (Taieba)
6. Model architectures and training (Taieba)
7. Results table: Kaggle test vs own-hand accuracy for both models (Taieba)
8. Confusion matrix and hardest letters (Taieba)
9. System architecture and deployment (web teammate)
10. **Live demo** (web teammate drives, Taieba explains)
11. Limitations and future work
12. Conclusion and thank you (live link + QR code for the site; make one free at any QR generator)

## Questions the examiners may ask (both should be able to answer)

- Why landmarks instead of raw images? *Invariant to background and lighting, 63 numbers instead of thousands of pixels, tiny and fast.*
- Why does the Kaggle accuracy overestimate real performance? *Few signers, same background, near-duplicate frames leaking across random splits.*
- Why MobileNetV2 and not ResNet50? *About 3.5M parameters vs 25M; fast enough for real time; transfer learning from ImageNet.*
- How does the sentence builder avoid repeated letters? *Requires 12 steady frames above 80% confidence, a 0.8 s cooldown, and a change of sign or hand removal before repeating.*
- How is it deployed for free? *Static files on GitHub Pages; the model runs in the browser with TensorFlow.js; no server.*
- Is the user's video stored? *No. Nothing leaves the device.*
- Why can't it recognize J and Z? *They need motion; the model sees one frame. Future work: LSTM/GRU on landmark sequences.*

Next: [07_DEMO_DAY.md](07_DEMO_DAY.md)
