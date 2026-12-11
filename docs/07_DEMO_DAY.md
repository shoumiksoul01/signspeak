# 07. Demo Day Checklist (Sunday, 13 December)

## Saturday night

- [ ] Final version pushed to GitHub; live link works.
- [ ] `test.html` on the live site shows all PASS.
- [ ] Slides finished and saved as PDF too, on both laptops and a USB drive / Google Drive.
- [ ] Backup screen recording of the demo saved on both laptops.
- [ ] Rehearsed once together, with a timer.
- [ ] Each person can explain the other person's half (see the questions in `06_REPORT_AND_SLIDES.md`).
- [ ] Both laptops charged; chargers packed.

## Sunday morning, before presenting

- [ ] Use the **faster laptop** for the live demo.
- [ ] Open the live site and the slides in advance. Load the site once so the libraries and models are cached.
- [ ] Allow camera permission in advance.
- [ ] Check the internet connection. If the room's Wi-Fi is bad, use a phone hotspot.
- [ ] Sit facing a light source; avoid a window behind you. Use a plain background if possible.
- [ ] Close other apps and tabs; plug in the charger (laptops slow down on battery).
- [ ] Clear the sentence box.

## Demo script (about 2 minutes)

1. "This runs entirely in the browser: no server, and the video never leaves this laptop."
2. Show the hand skeleton and a few clear letters: **B, L, V, Y, A**.
3. Spell a short word slowly, e.g. **"HI"** or **"CUET"** (avoid J and Z), using Space and Backspace.
4. Press **Speak**.
5. Briefly show `test.html`: "The browser gives the same predictions as our Python model."
6. Mention one limitation honestly: "J and Z need motion, which a single-frame model can't see. That's our future work with an LSTM."

## If something goes wrong

| Problem | Do this |
| --- | --- |
| No internet | Run from the laptop with Live Server (works if the libraries were cached), or play the backup video |
| Camera won't start | Check the browser's camera permission, close other apps using the camera (Zoom, Teams, Camera app), reload |
| Wrong letters in the room's lighting | Move closer to light, plain background, hand fully in frame; slow down |
| Site is slow | Switch to the other laptop, or play the backup video |
| Anything else | Play the backup video and keep explaining calmly; examiners care more about understanding than a perfect live run |
