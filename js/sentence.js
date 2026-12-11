// Turns a stream of (label, confidence) predictions into text.
// A letter is added when the same label stays on top with confidence >= minConf
// for holdFrames predictions in a row. After adding, the same letter can only be
// added again once the hand leaves the frame or a different sign is held.
export class SentenceBuilder {
  constructor({ holdFrames = 12, minConf = 0.8, cooldownMs = 800, onChange = () => {} } = {}) {
    this.holdFrames = holdFrames;
    this.minConf = minConf;
    this.cooldownMs = cooldownMs;
    this.onChange = onChange;
    this.text = "";
    this.candidate = null;
    this.count = 0;
    this.lastCommitted = null;
    this.cooldownUntil = 0;
  }

  // Call once per prediction. label = null when no hand is visible.
  // Returns hold progress from 0 to 1 (for the progress ring).
  update(label, conf) {
    const now = performance.now();
    if (label === null) {
      this.candidate = null;
      this.count = 0;
      this.lastCommitted = null;
      return 0;
    }
    if (conf < this.minConf) {
      this.candidate = null;
      this.count = 0;
      return 0;
    }
    if (label !== this.candidate) {
      this.candidate = label;
      this.count = 0;
    }
    this.count++;

    if (label === this.lastCommitted) return 0; // wait for a new sign or for the hand to leave
    if (this.lastCommitted !== null && this.count >= 3) this.lastCommitted = null; // a different sign is held
    if (now < this.cooldownUntil) return 0;

    if (this.count >= this.holdFrames) {
      this.commit(label);
      this.lastCommitted = label;
      this.cooldownUntil = now + this.cooldownMs;
      this.count = 0;
      return 1;
    }
    return this.count / this.holdFrames;
  }

  commit(label) {
    if (label === "nothing") return;
    if (label === "space") this.text += " ";
    else if (label === "del") this.text = this.text.slice(0, -1);
    else this.text += label;
    this.onChange(this.text);
  }

  space() { this.text += " "; this.onChange(this.text); }
  backspace() { this.text = this.text.slice(0, -1); this.onChange(this.text); }
  clear() { this.text = ""; this.onChange(this.text); }
  setText(t) { this.text = t; } // when the user types in the box
}
