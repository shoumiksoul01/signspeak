// Text-to-speech with the browser's built-in voices.
// onStateChange(speaking: boolean) fires when speech really starts and ends.
export class Speaker {
  constructor(selectEl, { onStateChange = () => {} } = {}) {
    this.select = selectEl;
    this.voices = [];
    this.current = null;
    this.speaking = false;
    this.onStateChange = onStateChange;
    this.supported = "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
    if (!this.supported) {
      selectEl.disabled = true;
      return;
    }
    this.loadVoices();
    window.speechSynthesis.onvoiceschanged = () => this.loadVoices();
  }

  loadVoices() {
    const previous = this.voices[Number(this.select.value)]?.name;
    this.voices = window.speechSynthesis.getVoices();
    this.select.innerHTML = "";
    if (this.voices.length === 0) {
      const opt = document.createElement("option");
      opt.textContent = "System default";
      opt.value = "-1";
      this.select.appendChild(opt);
      return;
    }
    this.voices.forEach((v, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `${v.name} (${v.lang})`;
      if (previous ? v.name === previous : v.default) opt.selected = true;
      this.select.appendChild(opt);
    });
  }

  setSpeaking(on) {
    if (this.speaking === on) return;
    this.speaking = on;
    this.onStateChange(on);
  }

  speak(text) {
    if (!this.supported || !text.trim()) return false;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const voice = this.voices[Number(this.select.value)];
    if (voice) utter.voice = voice;
    // Only the latest utterance may change the state (cancel() can fire a late "end").
    utter.onstart = () => { if (this.current === utter) this.setSpeaking(true); };
    const done = () => {
      if (this.current !== utter) return;
      this.current = null;
      this.setSpeaking(false);
    };
    utter.onend = done;
    utter.onerror = done;
    this.current = utter;
    window.speechSynthesis.speak(utter);
    return true;
  }

  stop() {
    if (!this.supported) return;
    this.current = null;
    window.speechSynthesis.cancel();
    this.setSpeaking(false);
  }
}
