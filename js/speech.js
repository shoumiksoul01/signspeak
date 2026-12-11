// Text-to-speech with the browser's built-in voices.
export class Speaker {
  constructor(selectEl) {
    this.select = selectEl;
    this.voices = [];
    this.supported = "speechSynthesis" in window;
    if (!this.supported) {
      selectEl.disabled = true;
      return;
    }
    this.loadVoices();
    window.speechSynthesis.onvoiceschanged = () => this.loadVoices();
  }

  loadVoices() {
    this.voices = window.speechSynthesis.getVoices();
    this.select.innerHTML = "";
    this.voices.forEach((v, i) => {
      const opt = document.createElement("option");
      opt.value = String(i);
      opt.textContent = `${v.name} (${v.lang})`;
      if (v.default) opt.selected = true;
      this.select.appendChild(opt);
    });
  }

  speak(text) {
    if (!this.supported || !text.trim()) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const voice = this.voices[Number(this.select.value)];
    if (voice) utter.voice = voice;
    window.speechSynthesis.speak(utter);
  }
}
