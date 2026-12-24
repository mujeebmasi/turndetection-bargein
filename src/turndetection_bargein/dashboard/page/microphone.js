// Runs on the browser's audio thread: hands over what the microphone hears, 40 ms at a time.
class Microphone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.kept = new Int16Array(320);
    this.count = 0;
  }

  process([input]) {
    for (const sample of input[0] ?? []) {
      this.kept[this.count++] = Math.max(-1, Math.min(1, sample)) * 32767;
      if (this.count === this.kept.length) {
        this.port.postMessage(this.kept.slice());
        this.count = 0;
      }
    }
    return true;
  }
}

// Plays what arrives, and can be emptied at once when the agent is interrupted.
class Speaker extends AudioWorkletProcessor {
  constructor() {
    super();
    this.waiting = [];
    this.at = 0;
    this.port.onmessage = ({ data }) => {
      if (data === "clear") {
        this.waiting = [];
        this.at = 0;
      } else {
        this.waiting.push(data);
      }
    };
  }

  process(_, [output]) {
    const out = output[0];
    for (let i = 0; i < out.length; i++) {
      const piece = this.waiting[0];
      if (!piece) break;
      out[i] = piece[this.at++] / 32768;
      if (this.at === piece.length) {
        this.waiting.shift();
        this.at = 0;
      }
    }
    return true;
  }
}

registerProcessor("microphone", Microphone);
registerProcessor("speaker", Speaker);
