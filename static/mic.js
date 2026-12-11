class Microphone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Int16Array(320);
    this.used = 0;
  }
  process(inputs) {
    const mono = inputs[0][0];
    if (!mono) return true;
    for (const value of mono) {
      this.block[this.used++] = Math.round(32767 * Math.max(-1, Math.min(1, value)));
      if (this.used === this.block.length) {
        this.port.postMessage(this.block, [this.block.buffer]);
        this.block = new Int16Array(320);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor("microphone", Microphone);
