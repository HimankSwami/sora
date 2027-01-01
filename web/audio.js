/* Browser audio: PCM playback with instant flush, and 16 kHz microphone capture. */

const HEADER_BYTES = 8; // little-endian uint32 turn_id, uint32 sample_rate
const MIC_RATE = 16000;
const EXPRESSION_LEAD = 0.12; // a face starts to change slightly before the words
const FIRST_CHUNK_LEAD = 0.03; // seconds of slack so the first chunk is not clipped

export function parseFrame(buffer) {
  const view = new DataView(buffer);
  const samples = new Float32Array((buffer.byteLength - HEADER_BYTES) >> 1);
  for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(HEADER_BYTES + i * 2, true) / 32768;
  return { turnId: view.getUint32(0, true), sampleRate: view.getUint32(4, true), samples };
}

/* ---------- playback ---------- */

export class Player {
  constructor(createContext = () => new AudioContext()) {
    this.createContext = createContext;
    this.context = null;
    this.activeTurnId = null;
    this.sources = new Set();
    this.timers = new Set();
    this.nextTime = 0;
    this.muted = false;
  }

  /* Browsers only start audio after a user gesture; call this from click and key handlers. */
  unlock() {
    if (!this.context) {
      this.context = this.createContext();
      this.gain = this.context.createGain();
      this.analyser = this.context.createAnalyser();
      this.analyser.fftSize = 1024;
      this.gain.connect(this.analyser);
      this.analyser.connect(this.context.destination);
      this.setMuted(this.muted);
    }
    if (this.context.state === "suspended") this.context.resume();
  }

  setTurn(turnId) {
    this.activeTurnId = turnId;
  }

  setMuted(muted) {
    this.muted = muted;
    if (this.gain) this.gain.gain.value = muted ? 0 : 1;
  }

  /* Returns false when the frame was dropped as stale. */
  play(buffer) {
    const { turnId, sampleRate, samples } = parseFrame(buffer);
    if (turnId !== this.activeTurnId || !samples.length) return false;
    this.unlock();
    const audio = this.context.createBuffer(1, samples.length, sampleRate);
    audio.copyToChannel(samples, 0);
    const source = this.context.createBufferSource();
    source.buffer = audio;
    source.connect(this.gain);
    source.onended = () => this.sources.delete(source);
    this.sources.add(source);
    const earliest = this.context.currentTime + FIRST_CHUNK_LEAD;
    const start = this.nextTime > this.context.currentTime ? this.nextTime : earliest;
    source.start(start);
    this.nextTime = start + audio.duration;
    return true;
  }

  /* Runs a callback when the audio queued so far has been heard: now, if nothing is playing. */
  whenHeard(callback) {
    const wait = this.context ? this.nextTime - this.context.currentTime - EXPRESSION_LEAD : 0;
    if (wait <= 0) {
      callback();
      return;
    }
    const timer = setTimeout(() => { this.timers.delete(timer); callback(); }, wait * 1000);
    this.timers.add(timer);
  }

  flush() {
    for (const timer of this.timers) clearTimeout(timer);
    this.timers.clear();
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
    }
    this.sources.clear();
    this.nextTime = 0;
    this.activeTurnId = null;
  }

  get speaking() {
    return this.sources.size > 0;
  }

  /* Hooks for the avatar's lip sync. */
  getOutputRms() {
    if (!this.analyser) return 0;
    const wave = new Float32Array(this.analyser.fftSize);
    this.analyser.getFloatTimeDomainData(wave);
    return rms(wave);
  }

  getVowelWeights() {
    const weights = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };
    const level = Math.min(1, this.getOutputRms() * 6);
    if (level < 0.02) return weights;
    const bins = new Uint8Array(this.analyser.frequencyBinCount);
    this.analyser.getByteFrequencyData(bins);
    const hz = this.context.sampleRate / this.analyser.fftSize;
    const band = (low, high) => {
      let sum = 0;
      const from = Math.floor(low / hz);
      const to = Math.ceil(high / hz);
      for (let i = from; i < to; i++) sum += bins[i];
      return sum / (to - from);
    };
    // Rough formant regions: enough to tell open, round and spread mouths apart.
    const energy = { ou: band(250, 450), oh: band(450, 650), aa: band(650, 1100), ih: band(1700, 2200), ee: band(2200, 3000) };
    const total = Object.values(energy).reduce((a, b) => a + b, 0) || 1;
    for (const key of Object.keys(weights)) weights[key] = (energy[key] / total) * level;
    return weights;
  }
}

function rms(samples) {
  let sum = 0;
  for (const s of samples) sum += s * s;
  return Math.sqrt(sum / (samples.length || 1));
}

/* ---------- microphone ---------- */

/* Low-pass filter plus interpolation. Done here because Firefox cannot connect a
   microphone to an AudioContext running at a different rate. */
export class Downsampler {
  constructor(inputRate, outputRate = MIC_RATE, taps = 63) {
    this.step = inputRate / outputRate;
    this.half = (taps - 1) / 2;
    const cutoff = Math.min(0.5, (0.45 * outputRate) / inputRate);
    this.kernel = Float32Array.from({ length: taps }, (_, i) => {
      const x = i - this.half;
      const sinc = x === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * x) / (Math.PI * x);
      return sinc * (0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 0.5)) / taps));
    });
    const sum = this.kernel.reduce((a, b) => a + b, 0);
    this.kernel = this.kernel.map((k) => k / sum);
    this.buffer = new Float32Array(taps - 1);
    this.position = this.half;
  }

  filtered(center) {
    let sum = 0;
    for (let i = 0; i < this.kernel.length; i++) sum += this.kernel[i] * this.buffer[center - this.half + i];
    return sum;
  }

  /* Float32 in, Int16 out. State carries over between calls. */
  process(input) {
    const joined = new Float32Array(this.buffer.length + input.length);
    joined.set(this.buffer);
    joined.set(input, this.buffer.length);
    this.buffer = joined;
    const out = [];
    while (this.position + 1 + this.half < joined.length) {
      const index = Math.floor(this.position);
      const fraction = this.position - index;
      const value = this.filtered(index) * (1 - fraction) + (fraction ? this.filtered(index + 1) * fraction : 0);
      out.push(Math.max(-32768, Math.min(32767, Math.round(value * 32767))));
      this.position += this.step;
    }
    const drop = Math.max(0, Math.floor(this.position) - this.half);
    this.buffer = joined.slice(drop);
    this.position -= drop;
    return Int16Array.from(out);
  }
}

const WORKLET = `
registerProcessor("sora-mic", class extends AudioWorkletProcessor {
  constructor() { super(); this.block = new Float32Array(1536); this.fill = 0; }
  process([input]) {
    if (input[0]) for (const sample of input[0]) {
      this.block[this.fill++] = sample;
      if (this.fill === this.block.length) { this.port.postMessage(this.block.slice()); this.fill = 0; }
    }
    return true;
  }
});`;

export class Microphone {
  constructor(onPcm) {
    this.onPcm = onPcm; // receives an ArrayBuffer of 16 kHz mono Int16
    this.level = 0;
    this.stream = null;
  }

  get active() {
    return this.stream !== null;
  }

  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    try {
      this.context = new AudioContext();
      const source = this.context.createMediaStreamSource(this.stream);
      const downsampler = new Downsampler(this.context.sampleRate);
      const handle = (block) => {
        this.level = rms(block);
        const pcm = downsampler.process(block);
        if (pcm.length) this.onPcm(pcm.buffer);
      };
      source.connect(await this.createNode(handle));
    } catch (error) {
      this.stop();
      throw error;
    }
  }

  async createNode(handle) {
    if (this.context.audioWorklet) {
      const url = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
      try {
        await this.context.audioWorklet.addModule(url);
      } finally {
        URL.revokeObjectURL(url);
      }
      this.node = new AudioWorkletNode(this.context, "sora-mic", { numberOfOutputs: 0 });
      this.node.port.onmessage = (event) => handle(event.data);
    } else {
      this.node = this.context.createScriptProcessor(2048, 1, 1);
      this.node.onaudioprocess = (event) => handle(event.inputBuffer.getChannelData(0).slice());
      this.node.connect(this.context.destination); // it only runs while connected; its output is silent
    }
    return this.node;
  }

  stop() {
    if (this.stream) for (const track of this.stream.getTracks()) track.stop();
    if (this.context) this.context.close();
    this.stream = this.context = this.node = null;
    this.level = 0;
  }
}
