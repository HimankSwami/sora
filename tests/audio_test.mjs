/* Run by pytest: node tests/audio_test.mjs */
import assert from "node:assert/strict";
import { Downsampler, parseFrame, Player } from "../web/audio.js";

function frame(turnId, rate, samples) {
  const view = new DataView(new ArrayBuffer(8 + samples.length * 2));
  view.setUint32(0, turnId, true);
  view.setUint32(4, rate, true);
  samples.forEach((s, i) => view.setInt16(8 + i * 2, s, true));
  return view.buffer;
}

const parsed = parseFrame(frame(70000, 24000, [0, 16384, -32768]));
assert.equal(parsed.turnId, 70000);
assert.equal(parsed.sampleRate, 24000);
assert.deepEqual([...parsed.samples], [0, 0.5, -1]);

const started = [];
let stopped = 0;
const node = (extra = {}) => ({ connect() {}, ...extra });
const context = {
  state: "running", currentTime: 10, destination: {}, sampleRate: 48000,
  createGain: () => node({ gain: { value: 1 } }),
  createAnalyser: () => node({ frequencyBinCount: 512 }),
  createBuffer: (_, length, rate) => ({ duration: length / rate, copyToChannel() {} }),
  createBufferSource: () => node({ start: (t) => started.push(t), stop: () => stopped++ }),
};
const player = new Player(() => context);
const second = new Array(24000).fill(1);
assert.equal(player.play(frame(1, 24000, second)), false, "no active turn");
player.setTurn(5);
assert.equal(player.play(frame(4, 24000, second)), false, "stale turn dropped");
assert.equal(player.play(frame(5, 24000, second)), true);
assert.equal(player.play(frame(5, 24000, second)), true);
assert.ok(Math.abs(started[1] - started[0] - 1) < 1e-9, "chunks are gapless");
context.currentTime = 30;
player.play(frame(5, 24000, second));
assert.ok(started[2] >= 30, "late chunks start now, not in the past");
player.flush();
assert.equal(stopped, 3);
assert.equal(player.speaking, false);
assert.equal(player.play(frame(5, 24000, second)), false, "nothing plays after a flush");

// Expressions wait for the audio that was queued before them.
const pending = [];
globalThis.setTimeout = (callback, ms) => pending.push({ callback, ms });
globalThis.clearTimeout = (id) => { pending[id - 1].cancelled = true; };
const shown = [];
player.whenHeard(() => shown.push("now"));
assert.deepEqual(shown, ["now"], "immediate when nothing is playing");
player.setTurn(6);
player.play(frame(6, 24000, second));
player.play(frame(6, 24000, second));
player.whenHeard(() => shown.push("later"));
assert.deepEqual(shown, ["now"]);
assert.ok(Math.abs(pending[0].ms - 1910) < 1, "two seconds of audio, less a small lead");
player.flush();
assert.equal(pending[0].cancelled, true, "an interruption drops expressions that were still to come");

const power = (x) => Math.sqrt(x.reduce((a, s) => a + (s / 32767) ** 2, 0) / x.length);
for (const rate of [48000, 44100, 16000]) {
  const tone = (hz) => {
    const down = new Downsampler(rate);
    const out = [];
    for (let block = 0; block < 40; block++) {
      out.push(...down.process(Float32Array.from({ length: 1111 }, (_, i) =>
        0.5 * Math.sin((2 * Math.PI * hz * (block * 1111 + i)) / rate))));
    }
    return out;
  };
  const voice = tone(440);
  assert.ok(Math.abs(voice.length - (40 * 1111 * 16000) / rate) < 70, `length at ${rate}`);
  assert.ok(Math.abs(power(voice.slice(200)) - 0.3535) < 0.02, `voice passes at ${rate}`);
  const jumps = voice.slice(1).map((s, i) => Math.abs(s - voice[i]));
  assert.ok(Math.max(...jumps) < 3200, `no seams between blocks at ${rate}`);
  if (rate > 24000) assert.ok(power(tone(12000).slice(200)) < 0.02, `no aliasing at ${rate}`);
}
console.log("audio.js ok");
