/* Run by pytest: the avatar's procedural motion, without WebGL. */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Blinker, Body, BONES, Face, Mouth } from "../web/motion.js";

const DT = 1 / 30;
const run = (seconds, step) => { for (let t = 0; t < seconds; t += DT) step(); };
const finite = (pose) => BONES.every((b) => pose[b].every(Number.isFinite));
const emotions = JSON.parse(readFileSync(new URL("../emotions.json", import.meta.url)));

const rest = new Body();
run(3, () => rest.update(DT));
assert.ok(rest.pose.leftUpperArm[2] < -1.1 && rest.pose.rightUpperArm[2] > 1.1, "arms hang down, no T-pose");

for (const name of Object.keys(emotions)) {
  const body = new Body();
  body.setGesture(name);
  assert.equal(body.gesture, name, `a gesture exists for ${name}`);
  let previous = structuredClone(body.pose);
  run(4, () => {
    const pose = body.update(DT, { x: 1, y: -1 }, 1);
    assert.ok(finite(pose));
    for (const b of BONES) pose[b].forEach((v, i) => assert.ok(Math.abs(v - previous[b][i]) < 0.15, `${name} ${b} jumps`));
    assert.ok(pose.head.every((v) => Math.abs(v) < 0.6), "the head stays within reach");
    previous = structuredClone(pose);
  });
}
const unknown = new Body();
unknown.setGesture("nonsense");
assert.equal(unknown.gesture, "neutral");

const blinker = new Blinker(() => 0.5);
let blinks = 0;
let last = 0;
run(20, () => {
  const v = blinker.update(DT);
  assert.ok(v >= 0 && v <= 1);
  if (v > 0 && last === 0) blinks++;
  last = v;
});
assert.ok(blinks >= 3 && blinks <= 8, `blinks at a human rate (${blinks} in 20 s)`);

const face = new Face();
face.set("happy", 0.85);
run(1.5, () => face.update(DT));
assert.ok(Math.abs(face.weights.happy - 0.85) < 0.01);
run(4, () => face.update(DT));
assert.ok(face.weights.happy > 0.3 && face.weights.happy < 0.45, "a held expression relaxes but stays visible");
face.set("happy", 0.85);
run(1.5, () => face.update(DT));
face.set("sad", 0.7);
face.update(DT);
assert.ok(face.weights.happy > 0.5 && face.weights.sad > 0, "expressions cross-fade");
run(3, () => face.update(DT));
assert.equal(face.weights.happy, 0);
face.set("neutral", 1);
run(3, () => face.update(DT));
assert.equal(face.weights.sad, 0);

const mouth = new Mouth();
run(0.3, () => mouth.update(DT, { aa: 0.6, ih: 0.2, ou: 0.1, ee: 0, oh: 0.1 }));
assert.ok(mouth.weights.aa > 0.5 && mouth.weights.aa > mouth.weights.ih * 3, "the strongest vowel wins");
run(1, () => mouth.update(DT, { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 }));
assert.ok(Object.values(mouth.weights).every((v) => v === 0), "the mouth closes in silence");
console.log("motion.js ok");
