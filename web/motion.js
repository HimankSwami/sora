/* Procedural avatar motion: plain numbers in, plain numbers out, so it can be tested without WebGL.
   Angles are radians in VRM 1.0 axes: x nods forward, y turns to her left, z tilts. */

const REST = {
  hips: [0, 0, 0], spine: [0.02, 0, 0], chest: [-0.01, 0, 0], neck: [0.03, 0, 0], head: [0, 0, 0],
  leftShoulder: [0, 0, -0.06], rightShoulder: [0, 0, 0.06],
  leftUpperArm: [0.06, 0, -1.28], rightUpperArm: [0.06, 0, 1.28],
  leftLowerArm: [0, -0.28, -0.08], rightLowerArm: [0, 0.28, 0.08],
  leftHand: [0, 0, -0.06], rightHand: [0, 0, 0.06],
};
export const BONES = Object.keys(REST);

/* Offsets added to REST, and an optional repeating accent: [bone, axis, amount, cycles per second]. */
const POSES = {
  neutral: {},
  happy2: {
    offsets: { head: [-0.04, 0, 0.07], chest: [-0.04, 0, 0], leftShoulder: [0, 0, 0.07], rightShoulder: [0, 0, -0.07] },
    accent: ["head", 0, 0.07, 1.6],
  },
  curious1: { offsets: { head: [0.02, 0.08, 0.13], neck: [0.05, 0, 0.05], spine: [0.05, 0, 0] } },
  thinking: {
    offsets: { head: [-0.07, 0.2, -0.09], neck: [0, 0.06, 0], leftShoulder: [0, 0, 0.05] },
    accent: ["head", 2, 0.02, 0.35],
  },
  looking: { offsets: { head: [0.07, 0, 0], neck: [0.06, 0, 0], spine: [0.08, 0, 0] }, accent: ["head", 1, 0.06, 0.5] },
  teasing: {
    offsets: { head: [-0.02, -0.12, 0.13], spine: [0, 0.05, -0.03], leftShoulder: [0, 0, 0.06] },
    accent: ["head", 2, 0.03, 0.8],
  },
  surprised: { offsets: { head: [-0.1, 0, 0], spine: [-0.06, 0, 0], leftShoulder: [0, 0, 0.13], rightShoulder: [0, 0, -0.13] } },
  sad: { offsets: { head: [0.2, 0.04, 0.05], neck: [0.08, 0, 0], spine: [0.07, 0, 0], leftShoulder: [0, 0, -0.07], rightShoulder: [0, 0, 0.07] } },
  annoyed: { offsets: { head: [0.06, -0.15, -0.05], chest: [-0.03, 0, 0] }, accent: ["head", 1, 0.05, 1.3] },
};
const ACCENT_SECONDS = 2.5;

/* Frame-rate independent easing towards a target. */
export const ease = (current, target, speed, dt) => target + (current - target) * Math.exp(-speed * dt);

export class Body {
  constructor() {
    this.pose = Object.fromEntries(BONES.map((bone) => [bone, [...REST[bone]]]));
    this.time = 0;
    this.setGesture("neutral");
  }

  setGesture(name) {
    this.gesture = POSES[name] ? name : "neutral";
    this.gestureTime = 0;
  }

  /* look: pointer position, -1..1 on both axes. level: speech loudness, 0..1. */
  update(dt, look = { x: 0, y: 0 }, level = 0) {
    this.time += dt;
    this.gestureTime += dt;
    const t = this.time;
    const { offsets = {}, accent } = POSES[this.gesture];
    const breath = Math.sin(t * 1.7);
    const sway = Math.sin(t * 0.55);
    const drift = Math.sin(t * 0.31 + 1);
    const live = {
      hips: [0, sway * 0.012, sway * 0.012],
      spine: [breath * 0.008, drift * 0.015, -sway * 0.016],
      chest: [breath * 0.014, 0, 0],
      neck: [-look.y * 0.06, look.x * 0.1, 0],
      head: [level * 0.05 * Math.sin(t * 7) - look.y * 0.08 - breath * 0.008, look.x * 0.14 + drift * 0.03, sway * 0.02],
      leftShoulder: [0, 0, breath * 0.012],
      rightShoulder: [0, 0, -breath * 0.012],
      leftUpperArm: [0, 0, breath * 0.014],
      rightUpperArm: [0, 0, -breath * 0.014],
    };
    for (const bone of BONES) {
      for (let axis = 0; axis < 3; axis++) {
        let target = REST[bone][axis] + (offsets[bone]?.[axis] ?? 0) + (live[bone]?.[axis] ?? 0);
        if (accent && accent[0] === bone && accent[1] === axis) {
          const fade = Math.max(0, 1 - this.gestureTime / ACCENT_SECONDS);
          target += accent[2] * fade * Math.sin(this.gestureTime * accent[3] * 2 * Math.PI);
        }
        this.pose[bone][axis] = ease(this.pose[bone][axis], target, 7, dt);
      }
    }
    return this.pose;
  }
}

export class Blinker {
  constructor(random = Math.random) {
    this.random = random;
    this.wait = 1.5;
    this.phase = -1; // seconds into a blink, or -1
  }

  update(dt) {
    if (this.phase < 0) {
      this.wait -= dt;
      if (this.wait > 0) return 0;
      this.phase = 0;
    }
    this.phase += dt;
    const closing = 0.07;
    const opening = 0.13;
    if (this.phase >= closing + opening) {
      this.phase = -1;
      this.wait = this.random() < 0.15 ? 0.12 : 2 + this.random() * 4; // now and then a double blink
      return 0;
    }
    return this.phase < closing ? this.phase / closing : 1 - (this.phase - closing) / opening;
  }
}

/* Full expression at first, then a gentler one: nobody holds a wide grin for ten seconds. */
const PEAK_SECONDS = 1.6;
const HOLD = 0.45;

/* Blends facial expressions. Returns every weight, so faded ones reach exactly 0. */
export class Face {
  constructor() {
    this.weights = {};
    this.target = "neutral";
    this.amount = 0;
    this.age = 0;
  }

  set(expression, amount) {
    this.target = expression;
    this.amount = expression === "neutral" ? 0 : amount;
    this.age = 0;
    if (this.amount) this.weights[expression] ??= 0;
  }

  update(dt) {
    this.age += dt;
    const settled = this.age > PEAK_SECONDS;
    const amount = this.amount * (settled ? HOLD : 1);
    for (const name of Object.keys(this.weights)) {
      const active = name === this.target;
      const value = ease(this.weights[name], active ? amount : 0, active && settled ? 2 : 6, dt);
      this.weights[name] = value < 0.002 ? 0 : value;
    }
    return this.weights;
  }
}

/* Vowel weights follow the voice quickly when opening and a little slower when closing. */
export class Mouth {
  constructor() {
    this.weights = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };
  }

  update(dt, vowels) {
    const peak = Math.max(...Object.values(vowels), 1e-6);
    const level = Math.min(1, Object.values(vowels).reduce((a, b) => a + b, 0));
    let sum = 0;
    const sharp = {};
    for (const key of Object.keys(this.weights)) sum += sharp[key] = ((vowels[key] ?? 0) / peak) ** 3;
    for (const key of Object.keys(this.weights)) {
      const target = (sharp[key] / (sum || 1)) * level * 0.9;
      this.weights[key] = ease(this.weights[key], target, target > this.weights[key] ? 28 : 16, dt);
      if (this.weights[key] < 0.002) this.weights[key] = 0;
    }
    return this.weights;
  }
}
