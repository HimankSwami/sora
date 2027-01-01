/* The 3D avatar. Loaded only while avatar_vrm is on; dispose() gives everything back to the GPU. */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";
import { VRMAnimationLoaderPlugin, VRMLookAtQuaternionProxy, createVRMAnimationClip } from "@pixiv/three-vrm-animation";
import { BONES, Blinker, Body, Face, Mouth } from "./motion.js";

const MAX_FPS = 30; // the GPU is shared with the language model
const MAX_PIXEL_RATIO = 1.25;
const SETTLE_SPOKEN = 0.7; // seconds until neutral after her voice ends
const SETTLE_SILENT = 4; // longer without a voice, while the reply is being read
const FADE_SECONDS = 0.35;

export class Avatar {
  constructor(host, player) {
    this.host = host;
    this.player = player; // from audio.js: drives the lips
    this.body = new Body();
    this.blinker = new Blinker();
    this.face = new Face();
    this.mouth = new Mouth();
    this.pointer = { x: 0, y: 0 };
    this.look = { x: 0, y: 0 };
    this.clips = {};
    this.busy = false;
    this.spoke = false;
    this.quiet = 0;
    this.frame = null;
    this.disposed = false;
    this.abort = new AbortController();

    this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: "low-power" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, MAX_PIXEL_RATIO));
    host.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(22, 1, 0.1, 20);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xd6d0e0, 1.25));
    const key = new THREE.DirectionalLight(0xfff4ea, 1.6);
    key.position.set(0.8, 1.6, 2);
    this.scene.add(key);
    this.gaze = new THREE.Object3D();
    this.scene.add(this.gaze);
  }

  async load(info) {
    const loader = new GLTFLoader();
    loader.register((parser) => new VRMLoaderPlugin(parser));
    loader.register((parser) => new VRMAnimationLoaderPlugin(parser));
    const gltf = await loader.loadAsync(info.model);
    const vrm = gltf.userData.vrm;
    if (!vrm) throw new Error("sora.vrm is not a VRM model");
    if (this.disposed) {
      VRMUtils.deepDispose(vrm.scene); // switched off while loading
      return;
    }
    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons(gltf.scene);
    this.legacy = vrm.meta.metaVersion === "0";
    if (this.legacy) VRMUtils.rotateVRM0(vrm); // VRM 0.x models face away from the camera
    vrm.scene.traverse((node) => { node.frustumCulled = false; }); // bounds are wrong once bones move
    this.vrm = vrm;
    this.scene.add(vrm.scene);
    if (vrm.lookAt) {
      vrm.lookAt.target = this.gaze;
      const proxy = new VRMLookAtQuaternionProxy(vrm.lookAt);
      proxy.name = "lookAtQuaternionProxy";
      vrm.scene.add(proxy);
    }
    await this.loadClips(loader, info.animations);
    if (this.disposed) return;

    this.pose(0);
    vrm.update(0);
    this.headHeight = vrm.humanoid.getRawBoneNode("head").getWorldPosition(new THREE.Vector3()).y;
    vrm.springBoneManager?.reset();
    this.resize();
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.host);
    const { signal } = this.abort;
    addEventListener("pointermove", (event) => {
      const box = this.host.getBoundingClientRect();
      this.pointer.x = clamp((event.clientX - box.left - box.width / 2) / (innerWidth / 2));
      this.pointer.y = clamp((box.top + box.height * 0.35 - event.clientY) / (innerHeight / 2));
    }, { signal });
    document.addEventListener("visibilitychange", () => this.schedule(), { signal });
    this.schedule();
  }

  /* Optional .vrma files replace the procedural motion. A broken one is skipped. */
  async loadClips(loader, urls) {
    if (!Object.keys(urls).length) return;
    this.mixer = new THREE.AnimationMixer(this.vrm.scene);
    for (const [name, url] of Object.entries(urls)) {
      try {
        const { userData } = await loader.loadAsync(url);
        const clip = createVRMAnimationClip(userData.vrmAnimations[0], this.vrm);
        this.clips[name] = this.mixer.clipAction(clip);
        this.clips[name].nodes = new Set(clip.tracks.map((track) => track.name.split(".")[0]));
      } catch (error) {
        console.warn(`animation ${name}.vrma skipped: ${error.message}`);
      }
    }
    this.mixer.addEventListener("finished", () => this.play("idle"));
    this.play("idle");
  }

  play(name, loop = true) {
    const next = this.clips[name] ?? this.clips.idle ?? null;
    if (next === this.action) return;
    if (next) {
      next.reset();
      next.setLoop(loop || next === this.clips.idle ? THREE.LoopRepeat : THREE.LoopOnce);
      next.clampWhenFinished = true;
      if (this.action) next.crossFadeFrom(this.action, FADE_SECONDS);
      next.play();
    } else {
      this.action.stop(); // no idle clip: procedural motion takes over again
    }
    this.action = next;
  }

  resize() {
    const { clientWidth: width, clientHeight: height } = this.host;
    if (!width || !height || this.headHeight === undefined) return;
    this.renderer.setSize(width, height);
    this.camera.aspect = width / height;
    // Head to hips, whatever the model's height; step back when the panel is narrow.
    const visible = this.headHeight * 0.5;
    const distance = visible / 2 / Math.tan((this.camera.fov * Math.PI) / 360);
    this.camera.position.set(0, this.headHeight * 0.96, distance * Math.max(1, 0.6 / this.camera.aspect));
    this.camera.lookAt(0, this.headHeight * 0.925, 0);
    this.camera.updateProjectionMatrix();
  }

  /* An avatar_action event from the server. */
  act({ emotion, clip, expression, weight = 1, loop = false }) {
    const gesture = emotion ?? clip;
    this.quiet = 0;
    this.face.set(expression, weight);
    this.body.setGesture(gesture);
    if (this.mixer) this.play(gesture, loop);
  }

  setBusy(busy) {
    this.busy = busy;
    if (busy) this.spoke = false;
  }

  schedule() {
    cancelAnimationFrame(this.frame);
    if (this.disposed || document.hidden) return;
    let last = performance.now();
    const tick = (now) => {
      this.frame = requestAnimationFrame(tick);
      if (now - last < 1000 / MAX_FPS - 2) return;
      const dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      this.update(dt);
      this.renderer.render(this.scene, this.camera);
    };
    this.frame = requestAnimationFrame(tick);
  }

  update(dt) {
    const speaking = this.player.speaking;
    this.spoke ||= speaking;
    this.quiet = speaking || this.busy ? 0 : this.quiet + dt;
    const settle = this.spoke ? SETTLE_SPOKEN : SETTLE_SILENT;
    if (this.quiet > settle && (this.face.amount || this.body.gesture !== "neutral")) {
      this.act({ emotion: "neutral", expression: "neutral" });
      this.quiet = settle;
    }
    for (const axis of ["x", "y"]) this.look[axis] += (this.pointer[axis] - this.look[axis]) * Math.min(1, dt * 4);
    this.gaze.position.copy(this.camera.position);
    this.gaze.position.x += this.look.x * 1.2;
    this.gaze.position.y += this.look.y * 0.7;

    const vowels = this.mouth.update(dt, this.player.getVowelWeights());
    this.pose(dt, Object.values(vowels).reduce((a, b) => a + b, 0));
    this.mixer?.update(dt);
    const faces = this.face.update(dt);
    const talking = Math.max(...Object.values(vowels));
    // Smiles and frowns also move the mouth: ease them off while she speaks so the lips stay readable.
    for (const [name, value] of Object.entries(faces)) this.express(name, value * (1 - 0.45 * talking));
    for (const [name, value] of Object.entries(vowels)) this.express(name, value);
    this.express("blink", this.blinker.update(dt) * (1 - Math.max(0, faces.happy ?? 0)));
    this.vrm.update(dt);
  }

  express(name, value) {
    const manager = this.vrm.expressionManager;
    // VRM 0.x has no standard "surprised"; VRoid models name theirs "Surprised".
    const custom = name[0].toUpperCase() + name.slice(1);
    manager?.setValue(manager.getExpression(name) ? name : custom, value);
  }

  pose(dt, level = 0) {
    const pose = this.body.update(dt, this.look, level);
    const flip = this.legacy ? -1 : 1;
    for (const bone of BONES) {
      const [x, y, z] = pose[bone];
      const node = this.vrm.humanoid.getNormalizedBoneNode(bone);
      // A playing .vrma clip owns the bones it animates; the rest keep the procedural pose.
      if (node && !this.action?.nodes.has(node.name)) node.rotation.set(x * flip, y, z * flip);
    }
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    cancelAnimationFrame(this.frame);
    this.abort.abort();
    this.observer?.disconnect();
    this.mixer?.stopAllAction();
    if (this.vrm) VRMUtils.deepDispose(this.vrm.scene);
    this.renderer.dispose();
    this.renderer.forceContextLoss(); // frees the WebGL context now, not at some later garbage collection
    this.renderer.domElement.remove();
    this.vrm = this.mixer = this.action = null;
    this.clips = {};
  }
}

const clamp = (value) => Math.max(-1, Math.min(1, value));
