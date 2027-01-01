import { Microphone, Player } from "./audio.js";

const $ = (id) => document.getElementById(id);
const THINK = { auto: null, fast: false, think: true };
const SESSION_KEY = "sora.session";
const RETRY_MS = 2000;

let sessionId = localStorage.getItem(SESSION_KEY) || newSession();
let socket = null;
let turn = null; // { id, root, body, thinking, tools, pills }
let avatar = null; // the 3D avatar, while avatar_vrm is on
let talking = false; // push-to-talk key or button held

const player = new Player();
const microphone = new Microphone((pcm) => {
  if (isOpen()) socket.send(pcm);
});

const isOpen = () => socket !== null && socket.readyState === WebSocket.OPEN;

function newSession() {
  const id = crypto.randomUUID();
  localStorage.setItem(SESSION_KEY, id);
  return id;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const data = response.status === 204 ? null : await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data && typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`;
    throw new Error([detail, ...((data && data.suggestions) || [])].join(" · "));
  }
  return data;
}

/* ---------- chat ---------- */

function append(node) {
  const log = $("log");
  const pinned = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
  log.append(node);
  if (pinned) log.scrollTop = log.scrollHeight;
}

function addUser(text) {
  const message = el("div", "message user");
  message.append(el("div", "body", text));
  append(message);
}

function addNote(text, isError) {
  append(el("div", isError ? "note error" : "note", text));
}

function startTurn(id) {
  const root = el("div", "message");
  const details = el("details");
  details.hidden = true;
  const thinking = el("div", "body");
  details.append(el("summary", "", "Thinking..."), thinking);
  const tools = el("div", "tools");
  const body = el("div", "body");
  root.append(details, tools, body);
  append(root);
  player.setTurn(id);
  turn = { id, root, details, thinking, tools, body, pills: new Map() };
  setBusy(true);
}

function endTurn() {
  if (turn) {
    turn.details.querySelector("summary").textContent = "Thoughts";
    if (!turn.root.textContent.replace("Thoughts", "").trim()) turn.root.remove();
  }
  turn = null;
  setBusy(false);
}

function setBusy(busy) {
  $("stop").disabled = !busy && !player.speaking;
  avatar?.setBusy(busy);
}

function grow(node, text) {
  const log = $("log");
  const pinned = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
  node.append(text);
  if (pinned) log.scrollTop = log.scrollHeight;
}

function toolPill(event) {
  let pill = turn.pills.get(event.name);
  if (!pill) {
    pill = el("span", "pill");
    turn.pills.set(event.name, pill);
    turn.tools.append(pill);
  }
  pill.className = `pill ${event.state}`;
  pill.textContent = `${event.name}: ${event.state}`;
}

/* Timed events belong to the audio sent right after them, which may play seconds later. */
function whenDue(event, show) {
  if (event.timed) player.whenHeard(show);
  else show();
}

const handlers = {
  status(event) { startTurn(event.turn_id); },
  thinking_delta(event) { turn.details.hidden = false; grow(turn.thinking, event.text); },
  token_delta(event) { grow(turn.body, event.text); },
  subtitle_chunk(event) { whenDue(event, () => { $("subtitle").textContent = event.text; }); },
  avatar_action(event) {
    whenDue(event, () => { $("emotion").textContent = event.emotion || event.clip; avatar?.act(event); });
  },
  tool_status(event) { toolPill(event); },
  turn_done() { endTurn(); refreshRag(); },
  transcript(event) { addUser(event.text); },
  cancelled(event) {
    if (event.turn_id === player.activeTurnId) player.flush();
    endTurn();
    addNote("Stopped.");
  },
  error(event) { if (event.turn_id) endTurn(); addNote(event.message, true); },
  module_updated() { refreshModules(); },
  telemetry(event) { showTelemetry(event); },
};

const TURN_SCOPED = new Set(["thinking_delta", "token_delta", "subtitle_chunk", "avatar_action", "tool_status"]);

function onEvent(event) {
  if (TURN_SCOPED.has(event.type) && (!turn || event.turn_id !== turn.id)) return; // stale turn
  const handler = handlers[event.type];
  if (handler) handler(event);
}

async function serverIsUp() {
  try {
    const { telemetry } = await api("/api/health", { signal: AbortSignal.timeout(3000) });
    showTelemetry(telemetry);
    return true;
  } catch {
    return false;
  }
}

/* Firefox delays WebSockets to a host after failed attempts, up to a minute and across reloads.
   So never open one blindly: poll over HTTP, which has no such penalty, until the server answers. */
async function connect() {
  while (!(await serverIsUp())) await new Promise((resolve) => setTimeout(resolve, RETRY_MS));
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${scheme}://${location.host}/ws/chat`);
  socket.binaryType = "arraybuffer";
  socket.onopen = () => {
    setConnected(true);
    refreshModules();
    refreshRag();
    if (player.muted) sendSpeaker();
    if (microphone.active) sendVadMode();
  };
  socket.onmessage = (message) => {
    if (message.data instanceof ArrayBuffer) player.play(message.data);
    else onEvent(JSON.parse(message.data));
  };
  socket.onclose = () => {
    setConnected(false);
    player.flush();
    endTurn();
    setTimeout(connect, RETRY_MS);
  };
}

function setConnected(on) {
  $("connection").classList.toggle("on", on);
  $("connection").textContent = on ? "" : "Connecting...";
  $("send").disabled = !on;
}

const chosen = (name) => document.querySelector(`input[name=${name}]:checked`).value;
const sendJson = (event) => {
  if (isOpen()) socket.send(JSON.stringify(event));
};

function sendChat() {
  const text = $("input").value.trim();
  if (!text || !isOpen()) return;
  player.unlock();
  addUser(text);
  sendJson({ type: "chat", session_id: sessionId, text, think: THINK[chosen("think")] });
  $("input").value = "";
  $("subtitle").textContent = "";
}

function stopTurn() {
  const turnId = turn ? turn.id : player.activeTurnId;
  player.flush(); // silence at once; the server confirms with "cancelled"
  if (turnId !== null) sendJson({ type: "cancel", turn_id: turnId });
}

/* ---------- voice ---------- */

function sendVadMode() {
  sendJson({ type: "vad_mode", mode: chosen("vad"), session_id: sessionId, think: THINK[chosen("think")] });
}

function sendSpeaker() {
  sendJson({ type: "speaker", muted: player.muted });
}

function showMic() {
  $("mic").textContent = microphone.active ? "Mic on" : "Mic off";
  $("mic").setAttribute("aria-pressed", String(microphone.active));
  $("talk").hidden = !microphone.active || chosen("vad") !== "push_to_talk";
}

async function toggleMic() {
  player.unlock();
  if (microphone.active) {
    setTalking(false);
    microphone.stop();
  } else {
    try {
      await microphone.start();
      sendVadMode();
    } catch (error) {
      addNote(`Microphone unavailable: ${error.message}`, true);
    }
  }
  showMic();
}

function toggleSpeaker() {
  player.unlock();
  player.setMuted(!player.muted);
  $("speaker").textContent = player.muted ? "Speaker off" : "Speaker on";
  $("speaker").setAttribute("aria-pressed", String(!player.muted));
  sendSpeaker();
}

function setTalking(on) {
  if (on === talking || (on && (!microphone.active || chosen("vad") !== "push_to_talk"))) return;
  talking = on;
  $("talk").classList.toggle("held", on);
  if (on) {
    player.flush();
    sendJson({ type: "ptt_start" });
  } else {
    sendJson({ type: "ptt_stop" });
  }
}

const usesSpace = (node) => node.closest("input, textarea, button, select, summary, [contenteditable]");

function drawLevels() {
  $("mic-level").value = Math.min(1, microphone.level * 6);
  $("output-level").value = player.muted ? 0 : Math.min(1, player.getOutputRms() * 6);
  if (!turn) $("stop").disabled = !player.speaking;
  requestAnimationFrame(drawLevels);
}

async function loadHistory() {
  try {
    const { turns } = await api(`/api/sessions/${sessionId}`);
    for (const entry of turns) {
      if (entry.role === "user") {
        addUser(entry.content);
      } else {
        const message = el("div", "message");
        message.append(el("div", "body", entry.content));
        if (entry.metadata.interrupted) message.append(el("div", "note", "Interrupted"));
        append(message);
      }
    }
  } catch (error) {
    addNote(`Could not load history: ${error.message}`, true);
  }
}

async function clearChat() {
  stopTurn();
  try {
    await api(`/api/sessions/${sessionId}`, { method: "DELETE" });
  } catch (error) {
    addNote(`Could not clear the chat: ${error.message}`, true);
    return;
  }
  startNewChat();
}

function startNewChat() {
  sessionId = newSession();
  if (microphone.active) sendVadMode(); // spoken turns go to the new session
  $("log").replaceChildren();
  $("subtitle").textContent = "";
}

async function clearMemory() {
  if (!confirm("Make Sora forget everything?\n\nThis deletes all saved chats and everything she remembers about you. "
    + "Your knowledge files stay. It cannot be undone.")) return;
  player.flush();
  try {
    const gone = await api("/api/memory", { method: "DELETE" });
    startNewChat();
    addNote(`Memory cleared: ${gone.memories} memories and ${gone.messages} chat messages deleted.`);
  } catch (error) {
    addNote(`Could not clear her memory: ${error.message}`, true);
  }
  refreshRag();
}

/* ---------- sidebar ---------- */

function meter(label, value, max, unit) {
  const box = el("div", "meter");
  const row = el("div");
  row.append(el("span", "", label), el("span", "", unit === "%" ? `${Math.round(value)}%` : `${value} / ${max} ${unit}`));
  const bar = el("progress", value > max ? "over" : "");
  bar.max = max || 1;
  bar.value = value;
  bar.setAttribute("aria-label", label);
  box.append(row, bar);
  return box;
}

const TIMING_LABELS = {
  stt_ms: "Speech to text", ttft_ms: "First token", ttfa_ms: "First audio", clause_to_audio_ms: "Clause to audio", first_text_ms: "First visible text", total_ms: "Total", tok_per_s: "Speed", cache_n: "Cached prompt tokens",
  perception_ms: "Perception", context_ms: "Context", brain_and_tools_ms: "Brain and tools",
  output_ms: "Output", background_ms: "Background",
};

function showTelemetry(t) {
  $("meters").replaceChildren(
    meter("VRAM in use (budget)", t.vram_used_mb, t.vram_budget_mb, "MB"),
    meter("RAM", t.ram_used_mb, t.ram_total_mb, "MB"),
    meter("CPU", t.cpu_pct, 100, "%"),
  );
  $("vram-warning").hidden = !t.vram_warning;
  $("vram-warning").textContent = t.vram_warning || "";
  const last = t.last_turn || {};
  const rows = [];
  for (const [key, label] of Object.entries(TIMING_LABELS)) {
    if (last[key] === undefined) continue;
    const unit = key.endsWith("_ms") ? " ms" : key === "tok_per_s" ? " tok/s" : "";
    rows.push(el("dt", "", label), el("dd", "", `${last[key]}${unit}`));
  }
  $("timings").replaceChildren(...(rows.length ? rows : [el("dt", "", "No turns yet")]));
}

function moduleRow(module) {
  const item = el("li");
  const label = el("label");
  const box = el("input");
  box.type = "checkbox";
  box.checked = module.enabled;
  box.addEventListener("change", () => toggleModule(module.name, box.checked));
  label.append(el("span", "", module.name));
  if (module.active_brain) label.append(el("span", "badge active", "Active brain"));
  label.append(el("span", "badge", module.device.toUpperCase()), box);
  const state = module.loaded ? "loaded" : "off";
  item.append(label, el("div", "muted", `${module.stage} · VRAM ${module.est_vram_mb} MB · RAM ${module.est_ram_mb} MB · ${state}`));
  if (module.blocked_reason) item.append(el("div", "warning", module.blocked_reason));
  return item;
}

async function refreshModules() {
  try {
    const { modules } = await api("/api/modules");
    $("modules").replaceChildren(...modules.map(moduleRow));
    const brain = modules.find((m) => m.active_brain);
    syncAvatar(modules.find((m) => m.name === "avatar_vrm"));
    $("brain").textContent = brain ? brain.name : "No brain enabled";
  } catch (error) {
    showModuleError(error.message);
  }
}

/* Matches the avatar panel to its module. Three.js is fetched only when it is needed. */
let avatarWanted = false;
async function syncAvatar(module) {
  const wanted = Boolean(module && module.loaded);
  const problem = module && module.blocked_reason;
  $("avatar").hidden = !wanted && !problem;
  if (wanted === avatarWanted && !problem) return;
  avatarWanted = wanted;
  avatar?.dispose();
  avatar = null;
  $("avatar-note").textContent = problem || (wanted ? "Loading avatar..." : "");
  if (!wanted) return;
  let loading = null;
  try {
    const [{ Avatar }, info] = await Promise.all([import("./avatar.js"), api("/api/avatar")]);
    if (!avatarWanted) return;
    avatar = loading = new Avatar($("avatar"), player);
    avatar.setBusy(turn !== null);
    await loading.load(info);
    if (avatar === loading) $("avatar-note").textContent = "";
  } catch (error) {
    loading?.dispose();
    if (loading && avatar !== loading) return; // switched off meanwhile
    avatar = null;
    $("avatar-note").textContent = `Avatar unavailable: ${error.message}`;
  }
}

function showModuleError(text) {
  $("module-error").hidden = !text;
  $("module-error").textContent = text;
}

async function toggleModule(name, enabled) {
  showModuleError("");
  try {
    await api(`/api/modules/${name}/toggle`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    });
  } catch (error) {
    showModuleError(error.message);
  }
  refreshModules();
  refreshRag();
}

async function refreshRag() {
  try {
    const s = await api("/api/rag/stats");
    $("rag-stats").textContent = `${s.knowledge_documents} documents, ${s.knowledge_chunks} chunks, ${s.memory_entries} memories`;
  } catch (error) {
    $("rag-stats").textContent = error.message;
  }
}

async function ragAction(pending, action) {
  $("rag-message").textContent = pending;
  try {
    $("rag-message").textContent = await action();
  } catch (error) {
    $("rag-message").textContent = error.message;
  }
  refreshRag();
}

$("upload").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  ragAction(`Indexing ${file.name}...`, async () => {
    const body = new FormData();
    body.append("file", file);
    const r = await api("/api/rag/upload", { method: "POST", body });
    return r.chunks_indexed ? `Indexed ${r.file} (${r.chunks_indexed} chunks).` : `${r.file} has no new content.`;
  });
});

$("sync").addEventListener("click", () => ragAction("Syncing...", async () => {
  const r = await api("/api/rag/sync", { method: "POST" });
  const failed = r.failed.length ? ` Failed: ${r.failed.map((f) => f.source).join(", ")}.` : "";
  return `${r.indexed} indexed, ${r.unchanged} unchanged, ${r.removed} removed.${failed}`;
}));

$("composer").addEventListener("submit", (event) => { event.preventDefault(); sendChat(); });
$("input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); sendChat(); }
});
for (const radio of document.querySelectorAll("input[name=vad], input[name=think]")) {
  radio.addEventListener("change", () => {
    setTalking(false);
    if (microphone.active) sendVadMode();
    showMic();
  });
}
$("mic").addEventListener("click", toggleMic);
$("speaker").addEventListener("click", toggleSpeaker);
$("talk").addEventListener("pointerdown", () => setTalking(true));
$("talk").addEventListener("keydown", (event) => { if (event.key === " ") { event.preventDefault(); setTalking(true); } });
$("talk").addEventListener("keyup", (event) => { if (event.key === " ") setTalking(false); });
addEventListener("pointerup", () => setTalking(false));
addEventListener("blur", () => setTalking(false));
addEventListener("keydown", (event) => {
  if (event.key !== " " || usesSpace(event.target) || chosen("vad") !== "push_to_talk" || !microphone.active) return;
  event.preventDefault();
  setTalking(true);
});
addEventListener("keyup", (event) => { if (event.key === " ") setTalking(false); });
$("stop").addEventListener("click", stopTurn);
$("clear").addEventListener("click", clearChat);
$("forget").addEventListener("click", clearMemory);

setConnected(false);
loadHistory();
refreshModules(); // the sidebar must not depend on the WebSocket
refreshRag();
connect();
drawLevels();
