"use strict";

const $ = (id) => document.getElementById(id);
const THINK = { auto: null, fast: false, think: true };
const SESSION_KEY = "sora.session";

let sessionId = localStorage.getItem(SESSION_KEY) || newSession();
let socket = null;
let turn = null; // { id, root, body, thinking, tools, pills }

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
  $("stop").disabled = !busy;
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

const handlers = {
  status(event) { startTurn(event.turn_id); },
  thinking_delta(event) { turn.details.hidden = false; grow(turn.thinking, event.text); },
  token_delta(event) { grow(turn.body, event.text); },
  subtitle_chunk(event) { $("subtitle").textContent = event.text; },
  avatar_action(event) { $("emotion").textContent = event.emotion || event.clip; },
  tool_status(event) { toolPill(event); },
  turn_done() { endTurn(); refreshRag(); },
  cancelled() { endTurn(); addNote("Stopped."); },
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

function connect() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${scheme}://${location.host}/ws/chat`);
  socket.onopen = () => {
    setConnected(true);
    refreshModules();
    refreshRag();
  };
  socket.onmessage = (message) => onEvent(JSON.parse(message.data));
  socket.onclose = () => {
    setConnected(false);
    endTurn();
    setTimeout(connect, 2000);
  };
}

function setConnected(on) {
  $("connection").classList.toggle("on", on);
  $("connection").setAttribute("aria-label", on ? "Connected" : "Disconnected");
  $("send").disabled = !on;
}

function sendChat() {
  const text = $("input").value.trim();
  if (!text || socket.readyState !== WebSocket.OPEN) return;
  const mode = document.querySelector("input[name=think]:checked").value;
  addUser(text);
  socket.send(JSON.stringify({ type: "chat", session_id: sessionId, text, think: THINK[mode] }));
  $("input").value = "";
  $("subtitle").textContent = "";
}

function stopTurn() {
  if (turn) socket.send(JSON.stringify({ type: "cancel", turn_id: turn.id }));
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
  sessionId = newSession();
  $("log").replaceChildren();
  $("subtitle").textContent = "";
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
  ttft_ms: "First token", first_text_ms: "First visible text", total_ms: "Total", tok_per_s: "Speed", cache_n: "Cached prompt tokens",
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
    $("brain").textContent = brain ? brain.name : "No brain enabled";
  } catch (error) {
    showModuleError(error.message);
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
$("stop").addEventListener("click", stopTurn);
$("clear").addEventListener("click", clearChat);

loadHistory();
connect();
