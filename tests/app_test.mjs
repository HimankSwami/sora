/* Run by pytest: page startup while the server is down, then up.
   Firefox penalizes failed WebSocket attempts, so none may be made until HTTP answers. */
import assert from "node:assert/strict";

const nodes = new Map();
function element() {
  const node = {
    classList: { toggle() {} }, style: {}, children: [], textContent: "", value: "", hidden: false,
    addEventListener() {}, setAttribute() {}, remove() {},
    append(...items) { node.children.push(...items); },
    replaceChildren(...items) { node.children = items; },
    querySelector: element,
  };
  return node;
}
const byId = (id) => nodes.get(id) ?? nodes.set(id, element()).get(id);
globalThis.document = {
  getElementById: byId, createElement: element, querySelectorAll: () => [], querySelector: () => ({ value: "auto" }),
};
globalThis.location = { protocol: "http:", host: "127.0.0.1:8000" };
globalThis.addEventListener = () => {};
globalThis.requestAnimationFrame = () => {};
const stored = {};
Object.defineProperty(globalThis, "localStorage", {
  value: { getItem: (k) => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; } },
});

const sockets = [];
globalThis.WebSocket = class {
  static OPEN = 1;
  readyState = 0;
  constructor(url) { this.url = url; sockets.push(this); }
  send() {}
};
let up = false;
const replies = {
  "/api/health": { telemetry: { vram_used_mb: 1, vram_budget_mb: 2, ram_used_mb: 1, ram_total_mb: 2, cpu_pct: 3 } },
  "/api/modules": { modules: [{ name: "persona", device: "cpu", enabled: true, loaded: true }] },
  "/api/rag/stats": { knowledge_documents: 0, knowledge_chunks: 0, memory_entries: 0 },
};
globalThis.fetch = async (path) => {
  if (!up) throw new TypeError("NetworkError");
  return { ok: true, status: 200, json: async () => replies[path] ?? { turns: [] } };
};
const delays = [];
globalThis.setTimeout = (callback, ms) => { delays.push(ms); setImmediate(callback); };
const settle = async () => { for (let i = 0; i < 20; i++) await new Promise(setImmediate); };

await import("../web/app.js");
await settle();
assert.equal(sockets.length, 0, "no WebSocket while the server is down");
assert.ok(delays.length > 1 && delays.every((ms) => ms === 2000), "keeps polling at a steady pace");
assert.equal(byId("connection").textContent, "Connecting...");

up = true;
await settle();
assert.equal(sockets.length, 1, "connects once the server answers");
assert.equal(byId("meters").children.length, 3, "resources are shown before the socket opens");

sockets[0].onopen();
await settle();
assert.equal(byId("modules").children.length, 1);
assert.equal(byId("connection").textContent, "");

up = false;
sockets[0].onclose();
await settle();
assert.equal(sockets.length, 1, "a lost server is polled, not hammered with WebSockets");

// A page whose WebSocket is still pending must already have its sidebar.
up = true;
byId("modules").children = [];
await import("../web/app.js?second-load");
await settle();
assert.equal(byId("modules").children.length, 1, "modules load without the WebSocket");
console.log("app.js ok");
process.exit(0);
