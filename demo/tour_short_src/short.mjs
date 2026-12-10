// Short (~90 s) narrated CourtSense tour, recorded via Chrome DevTools screencast.
// node short.mjs says     -> says.json (narration lines for TTS)
// node short.mjs record   -> needs wav/durations.json; writes frames/*.jpg + timeline.json
// Actions are cued to the narration: at("word") resolves when the voice reaches that word (char position ≈ time).
import { spawn } from "node:child_process";
import { writeFileSync, readFileSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const DIR = dirname(fileURLToPath(import.meta.url));
const BASE = "http://127.0.0.1:8765/";
const MID = "dev_M1";
const W = 1920, H = 1080;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const J = JSON.stringify;

let send, ev;
const mouse = (type, p, extra = {}) => send("Input.dispatchMouseEvent", { type, x: p.x, y: p.y, button: type === "mouseMoved" ? (extra.buttons ? "left" : "none") : "left", clickCount: 1, ...extra });
const key = async (code, k = code, vk = 0) => { await send("Input.dispatchKeyEvent", { type: "keyDown", code, key: k, windowsVirtualKeyCode: vk }); await send("Input.dispatchKeyEvent", { type: "keyUp", code, key: k, windowsVirtualKeyCode: vk }); };
async function until(js, timeout = 20000, step = 200) { const t = Date.now(); while (Date.now() - t < timeout) { if (await ev(js)) return true; await sleep(step); } console.log("timeout:", js); return false; }
async function moveTo(sel, text, idx = 0, ms = 650) { const p = await ev(`T.pt(${J(sel)}, ${J(text ?? null)}, ${idx})`); if (!p) { console.log("not found:", sel, text); return null; }
  await ev(`T.move(${p.x}, ${p.y}, ${ms})`); await sleep(ms + 60); await mouse("mouseMoved", p); return p; }
async function click(sel, text, idx = 0) { const p = await moveTo(sel, text, idx); if (!p) return false;
  await ev("T.ripple()"); await mouse("mousePressed", p); await sleep(60); await mouse("mouseReleased", p); await sleep(200); return true; }
async function hoverPath(sel, text, idx = 0, hold = 800) { const p = await moveTo(sel, text, idx, 500); await sleep(hold); return p; }
async function drag(p, dx, dy, steps = 40, ms = 1600) { await ev(`T.move(${p.x}, ${p.y}, 450)`); await sleep(500); await mouse("mouseMoved", p); await mouse("mousePressed", p);
  for (let i = 1; i <= steps; i++) { const q = { x: Math.round(p.x + (dx * i) / steps), y: Math.round(p.y + (dy * i) / steps) }; await ev(`T.move(${q.x}, ${q.y}, ${Math.round(ms / steps)})`); await mouse("mouseMoved", q, { buttons: 1 }); await sleep(ms / steps); }
  await mouse("mouseReleased", { x: p.x + dx, y: p.y + dy }); }
const cap = (k, t, pos = "") => ev(`T.cap(${J(k)}, ${J(t)}, ${J(pos)})`);
const videoReady = () => until("(() => { const v = document.querySelector('video'); return v && v.readyState >= 3; })()", 30000);
const markCard = (attr, inner = "") => ev(`[...document.querySelectorAll('.mcard')].find(c => c.textContent.includes('FinalM'))${inner ? `?.querySelector(${J(inner)})` : ""}?.setAttribute('data-tz', ${J(attr)})`);

// ------------------------------------------------------------------ the tour
const beats = [
  { id: "intro", say: "This is Court Sense. Padel analytics, from a single camera.",
    run: async () => {} },
  { id: "pipe", say: "Upload a match, and a twelve-stage A.I. pipeline takes over. It calibrates the court, tracks all four players, finds the ball in every frame, fits each shot's real flight in three-D, and turns every stroke into rallies, points, and a score.",
    run: async (at) => { await ev("T.uncard(); T.cursor(false)"); await sleep(500); await ev("T.pipe()");
      const cues = [["Upload", 1], ["calibrates", 2], ["tracks", 3], ["finds", 4], ["fits", 5], ["flight", 6], ["three-D", 7], ["turns", 8], ["stroke", 9], ["points", 10], ["score", 11]];
      for (const [w, n] of cues) { await at(w); await ev(`T.pipeTo(${n})`); }
      await sleep(700); await ev("T.pipeTo(12)"); await sleep(700); await ev("T.pipeFlow()"); } },
  { id: "open", say: "Open a match, and you're in the broadcast view.",
    run: async () => { await ev("T.unpipe(); T.cursor(true)"); await sleep(400); await cap("01 · BROADCAST VIEW", "Open any analysed match");
      await markCard("open", "a.btn.primary"); await click("[data-tz=open]"); await videoReady(); await ev("window.scrollTo(0, 0)"); await sleep(300);
      await ev("document.querySelector('video').play()"); await ev("T.move(1700, 1000, 600)"); } },
  { id: "ovl", say: "Glowing silhouettes and floor rings follow every player, every shot is called live, and the ball's true flight is drawn on the court, with its net clearance and landing spot.",
    run: async (at) => { await cap("01 · BROADCAST VIEW", "Live silhouettes · floor rings · speed arcs · shot calls"); await ev("T.spot('.bc-stage', null, 'LIVE OVERLAYS', 4)");
      await at("true"); await cap("01 · BROADCAST VIEW", "True 3D ball flight · net clearance · landing spot"); } },
  { id: "hud", say: "The live dashboard follows along: the current rally, each player's speed and distance, and a court heatmap.",
    run: async (at) => { await cap("02 · LIVE DASHBOARD", "Rally card · player speed dials · court heatmap"); await ev("T.spot('.bc-side', null, 'LIVE DASHBOARD', 6)");
      await at("current"); await ev("T.spot('.bc-rally', null, 'RALLY', 6)"); await at("each"); await ev("T.spot('.bc-players', null, 'PLAYERS', 6)");
      await at("court heatmap"); await ev("T.spot('.bc-courtcard', null, 'HEATMAP', 6)"); } },
  { id: "controls", say: "Smart slow motion kicks in around every hit, and one click jumps to the next rally.",
    run: async (at) => { await ev("T.unspot(); T.noscroll = true"); await cap("03 · CONTROLS", "Smart slow-mo around every hit · jump rally to rally", "top");
      await ev("(() => { const r = document.querySelector('.bc-togglebar').getBoundingClientRect(); window.scrollTo({ top: Math.max(0, scrollY + r.bottom - innerHeight + 14), behavior: 'smooth' }); })()"); await sleep(700);
      await click(".bc-modes button", "SLOW-MO"); await ev("T.spot('.bc-modes button', null, '', 5)");
      await at("one click"); await ev("T.unspot()"); await click(".bc-controls button[title='next rally']"); } },
  { id: "r3d", say: "Any rally can be rebuilt in three-D, and replayed from any angle.",
    run: async (at) => { await ev("T.uncap(); T.noscroll = false"); await ev("T.scrollEl('.analysis', null, 'start', 20)");
      await cap("04 · 3D REPLAY", "The rally rebuilt in 3D · orbit · switch camera views"); await sleep(700);
      const p = await ev("(() => { const r = document.querySelector('#three').getBoundingClientRect(); return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) }; })()");
      await drag(p, 360, -50, 36, 1700); await sleep(300); await click(".toolbar button", "top view"); } },
  { id: "shots", say: "The shot explorer finds any shot in seconds. Here, every overhead above sixty kilometres an hour.",
    run: async (at) => { await cap("05 · SHOT EXPLORER", "Filter every shot by player, stroke and speed"); await ev("T.scrollEl('.analysis', null, 'start', 20)"); await click(".tabs button", "Shots");
      await at("Here"); await click(".chips.sel .chip", "overhead");
      const p = await moveTo(".spf input", null, 0, 450); if (p) { for (let v = 5; v <= 60; v += 5) { await ev(`(() => { const s = document.querySelector('.spf input'); s.value = ${v}; s.dispatchEvent(new Event('input', { bubbles: true })); const r = s.getBoundingClientRect(); T.move(r.left + r.width * ${v} / 150, r.top + r.height / 2, 70); })()`); await sleep(75); }
        await ev("document.querySelector('.spf input').dispatchEvent(new Event('change', { bubbles: true }))"); }
      await sleep(600); await hoverPath(".shotlist .shot", null, 0, 900); await hoverPath(".shotlist .shot", null, 1, 900); } },
  { id: "stats", say: "And the stats break down every player, every court zone, and how each point was won.",
    run: async () => { await cap("06 · STATS", "Per-player metrics · court zones · how points were won"); await click(".tabs button", "Stats"); await sleep(1100);
      await ev("window.scrollBy({ top: 420, behavior: 'smooth' })"); await sleep(2000); await ev("window.scrollBy({ top: 380, behavior: 'smooth' })"); } },
  { id: "show", say: "And for an audience, there's Showtime: a full-screen show that introduces the players, then counts down the best rallies.",
    run: async () => { await cap("07 · SHOWTIME", "A full-screen, auto-directed show for an audience"); await ev(`location.hash = ${J(`#/m/${MID}`)}`); await videoReady(); await sleep(400);
      await click(".btn.showtime"); await until("!!document.querySelector('.choices .big.hl')", 20000, 100); await sleep(500); await click(".choices .big.hl"); await ev("T.cursor(false)"); } },
  { id: "showplay", pre: async () => { const t = Date.now(); while (Date.now() - t < 40000 && !(await ev("!!document.querySelector('.st-bug.on')"))) {
        if (Date.now() - t > 1200) { await key("ArrowRight", "ArrowRight", 39); await sleep(2200); } else await sleep(100); } },   // skip ahead to the first rally
    say: "Every rally plays with a live score bug and shot ticker, and slows down for the big hits.",
    run: async () => { await cap("07 · SHOWTIME", "Score bug · live shot ticker · automatic slow motion"); }, pad: 1200 },
  { id: "showpoint", pre: async () => {
      await until("!!document.querySelector('.st-card.point.on')", 30000, 100); await sleep(400); },
    say: "After each point: who won it, the numbers that matter, and an instant three-D replay.",
    run: async () => { await cap("07 · SHOWTIME", "Point card · key numbers · instant 3D replay"); }, pad: 1500 },
  { id: "outro", say: "Court Sense. Every rally, measured.",
    run: async () => { await ev("T.uncap()"); await ev(`T.card("", "Every rally, measured.", "players · ball in 3D · strokes · rallies · score · from one fixed camera", true)`); }, pad: 2600 },
];

const mode = process.argv[2];
const arg = (k) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : null; };
const FROM = arg("--from"), TO = arg("--to"), DRY = process.argv.includes("--dry");
if (mode === "says") { writeFileSync(join(DIR, "says.json"), J(beats.map((b) => ({ id: b.id, say: b.say })), null, 1)); console.log(beats.length, "lines"); process.exit(0); }

const durs = JSON.parse(readFileSync(join(DIR, "wav", "durations.json"), "utf8").replace(/^\uFEFF/, ""));
const framesDir = join(DIR, "frames"); rmSync(framesDir, { recursive: true, force: true }); mkdirSync(framesDir);
const port = 9400 + Math.floor(Math.random() * 400);
const prof = mkdtempSync(join(tmpdir(), "cdp-"));
const chrome = spawn("C:/Program Files/Google/Chrome/Application/chrome.exe",
  ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`, `--window-size=${W},${H}`, "--hide-scrollbars", "--force-device-scale-factor=1",
   "--autoplay-policy=no-user-gesture-required", "--enable-gpu-rasterization", "--ignore-gpu-blocklist", "about:blank"], { stdio: "ignore" });
let target;
for (let i = 0; i < 60 && !target; i++) { await sleep(200); try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch {} }
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0; const pend = new Map(); const frames = []; let nf = 0;
ws.onmessage = (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m.result ?? { error: m.error }); pend.delete(m.id); }
  if (m.method === "Page.screencastFrame") { const ts = m.params.metadata.timestamp;
    if (!frames.length || ts - frames.at(-1)[0] >= 1 / 45) { const f = `${String(nf++).padStart(6, "0")}.jpg`; writeFileSync(join(framesDir, f), Buffer.from(m.params.data, "base64")); frames.push([ts, f, Date.now() / 1000]); }
    ws.send(J({ id: ++id, method: "Page.screencastFrameAck", params: { sessionId: m.params.sessionId } })); }
  if (m.method === "Runtime.exceptionThrown") console.log("EXC", J(m.params.exceptionDetails).slice(0, 300));
};
send = (method, params = {}) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(J({ id: i, method, params })); });
ev = async (expr) => { const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }); if (r?.exceptionDetails) console.log("JSERR", expr.slice(0, 80), J(r.exceptionDetails).slice(0, 300)); return r?.result?.value; };
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: BASE });
await sleep(3500);
await ev(readFileSync(join(DIR, "overlay.js"), "utf8"));
await ev(`T.card("A PRODUCT TOUR", "Court Sense", "Padel analytics from a single fixed camera", true)`);
await sleep(1500);
if (!DRY) await send("Page.startScreencast", { format: "jpeg", quality: 84, maxWidth: W, maxHeight: H, everyNthFrame: 1 });
await sleep(800);
const marks = [];
const t0 = Date.now() / 1000;
let on = !FROM; if (FROM) { await ev("T.uncard()"); await sleep(800); }
for (const b of beats) {
  if (b.id === FROM) on = true;
  if (!on) continue;
  if (b.pre) await b.pre();
  const dur = durs[b.id], start = Date.now();
  // narration starts ~150 ms after the mark (see assemble.py); a word's time ≈ its char position share of the line
  const at = async (w) => { const i = b.say.indexOf(w); if (i < 0) { console.log("cue missing:", b.id, w); return; }
    const due = start + 150 + (i / b.say.length) * dur * 1000; const wait = due - Date.now(); if (wait > 0) await sleep(wait); };
  marks.push({ id: b.id, t: start / 1000, dur });
  console.log(`${(start / 1000 - t0).toFixed(1)}s  ${b.id}  (${dur.toFixed(1)}s)`);
  await Promise.all([b.run ? b.run(at).catch((e) => console.log("ERR", b.id, e.message)) : null, sleep(dur * 1000 + (b.pad ?? 600))]);
  if (b.id === TO) break;
}
await sleep(400);
await send("Page.stopScreencast");
marks.push({ id: "end", t: Date.now() / 1000, dur: 0 });
writeFileSync(join(DIR, "timeline.json"), J({ frames, marks }));
console.log("frames", frames.length, "span", (frames.at(-1)?.[0] - frames[0]?.[0]).toFixed(1), "s");
if (DRY) { const shot = await send("Page.captureScreenshot", { format: "jpeg", quality: 80 }); writeFileSync(join(DIR, "dry_end.jpg"), Buffer.from(shot.data, "base64")); }
ws.close(); chrome.kill(); process.exit(0);
