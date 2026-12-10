// Records a narrated product tour of the CourtSense web app via Chrome DevTools screencast.
// node tour.mjs says          -> writes says.json (narration lines for TTS)
// node tour.mjs record        -> needs wav/durations.json; writes frames/*.jpg + timeline.json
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
async function moveTo(sel, text, idx = 0, ms = 750) { const p = await ev(`T.pt(${J(sel)}, ${J(text ?? null)}, ${idx})`); if (!p) { console.log("not found:", sel, text); return null; }
  await ev(`T.move(${p.x}, ${p.y}, ${ms})`); await sleep(ms + 60); await mouse("mouseMoved", p); return p; }
async function click(sel, text, idx = 0) { const p = await moveTo(sel, text, idx); if (!p) return false;
  await ev("T.ripple()"); await mouse("mousePressed", p); await sleep(60); await mouse("mouseReleased", p); await sleep(250); return true; }
async function hoverPath(sel, text, idx = 0, hold = 900) { const p = await moveTo(sel, text, idx, 600); await sleep(hold); return p; }
async function drag(p, dx, dy, steps = 40, ms = 1600) { await ev(`T.move(${p.x}, ${p.y}, 500)`); await sleep(560); await mouse("mouseMoved", p); await mouse("mousePressed", p);
  for (let i = 1; i <= steps; i++) { const q = { x: Math.round(p.x + (dx * i) / steps), y: Math.round(p.y + (dy * i) / steps) }; await ev(`T.move(${q.x}, ${q.y}, ${Math.round(ms / steps)})`); await mouse("mouseMoved", q, { buttons: 1 }); await sleep(ms / steps); }
  await mouse("mouseReleased", { x: p.x + dx, y: p.y + dy }); }
const cap = (k, t, pos = "") => ev(`T.cap(${J(k)}, ${J(t)}, ${J(pos)})`);
const route = async (hash) => { await ev(`location.hash = ${J(hash)}`); };
const videoReady = () => until("(() => { const v = document.querySelector('video'); return v && v.readyState >= 3; })()", 30000);

// ------------------------------------------------------------------ the tour
const beats = [
  { id: "intro", say: "This is Court Sense: padel analytics from one fixed camera. In the next few minutes, let's see how the whole application works.",
    run: async () => { await ev(`T.card("A PRODUCT TOUR", "Court Sense", "Padel analytics from a single fixed camera", true)`); } },
  { id: "home", say: "Everything starts on the home page. Drag a match video onto the drop zone, or point to a file on disk, and the analysis starts in the background.",
    run: async () => { await ev("T.uncard()"); await sleep(700); await cap("01 · HOME", "Upload a match: drop a video, or point to a file on disk");
      await sleep(900); await ev("T.scrollEl('.drop', null, 'start', 180)"); await moveTo(".drop"); await ev("T.spot('.drop', null, 'DROP ZONE')"); } },
  { id: "cards", say: "Every analysed match gets a card, with its rallies, its shots, and the fastest shot of the clip.",
    run: async () => { await ev("T.unspot()"); await ev("T.scrollEl('.sechead', null, 'start', 60)");
      await ev(`[...document.querySelectorAll('.mcard')].find(c => c.textContent.includes('FinalM'))?.setAttribute('data-tz', 'card')`);
      await moveTo("[data-tz=card] .stats"); await ev("T.spot('[data-tz=card]', null, 'MATCH CARD')"); } },
  { id: "pipe1", say: "So what happens to a video? It goes through a twelve stage pipeline. First, the court is calibrated, so every pixel maps to real metres. The four players are detected and tracked, and a Track Net model finds the ball in every single frame.",
    run: async () => { await ev("T.unspot(); T.uncap(); T.cursor(false); T.pipe()"); await sleep(2600); await ev("T.pipeTo(1)"); await sleep(1800);
      await ev("T.pipeTo(2)"); await sleep(3200); await ev("T.pipeTo(3)"); await sleep(2600); await ev("T.pipeTo(4)"); } },
  { id: "pipe2", say: "From the ball track we detect hits, floor bounces and glass contacts, fit the real three D flight of every shot, estimate body pose, cut out player silhouettes, recognise every stroke, and group the shots into rallies and points.",
    run: async () => { await ev("T.pipeTo(5)"); await sleep(2900); await ev("T.pipeTo(6)"); await sleep(2700); await ev("T.pipeTo(7)"); await sleep(1500);
      await ev("T.pipeTo(8)"); await sleep(1700); await ev("T.pipeTo(9)"); } },
  { id: "pipe3", say: "Then the statistics are computed, and everything is packaged for the web. Each stage is cached, so a correction only recomputes what changed.",
    run: async () => { await ev("T.pipeTo(10)"); await sleep(1500); await ev("T.pipeTo(11)"); await sleep(1500); await ev("T.pipeTo(12)"); await sleep(1300); await ev("T.pipeFlow()"); } },
  { id: "open", say: "Now let's open a match. This is the broadcast view.",
    run: async () => { await ev("T.unpipe(); T.cursor(true)"); await sleep(500); await cap("02 · BROADCAST VIEW", "Open a match to get the interactive broadcast view");
      await ev(`[...document.querySelectorAll('.mcard')].find(c => c.textContent.includes('FinalM'))?.querySelector('a.btn.primary')?.setAttribute('data-tz', 'open')`);
      await click("[data-tz=open]"); await videoReady(); await ev("window.scrollTo(0, 0)"); await sleep(400);
      await ev("document.querySelector('video').play()"); await ev("T.move(1700, 1000, 600)"); } },
  { id: "ovl", say: "The match plays with live overlays drawn on top of the video: glowing player silhouettes, floor rings with a live speed arc, and a pop-up call for every shot.",
    run: async () => { await cap("02 · BROADCAST VIEW", "Live overlays: silhouettes · floor rings · speed arcs · shot calls"); await sleep(600); await ev("T.spot('.bc-stage', null, 'LIVE OVERLAYS', 4)"); } },
  { id: "arc", say: "Each shot's real three D flight is drawn on the court. The part already flown is solid, the rest is dashed, with the clearance over the net, and where it will land, in metres from the glass.",
    run: async () => { await cap("02 · BROADCAST VIEW", "True 3D ball flight · net clearance · landing distance from the glass"); await sleep(5000); await ev("T.unspot()"); } },
  { id: "hud", say: "On the right, a live dashboard follows the playhead: the rally card with every shot, player cards with live speed dials and distance, and a court heatmap.",
    run: async () => { await cap("02 · LIVE HUD", "Rally card · player cards with speed dials · court heatmap"); await ev("T.spot('.bc-side', null, 'LIVE HUD', 6)");
      await sleep(2600); await ev("T.spot('.bc-rally', null, 'RALLY CARD', 6)"); await sleep(2600); await ev("T.spot('.bc-players', null, 'PLAYER CARDS', 6)"); await sleep(2700); await ev("T.spot('.bc-courtcard', null, 'COURT HEATMAP', 6)"); } },
  { id: "slowmo", say: "Smart slow motion slows the video down automatically around every hit, so you never miss a contact.",
    run: async () => { await ev("T.unspot(); T.noscroll = true"); await cap("03 · CONTROLS", "Smart slow-mo: automatic slow motion around every hit", "top");
      await ev("(() => { const r = document.querySelector('.bc-togglebar').getBoundingClientRect(); window.scrollTo({ top: Math.max(0, scrollY + r.bottom - innerHeight + 14), behavior: 'smooth' }); })()"); await sleep(900);
      await click(".bc-modes button", "SLOW-MO"); await ev("T.spot('.bc-modes button', null, '', 5)"); } },
  { id: "skip", say: "The skip buttons jump straight from one rally to the next, and skip dead time removes the pauses between points.",
    run: async () => { await ev("T.unspot()"); await cap("03 · CONTROLS", "Jump rally to rally · skip the dead time between points", "top"); await click(".bc-controls button[title='next rally']"); await sleep(1800);
      await moveTo(".bc-modes button", "SKIP DEAD"); await ev("T.spot('.bc-modes button', 'SKIP DEAD', '', 5)"); } },
  { id: "toggles", say: "Every overlay layer can be switched on or off on its own.",
    run: async () => { await ev("T.unspot()"); await cap("03 · CONTROLS", "Every overlay layer can be switched on or off", "top");
      await click(".bc-togglebar .tg", "silhouettes"); await sleep(700); await click(".bc-togglebar .tg", "rings"); await sleep(700); await click(".bc-togglebar .tg", "path"); await sleep(1300);
      await click(".bc-togglebar .tg", "silhouettes"); await click(".bc-togglebar .tg", "rings"); await click(".bc-togglebar .tg", "path"); } },
  { id: "spotlight", say: "And clicking a player card puts a spotlight on that player.",
    run: async () => { await cap("03 · CONTROLS", "Click a player card to spotlight that player", "top"); await click(".bc-players > *", null, 3); } },
  { id: "r3d", say: "Below the video are the analysis tabs. The three D replay rebuilds the rally in a virtual court, with the ball's flight, the shot arcs and the players' poses. You can orbit it freely, or jump between camera views.",
    run: async () => { await click(".bc-players > *", null, 3); await ev("T.uncap(); T.noscroll = false"); await ev("T.scrollEl('.analysis', null, 'start', 20)");
      await cap("04 · 3D REPLAY", "The rally rebuilt in 3D: orbit, zoom and switch camera views");
      await sleep(1500); const p = await ev("(() => { const r = document.querySelector('#three').getBoundingClientRect(); return { x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) }; })()");
      await drag(p, 380, -60, 45, 2200); await sleep(600); await click(".toolbar button", "top view"); await sleep(2200); await click(".toolbar button", "side view"); await sleep(2000); await click(".toolbar button", "broadcast view"); } },
  { id: "rallies", say: "The rallies tab shows the momentum of the match, and one card per rally: the ball's path on a mini court, every stroke, and the score before and after. If an outcome is wrong, one click corrects the winner.",
    run: async () => { await cap("05 · RALLIES", "Momentum strip · a card per rally · one-click winner corrections"); await ev("T.scrollEl('.analysis', null, 'start', 20)"); await click(".tabs button", "Rallies");
      await sleep(900); await ev("T.spot('.momentum', null, 'MOMENTUM', 6)"); await sleep(2500); await ev("T.unspot()");
      await hoverPath(".rgrid > *", null, 0, 1600); await hoverPath(".rgrid > *", null, 1, 1600); await moveTo(".fix button.A"); await ev("T.spot('.fix', null, 'CORRECT THE WINNER', 6)"); } },
  { id: "shots", say: "The shot explorer filters every shot by player, stroke type and speed. Here are the overheads above sixty kilometres per hour. Hover one to trace it on the court.",
    run: async () => { await ev("T.unspot()"); await cap("06 · SHOT EXPLORER", "Filter every shot by player, stroke and speed"); await ev("T.scrollEl('.analysis', null, 'start', 20)"); await click(".tabs button", "Shots");
      await sleep(1600); await click(".chips.sel .chip", "overhead"); await sleep(900);
      const p = await moveTo(".spf input"); if (p) { for (let v = 5; v <= 60; v += 5) { await ev(`(() => { const s = document.querySelector('.spf input'); s.value = ${v}; s.dispatchEvent(new Event('input', { bubbles: true })); const r = s.getBoundingClientRect(); T.move(r.left + r.width * ${v} / 150, r.top + r.height / 2, 90); })()`); await sleep(100); }
        await ev("document.querySelector('.spf input').dispatchEvent(new Event('change', { bubbles: true }))"); }
      await sleep(1200); await hoverPath(".shotlist .shot", null, 0, 1500); await hoverPath(".shotlist .shot", null, 1, 1500); await hoverPath(".shotlist .shot", null, 2, 1300); } },
  { id: "reel", say: "Any selection can be played back as a reel, or exported as an M P 4 highlight clip.",
    run: async () => { await moveTo(".tabhead button", "export"); await ev("T.spot('.tabhead button.primary', null, 'REELS', 6)"); await sleep(1500); await ev("T.spot('.tabhead button', 'export', 'MP4 EXPORT', 6)"); } },
  { id: "events", say: "The events timeline lays out every hit, floor bounce and glass contact, rally by rally.",
    run: async () => { await ev("T.unspot()"); await cap("07 · EVENTS", "Every hit, bounce and glass contact on one timeline"); await click(".tabs button", "Events"); await sleep(1200);
      await ev("T.spot('.evtl-wrap', null, 'EVENT TIMELINE', 6)"); await sleep(2200); await ev("T.unspot()"); await click(".evtile", null, 0); await sleep(900); await click(".evtile", null, 0); } },
  { id: "stats", say: "Stats break the match down per player: shots, distance, sprints and court zones, plus how each team won and lost its points.",
    run: async () => { await cap("08 · STATS", "Per-player metrics · court zones · how points were won and lost"); await click(".tabs button", "Stats"); await sleep(1500);
      await ev("window.scrollBy({ top: 420, behavior: 'smooth' })"); await sleep(2600); await ev("window.scrollBy({ top: 380, behavior: 'smooth' })"); } },
  { id: "export", say: "And every table can be downloaded, ready for a spreadsheet, or for your own analysis.",
    run: async () => { await cap("09 · EXPORT", "Every table as Parquet, JSON or spreadsheet-ready CSV"); await ev("T.scrollEl('.analysis', null, 'start', 20)"); await click(".tabs button", "Export"); } },
  { id: "names", say: "Player and team names are set once, and then used everywhere: on the video, in the dashboard, and in the presentation mode.",
    run: async () => { await ev("document.querySelector('video').pause()"); await ev("T.scrollTo(0)"); await cap("10 · NAMES", "Set player & team names once: used everywhere");
      await click(".mbar .ghostb"); await sleep(700); await click(".nm-team.A input", null, 0); await send("Input.insertText", { text: "Team Blue" }); await sleep(500);
      await click(".nm-team.B input", null, 0); await send("Input.insertText", { text: "Team Red" }); await sleep(1800); await click(".nm-box button", "Cancel"); } },
  { id: "calib", say: "If the automatic calibration is ever unsure, the calibration tool lets you fix it. Load the automatic points, drag only the ones that are off, and preview the fit before re-running the analysis.",
    run: async () => { await cap("11 · CALIBRATION", "Load the automatic points · drag what is off · preview the fit"); await route(`#/m/${MID}/calibrate`);
      await until("!!document.querySelector('.imgwrap canvas')", 15000); await sleep(1500); await click("button", "load auto points"); await sleep(2500);
      await ev("T.spot('.imgwrap', null, 'COURT KEYPOINTS', 4)"); await sleep(2500); await ev("T.unspot()"); await click("button", "Preview fit"); await sleep(1200); await ev("T.spot('.gauge', null, 'FIT QUALITY', 6)"); } },
  { id: "show", say: "Finally, Showtime. It turns any analysed match into a full screen presentation for an audience.",
    run: async () => { await ev("T.unspot()"); await cap("12 · SHOWTIME", "A full-screen, auto-directed show for an audience"); await route(`#/m/${MID}`); await videoReady(); await sleep(800);
      await click(".btn.showtime"); await until("!!document.querySelector('.choices .big.hl')", 20000); await sleep(1200); await click(".choices .big.hl"); await ev("T.cursor(false)"); } },
  { id: "showintro", say: "The show opens by introducing the players, with their stats counting up, and then counts down the best rallies of the match.",
    run: async () => { await cap("12 · SHOWTIME", "Player intro · then a countdown of the best rallies"); } },
  { id: "showplay", pre: () => until("!!document.querySelector('.st-bug.on')", 40000, 100),
    say: "Every rally plays with a score bug and a live shot ticker, and it slows down around the big hits.",
    run: async () => { await cap("12 · SHOWTIME", "Score bug · live shot ticker · automatic slow motion"); } },
  { id: "showpoint", pre: () => until("!!document.querySelector('.st-card.point.on')", 60000, 100),
    say: "After each point, a card shows who won it and with which shot, the key numbers, and an instant three D replay of the rally.",
    run: async () => { await cap("12 · SHOWTIME", "Point card · key numbers · instant 3D replay"); } },
  { id: "showsum", pre: async () => { await sleep(4000); for (let i = 0; i < 30 && !(await ev("!!document.querySelector('.st-card .sum')")); i++) { await key("ArrowRight", "ArrowRight", 39); await sleep(900); } await sleep(2500); },
    say: "And the show ends with a summary: the final score, the player of the clip, a head to head comparison, and the top moments, ready to replay.",
    run: async () => { await cap("12 · SHOWTIME", "Final score · player of the clip · head to head · top moments"); } },
  { id: "outro", say: "Court Sense. Every rally, measured, from one camera.",
    run: async () => { await ev("T.uncap()"); await ev(`T.card("", "Every rally, measured.", "players · ball in 3D · strokes · rallies · score · all from one fixed camera", true)`); }, pad: 2500 },
];

const mode = process.argv[2];
const arg = (k) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : null; };
const FROM = arg("--from"), TO = arg("--to"), DRY = process.argv.includes("--dry");
if (mode === "says") { writeFileSync(join(DIR, "says.json"), J(beats.map((b) => ({ id: b.id, say: b.say })), null, 1)); console.log(beats.length, "lines"); process.exit(0); }

const durs = JSON.parse(readFileSync(join(DIR, "wav", "durations.json"), "utf8").replace(/^﻿/, ""));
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
if (!DRY) await send("Page.startScreencast", { format: "jpeg", quality: 82, maxWidth: W, maxHeight: H, everyNthFrame: 1 });
await sleep(800);
const marks = [];
const t0 = Date.now() / 1000;
let on = !FROM; if (FROM) { await ev("T.uncard()"); await sleep(800); }
for (const b of beats) {
  if (b.id === FROM) on = true;
  if (!on) continue;
  if (b.pre) await b.pre();
  const dur = durs[b.id];
  marks.push({ id: b.id, t: Date.now() / 1000, dur });
  console.log(`${(Date.now() / 1000 - t0).toFixed(1)}s  ${b.id}  (${dur.toFixed(1)}s)`);
  await Promise.all([b.run ? b.run().catch((e) => console.log("ERR", b.id, e.message)) : null, sleep(dur * 1000 + (b.pad ?? 650))]);
  if (b.id === TO) break;
}
await sleep(500);
await send("Page.stopScreencast");
marks.push({ id: "end", t: Date.now() / 1000, dur: 0 });
writeFileSync(join(DIR, "timeline.json"), J({ frames, marks }));
console.log("frames", frames.length, "span", (frames.at(-1)?.[0] - frames[0]?.[0]).toFixed(1), "s; clock skew", (frames[0]?.[2] - frames[0]?.[0]).toFixed(3));
if (DRY) { const shot = await send("Page.captureScreenshot", { format: "jpeg", quality: 80 }); writeFileSync(join(DIR, "dry_end.jpg"), Buffer.from(shot.data, "base64")); }
ws.close(); chrome.kill(); process.exit(0);
