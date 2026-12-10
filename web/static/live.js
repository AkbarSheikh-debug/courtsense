// Broadcast view: the match video with glowing overlays (silhouettes, floor rings, ID chips, shot call-outs, ball comet,
// bounce ripples) and a live HUD synced to the playhead (rally card, player cards with live crops + speed dials,
// court heatmap, match flow, shot DNA, head-to-head). Everything is computed from the analysed data up to "now".
import { h, fmtTime } from "./app.js";
import { Replay3D } from "./replay3d.js";
import { pn, ps, tn, tshort } from "./names.js";

export const TEAM = { A: "#4f8bff", B: "#ff5470" };
const TEAM2 = { A: "#8f6bff", B: "#ff8a4c" };      // gradient partners
const BALL = "#d9ff3d";
const SKEL = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
export const SHOT = { serve: "SERVE", forehand: "FOREHAND", backhand: "BACKHAND", forehand_volley: "FH VOLLEY",
  backhand_volley: "BH VOLLEY", bandeja: "BANDEJA", vibora: "VÍBORA", smash: "SMASH", smash_por3: "SMASH POR 3",
  smash_por4: "SMASH POR 4", lob: "LOB", drop_shot: "DROP SHOT", chiquita: "CHIQUITA" };
const DNA_AX = [["serve", ["serve"]], ["forehand", ["forehand"]], ["fh volley", ["forehand_volley"]],
  ["overhead", ["bandeja", "vibora", "smash", "smash_por3", "smash_por4"]], ["lob / drop", ["lob", "drop_shot", "chiquita"]],
  ["bh volley", ["backhand_volley"]], ["backhand", ["backhand"]]];
const REASON = { double_bounce: "double bounce", out: "out", wall_before_floor: "glass before floor", net: "net",
  unforced: "error", unknown: "point" };

const ease = (x) => 1 - Math.pow(1 - Math.min(1, Math.max(0, x)), 3);
const pad2 = (n) => String(n).padStart(2, "0");
const clock = (s) => (s == null || !isFinite(s) ? "00:00.0" : `${pad2(Math.floor(s / 60))}:${(s % 60).toFixed(1).padStart(4, "0")}`);

function hiDPI(c, w, hgt) {
  const d = window.devicePixelRatio || 1;
  if (c.width !== Math.round(w * d) || c.height !== Math.round(hgt * d)) { c.width = Math.round(w * d); c.height = Math.round(hgt * d); }
  const g = c.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0); return g;
}

function rr(g, x, y, w, hh, r) { g.beginPath(); g.roundRect ? g.roundRect(x, y, w, hh, r) : g.rect(x, y, w, hh); }

// ---------------------------------------------------------------------------------------------------------------
export function buildLive(m, mid, video, getFrame, cam, lopts = {}) {
  const fps = m.fps, f0 = m.meta.start_frame || 0, f1 = m.meta.end_frame || m.meta.n_frames;
  const show = { silhouettes: true, rings: true, labels: true, ball: true, path: true, trails: true, partners: false, ripples: true };
  const opt = { slowmo: false, skip: false };
  let focus = null, userRate = 1;
  const C = m.court, netH = C.net?.centre ?? 0.88;
  const shotsSorted = [...m.shots].sort((a, b) => a.frame - b.frame);
  const shotsByFrame = new Map(shotsSorted.map((s) => [s.frame, s]));
  const bounces = m.events.filter((e) => e.type === "floor_bounce" && e.x != null);
  const hits = m.events.filter((e) => e.type === "hit");
  const rallies = m.rallies || [];

  // ---------- stage
  video.removeAttribute("controls");
  const ov = h("canvas", { class: "bc-ov" });
  const chip = h("div", { class: "bc-chip" });
  const bigCall = h("div", { class: "bc-call" });
  const stage = h("div", { class: "bc-stage", style: { aspectRatio: `${m.meta.width} / ${m.meta.height}` } }, video, ov, chip, bigCall);
  if (!lopts.lite) stage.addEventListener("click", () => (video.paused ? video.play() : video.pause()));

  // controls: play, scrub with rallies + shots, speed, rally jump, overlay toggles, fullscreen
  const playBtn = h("button", { class: "bc-play", onclick: () => (video.paused ? video.play() : video.pause()) }, "▶");
  const scrub = h("div", { class: "bc-scrub" });
  const span = Math.max(1, f1 - f0), X = (f) => `${(100 * (f - f0)) / span}%`;
  for (const r of rallies) scrub.append(h("div", { class: "seg", title: `Rally ${r.id + 1} · ${r.n_shots} shots${r.winner ? " · point " + r.winner : ""}`,
    style: { left: X(r.start_frame), width: `${(100 * (r.end_frame - r.start_frame)) / span}%`, "--c": TEAM[r.winner] || "#5b6578" } }));
  for (const s of shotsSorted) scrub.append(h("div", { class: "tick", style: { left: X(s.frame), background: TEAM[s.team] || "#aaa" } }));
  const fill = h("div", { class: "fill" }), knob = h("div", { class: "knob" });
  scrub.append(fill, knob);
  const seekAt = (e) => { const r = scrub.getBoundingClientRect(); video.currentTime = (f0 + Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * span) / fps; };
  let dragging = false;
  scrub.addEventListener("pointerdown", (e) => { dragging = true; scrub.setPointerCapture(e.pointerId); seekAt(e); });
  scrub.addEventListener("pointermove", (e) => dragging && seekAt(e));
  scrub.addEventListener("pointerup", () => (dragging = false));
  const tlabel = h("span", { class: "bc-time" }, "0:00");
  const rates = [0.25, 0.5, 1, 2];
  const rateBtn = h("button", { title: "playback speed", onclick: () => { const i = (rates.indexOf(userRate) + 1) % rates.length; userRate = rates[i]; video.playbackRate = userRate; rateBtn.textContent = userRate + "×"; } }, "1×");
  const modeBtn = (k, label, title) => h("button", { class: "md", title, onclick: (e) => { opt[k] = !opt[k]; e.currentTarget.classList.toggle("on", opt[k]);
    if (k === "slowmo" && !opt.slowmo) video.playbackRate = userRate; } }, label);
  const modes = h("div", { class: "bc-modes" }, modeBtn("slowmo", "SMART SLOW-MO", "slow down automatically around every hit"),
    modeBtn("skip", "SKIP DEAD TIME", "jump straight from one rally to the next"));
  const jump = (dir) => { const f = Math.round(video.currentTime * fps);
    const r = dir > 0 ? rallies.find((x) => x.start_frame > f + 2) : [...rallies].reverse().find((x) => x.start_frame < f - fps);
    if (r) video.currentTime = Math.max(f0, r.start_frame - 0.5 * fps) / fps; };
  const togg = Object.keys(show).map((k) => h("button", { class: "tg on", title: `show ${k}`, onclick: (e) => { show[k] = !show[k]; e.currentTarget.classList.toggle("on"); } }, k));
  const root = h("div", { class: "bc" });
  const fsBtn = h("button", { title: "full screen", onclick: () => (document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen()) }, "⛶");
  const controls = h("div", { class: "bc-controls" }, playBtn, h("button", { title: "previous rally", onclick: () => jump(-1) }, "⏮"),
    h("button", { title: "next rally", onclick: () => jump(1) }, "⏭"), scrub, tlabel, rateBtn, modes, fsBtn);
  const toggleBar = h("div", { class: "bc-togglebar" }, h("span", { class: "lbl" }, "OVERLAYS"), ...togg,
    h("span", { class: "hint" }, "click a player card to spotlight · space ▶ · ←/→ frame · N/P rally"));
  video.addEventListener("play", () => (playBtn.textContent = "❚❚"));
  video.addEventListener("pause", () => (playBtn.textContent = "▶"));
  if (!lopts.lite) window.addEventListener("keydown", (e) => {
    if (!document.body.contains(video) || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.code === "Space") { e.preventDefault(); video.paused ? video.play() : video.pause(); }
    if (e.code === "ArrowRight") video.currentTime += e.shiftKey ? 5 : 1 / fps;
    if (e.code === "ArrowLeft") video.currentTime -= e.shiftKey ? 5 : 1 / fps;
    if (e.code === "KeyN") jump(1);
    if (e.code === "KeyP") jump(-1);
  });

  // ---------- side: header, rally card, players, court
  const status = h("span", { class: "bc-live" }, "PAUSED");
  const clk = h("div", { class: "bc-clock" }, "00:00.0");
  const header = h("div", { class: "bc-card bc-head" },
    h("div", { class: "bc-logo" }, h("div", { class: "mark" }, h("i"), h("b")), h("div", {}, h("div", { class: "name" }, "COURT", h("span", {}, "SENSE")),
      h("div", { class: "sub" }, "single-camera padel intelligence"))),
    h("div", { style: { textAlign: "right" } }, clk, status));
  const rNum = h("div", { class: "num" }, "--"), rState = h("div", { class: "state" }, "WAITING"), rMeta = h("div", { class: "meta" }, ""),
    rDots = h("div", { class: "dots" }), rScore = h("div", { class: "score" }, "");
  const rallyCard = h("div", { class: "bc-card bc-rally" }, h("div", { class: "lbl" }, "RALLY"), h("div", { class: "row" }, rNum,
    h("div", { class: "txt" }, rState, rMeta, rDots)), rScore);

  const pcards = {};
  const players = h("div", { class: "bc-players" });
  for (const pid of m.players) {
    const thumb = h("canvas", { class: "thumb", width: 120, height: 150 });
    const arc = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    arc.setAttribute("viewBox", "0 0 100 100"); arc.classList.add("dial");
    arc.innerHTML = `<defs><linearGradient id="g${pid}" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="${TEAM2[pid[0]]}"/><stop offset="1" stop-color="${TEAM[pid[0]]}"/></linearGradient></defs>
      <circle cx="50" cy="50" r="40" class="trk"/><circle cx="50" cy="50" r="40" class="val" stroke="url(#g${pid})" stroke-dasharray="0 999"/>
      <text x="50" y="52" class="v">0.0</text><text x="50" y="68" class="u">KM/H</text>`;
    const spark = h("canvas", { class: "spark" });
    const el = h("div", { class: `bc-pc ${pid[0]}`, title: `spotlight ${pn(pid)}`, onclick: () => { focus = focus === pid ? null : pid;
      Object.entries(pcards).forEach(([q, c]) => c.el.classList.toggle("focus", q === focus)); } },
      h("div", { class: "tw" }, thumb, h("span", { class: "badge" }, ps(pid))), arc,
      h("div", { class: "foot" }, h("span", {}, h("b", { class: "dst" }, "0"), "m"), h("span", {}, h("b", { class: "sh" }, "0"), " SH")), spark);
    pcards[pid] = { el, thumb, arc, spark, val: arc.querySelector(".val"), v: arc.querySelector(".v"), shown: 0, box: null };
    players.append(el);
  }
  const heatMode = { v: "rally" };
  const courtC = h("canvas", { class: "bc-court" }), mini = h("div", { class: "bc-mini3d" });
  let r3d = null;
  const heatBtns = ["rally", "match", "3D"].map((k) => h("button", { class: k === "rally" ? "on" : "", onclick: (e) => { heatMode.v = k;
    [...e.currentTarget.parentElement.children].forEach((b) => b.classList.toggle("on", b === e.currentTarget));
    const is3 = k === "3D"; courtC.style.display = is3 ? "none" : "block"; mini.style.display = is3 ? "block" : "none";
    if (is3 && !r3d) { mini.style.height = (courtC.clientHeight || 420) + "px"; r3d = new Replay3D(mini, m, { view: "corner" }); }
    if (!is3 && r3d) { r3d.dispose(); r3d = null; } } }, k));
  const courtCard = h("div", { class: "bc-card bc-courtcard" }, h("div", { class: "bc-title" }, h("span", {}, "COURT HEATMAP"),
    h("span", { class: "seg2" }, ...heatBtns)), h("div", { class: "legend" }, h("span", { class: "A" }, tn("A")), h("span", { class: "B" }, tn("B")),
    h("span", { class: "ballk" }, "BALL · BOUNCES")), courtC, mini);
  const feed = h("div", { class: "bc-feed" });
  const feedCard = h("div", { class: "bc-card" }, h("div", { class: "bc-title" }, h("span", {}, "LIVE FEED"), h("span", { class: "pill-live" }, "EVENTS")), feed);
  const side = h("aside", { class: "bc-side" }, header, rallyCard, h("div", { class: "bc-card" }, h("div", { class: "bc-title" }, h("span", {}, "PLAYERS"),
    h("span", { class: "pill-live" }, "LIVE")), players), courtCard, feedCard);

  // ---------- bottom: flow, DNA, H2H
  const flowC = h("canvas", { class: "bc-flow" }), dnaC = h("canvas", { class: "bc-dna" });
  const h2hRows = {};
  const h2h = h("div", { class: "bc-h2h" });
  for (const [k, l] of [["dist", "DISTANCE"], ["top", "TOP SHOT KM/H"], ["shots", "SHOTS"], ["points", "POINTS"]]) {
    const a = h("b", { class: "a" }, "0"), b = h("b", { class: "b" }, "0"), ba = h("i", { class: "ba" }), bb = h("i", { class: "bb" });
    h2hRows[k] = { a, b, ba, bb };
    h2h.append(h("div", { class: "r" }, h("div", { class: "nums" }, a, h("span", {}, l), b), h("div", { class: "bars" }, ba, bb)));
  }
  const bottom = h("div", { class: "bc-bottom" },
    h("div", { class: "bc-card" }, h("div", { class: "bc-title" }, h("span", {}, "MATCH FLOW"), h("span", { class: "pill-live" }, "SPEED · SHOTS · RALLIES")), flowC),
    h("div", { class: "bc-card" }, h("div", { class: "bc-title" }, h("span", {}, "SHOT DNA")), dnaC,
      h("div", { class: "legend c" }, h("span", { class: "A" }, h("b", { class: "na" }, "TEAM A · 0")), h("span", { class: "B" }, h("b", { class: "nb" }, "TEAM B · 0")))),
    h("div", { class: "bc-card" }, h("div", { class: "bc-title" }, h("span", {}, "HEAD TO HEAD")), h2h,
      h("div", { class: "foot-note" }, "measured from a single fixed camera")));

  const mainCol = h("div", { class: "bc-main" }, stage, controls, toggleBar, bottom);
  root.append(mainCol, side);
  // keep the side panel no taller than the video column (it scrolls inside) so the layout never leaves a gap
  new ResizeObserver(() => { side.style.maxHeight = innerWidth > 1280 ? `min(calc(100vh - 76px), ${mainCol.offsetHeight}px)` : ""; }).observe(mainCol);

  // event feed items (time-ordered): rally starts, shots, bounces, glass, points
  const depth = (y) => { const d = C.length / 2 - Math.abs(y); return d < 2.0 ? "deep" : Math.abs(y) < 3.5 ? "short" : "mid-court"; };
  const feedItems = [];
  for (const r of rallies) {
    feedItems.push({ f: r.serve_frame ?? r.start_frame, cls: "rs", t: `RALLY ${r.id + 1}`, s: r.server ? `serve ${ps(r.server)}` : "" });
    if (r.winner) feedItems.push({ f: r.end_frame, cls: "pt " + r.winner, t: `POINT ${tshort(r.winner)}`, s: REASON[r.reason] || "" });
  }
  for (const s of shotsSorted) feedItems.push({ f: s.frame, cls: "sh " + s.team, t: `${ps(s.player)} · ${SHOT[s.shot] || s.shot}`,
    s: s.speed_kmh >= 15 && s.speed_kmh < 159 ? `${Math.round(s.speed_kmh)} km/h` : "" });
  for (const e of m.events) {
    if (e.type === "floor_bounce" && e.x != null) feedItems.push({ f: e.frame, cls: "bo", t: "Bounce", s: depth(e.y) });
    if (e.type === "back_glass" || e.type === "side_glass") feedItems.push({ f: e.frame, cls: "gl", t: e.type === "back_glass" ? "Back glass" : "Side glass", s: e.z != null ? `${(+e.z).toFixed(1)} m high` : "" });
  }
  feedItems.sort((a, b) => a.f - b.f);
  let feedTop = -2;

  // ---------- state derived from the playhead
  const cumCache = new Map();    // frame -> per-player distance (from smoothed tracks)
  let lastShown = -1, lastThumb = -99, dna = { A: {}, B: {} }, dnaShown = { A: {}, B: {} };

  function rallyAt(f) { return rallies.find((r) => r.start_frame - 0.3 * fps <= f && f <= r.end_frame + 1.5 * fps); }

  let animLeft = 0, tick = 0;
  const kick = () => { animLeft = 40; lastThumb = -99; };
  for (const ev of ["seeked", "loadeddata", "canplay"]) video.addEventListener(ev, kick);
  function frame() {
    if (!document.body.contains(video)) return false;
    const f = Math.min(f1 - 1, Math.max(f0, Math.round(video.currentTime * fps)));
    const d = getFrame(f) || {};
    if (!video.seeking) drawOverlay(f, d);
    if (!video.paused) {
      if (opt.slowmo) { const near = hits.some((e) => Math.abs(e.frame - f) < 0.3 * fps); const want = near ? 0.3 : userRate;
        if (Math.abs(video.playbackRate - want) > 1e-3) video.playbackRate = want; }
      if (opt.skip && !rallyAt(f)) { const nx = rallies.find((x) => x.start_frame > f); if (nx) video.currentTime = Math.max(f0, nx.start_frame - 0.6 * fps) / fps; }
    }
    if (r3d) r3d.update(f, getFrame);
    if (f !== lastShown) animLeft = 40;
    if (!lopts.lite && (!video.paused || animLeft > 0 || ++tick % 20 === 0)) { updateHud(f, d); animLeft--; }
    lastShown = f;
    return true;
  }

  // ---------- overlay
  function drawOverlay(f, d) {
    const W = stage.clientWidth, H = stage.clientHeight;
    const g = hiDPI(ov, W, H), s = W / m.meta.width;
    g.clearRect(0, 0, W, H);
    g.save(); g.scale(s, s);
    const now = performance.now() / 1000;
    const recentHit = hits.filter((e) => e.frame <= f && e.frame > f - 0.6 * fps);
    // movement trails on the floor (last 1.5 s)
    if (show.trails) for (const pid of Object.keys(d.w || {})) {
      const pts = [];
      for (let k = f - Math.round(1.5 * fps); k <= f; k += 2) { const q = getFrame(k)?.w?.[pid]; if (q && q[0] != null) { const p = cam.project([q[0], q[1], 0]); if (p) pts.push(p); } }
      if (pts.length < 3) continue;
      g.save(); g.lineCap = "round"; g.lineJoin = "round"; g.shadowColor = TEAM[pid[0]]; g.shadowBlur = 10;
      for (let i = 1; i < pts.length; i++) { const a = i / pts.length; g.strokeStyle = TEAM[pid[0]] + Math.round(a * 200).toString(16).padStart(2, "0");
        g.lineWidth = 1 + 5 * a; g.beginPath(); g.moveTo(pts[i - 1][0], pts[i - 1][1]); g.lineTo(pts[i][0], pts[i][1]); g.stroke(); }
      g.restore();
    }
    // partner spacing
    if (show.partners) for (const tm of ["A", "B"]) {
      const ps = Object.entries(d.w || {}).filter(([pid, q]) => pid[0] === tm && q[0] != null);
      if (ps.length !== 2) continue;
      const [a, b] = ps.map(([, q]) => q), pa = cam.project([a[0], a[1], 0]), pb = cam.project([b[0], b[1], 0]); if (!pa || !pb) continue;
      g.save(); g.setLineDash([10, 8]); g.strokeStyle = TEAM[tm] + "cc"; g.lineWidth = 2.5; g.shadowColor = TEAM[tm]; g.shadowBlur = 8;
      g.beginPath(); g.moveTo(...pa); g.lineTo(...pb); g.stroke(); g.restore();
      tagCol(g, (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, `${Math.hypot(a[0] - b[0], a[1] - b[1]).toFixed(1)} m`, TEAM[tm]);
    }
    // floor rings first (under the bodies)
    for (const [pid, w] of Object.entries(d.w || {})) {
      if (!show.rings || w[0] == null) continue;
      const col = TEAM[pid[0]], active = recentHit.some((e) => e.player === pid);
      ring(g, w[0], w[1], 0.42, col, 3.2, active ? 1 : 0.85);
      ring(g, w[0], w[1], 0.72, col, 2, active ? 0.9 : 0.45);
      // speed arc on the outer ring
      const sp = Math.min(1, (w[2] || 0) / 22);
      if (sp > 0.03) ring(g, w[0], w[1], 0.72, "#ffffff", 3, 0.9, -Math.PI / 2, -Math.PI / 2 + sp * 2 * Math.PI);
      if (active) { const k = ((now * 1.6) % 1); ring(g, w[0], w[1], 0.72 + 0.6 * k, col, 2, 0.6 * (1 - k)); }
    }
    // ripples where the ball hit the floor
    if (show.ripples) for (const b of bounces) {
      const age = (f - b.frame) / fps; if (age < 0 || age > 0.9) continue;
      const k = age / 0.9; ring(g, b.x, b.y, 0.12 + 0.9 * ease(k), BALL, 3 * (1 - k) + 0.5, 1 - k);
      ring(g, b.x, b.y, 0.06 + 0.45 * ease(k), "#ffffff", 1.5, 0.8 * (1 - k));
    }
    // spotlight: dim everything but the focused player
    const fp = focus && d.p?.[focus];
    if (fp) {
      g.save(); g.fillStyle = "rgba(3,5,14,.62)"; g.beginPath(); g.rect(0, 0, m.meta.width, m.meta.height);
      const poly = d.m?.[focus];
      if (poly && poly.length >= 6) { g.moveTo(poly[0], poly[1]); for (let i = 2; i < poly.length; i += 2) g.lineTo(poly[i], poly[i + 1]); g.closePath(); }
      else { const [x1, y1, x2, y2] = fp, cx = (x1 + x2) / 2, cy = (y1 + y2) / 2; g.ellipse(cx, cy, (x2 - x1) * 0.9, (y2 - y1) * 0.62, 0, 0, 7); }
      g.fill("evenodd"); g.restore();
    }
    // players
    for (const [pid, p] of Object.entries(d.p || {})) {
      const col = TEAM[pid[0]], col2 = TEAM2[pid[0]], [x1, y1, x2, y2, k] = p;
      const poly = d.m?.[pid];
      g.globalAlpha = focus && focus !== pid ? 0.35 : 1;
      if (show.silhouettes) {
        if (poly && poly.length >= 6) silhouette(g, poly, col, col2, y1, y2);
        else if (k) glowSkeleton(g, k, col);
      }
      // ID chip above the head
      const cx = (x1 + x2) / 2, top = y1 - 10;
      chipAt(g, cx, top, ps(pid), col, col2, 17);
      g.globalAlpha = 1;
    }
    if (show.path) drawPath(g, f);
    // shot call-outs: pop in at the hit, float up, fade
    if (show.labels) for (let kf = f - Math.round(1.3 * fps); kf <= f; kf++) {
      const sh = shotsByFrame.get(kf); if (!sh) continue;
      const p = d.p?.[sh.player]; if (!p) continue;
      const age = (f - kf) / fps, a = age < 1.0 ? 1 : 1 - (age - 1.0) / 0.3, sc = 0.6 + 0.4 * ease(age / 0.18);
      const cx = (p[0] + p[2]) / 2, y = p[1] - 46 - 14 * ease(age / 1.3);
      const txt = SHOT[sh.shot] || sh.shot.toUpperCase();
      g.save(); g.globalAlpha = Math.max(0, a); g.translate(cx, y); g.scale(sc, sc);
      callout(g, txt, sh.speed_kmh >= 15 && sh.speed_kmh < 159 ? `${Math.round(sh.speed_kmh)} km/h` : null, TEAM[sh.team] || "#ccc", TEAM2[sh.team] || "#888");
      g.restore();
    }
    // ball: comet trail + glow + shadow / height
    if (show.ball) {
      const pts = [];
      for (let kf = f - 16; kf <= f; kf++) { const b = getFrame(kf)?.b; pts.push(b ? [b[0], b[1], kf] : null); }
      g.save(); g.lineCap = "round";
      for (let i = 1; i < pts.length; i++) {
        const a = pts[i - 1], b = pts[i]; if (!a || !b) continue;
        const t = i / pts.length; g.strokeStyle = `rgba(217,255,61,${0.08 + 0.75 * t * t})`; g.lineWidth = 1 + 7 * t * t;
        g.shadowColor = BALL; g.shadowBlur = 12 * t; g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
      }
      g.restore();
      if (d.b) {
        const [u, v] = d.b;
        if (d.b3) {
          const shd = cam.project([d.b3[0], d.b3[1], 0]);
          if (shd) { g.save(); g.fillStyle = "rgba(0,0,0,.45)"; g.beginPath(); g.ellipse(shd[0], shd[1], 10, 4, 0, 0, 7); g.fill();
            g.setLineDash([3, 5]); g.strokeStyle = "rgba(217,255,61,.55)"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(shd[0], shd[1]); g.lineTo(u, v); g.stroke(); g.restore(); }
        }
        g.save(); g.shadowColor = BALL; g.shadowBlur = 22; g.fillStyle = BALL; g.beginPath(); g.arc(u, v, 6.5, 0, 7); g.fill();
        g.shadowBlur = 0; g.strokeStyle = "rgba(255,255,255,.9)"; g.lineWidth = 2; g.beginPath(); g.arc(u, v, 12, 0, 7); g.stroke(); g.restore();
        const lab = d.b3 ? `${d.b3[2].toFixed(1)} m${d.b3[4] ? " · " + Math.round(d.b3[4]) + " km/h" : ""}` : "BALL";
        tag(g, u + 16, v - 16, lab);
      }
      // hit flash
      for (const e of recentHit) { const age = (f - e.frame) / fps; if (age > 0.25 || e.u == null) continue;
        const k = age / 0.25; g.save(); g.globalAlpha = 1 - k; g.strokeStyle = "#fff"; g.lineWidth = 3; g.shadowColor = BALL; g.shadowBlur = 20;
        g.beginPath(); g.arc(e.u, e.v, 10 + 40 * ease(k), 0, 7); g.stroke(); g.restore(); }
    }
    g.restore();
  }

  // the current shot in true 3D: flown part solid, the rest dashed, its ground track, net clearance, landing target
  let arcKey = null, arc = null;
  function shotArc(f) {
    let H = null; for (const e of hits) { if (e.frame > f) break; H = e; }
    if (!H || f - H.frame > 3.5 * fps) return null;
    const N = hits.find((e) => e.frame > H.frame), end = Math.min(N ? N.frame : Infinity, H.frame + 3 * fps);
    const key = `${H.frame}:${end}`;
    if (key === arcKey && arc && (arc.n >= end - H.frame || f % 8)) return arc;
    const pts = [];
    for (let k = H.frame; k <= end; k++) { const q = getFrame(k)?.b3; if (q) pts.push({ k, x: q[0], y: q[1], z: q[2], p: cam.project([q[0], q[1], q[2]]), s: cam.project([q[0], q[1], 0]) }); }
    let net = null;
    for (let i = 1; i < pts.length; i++) if (Math.sign(pts[i].y) !== Math.sign(pts[i - 1].y) && pts[i].y !== 0) {
      const a = pts[i - 1], b = pts[i], t = a.y / (a.y - b.y), z = a.z + t * (b.z - a.z), x = a.x + t * (b.x - a.x);
      net = { k: a.k + t, z, p: cam.project([x, 0, z]), q: cam.project([x, 0, netH]) }; break;
    }
    const land = bounces.find((e) => e.frame > H.frame && e.frame <= end);
    arc = { pts, net, land, H, n: pts.length }; arcKey = key; return arc;
  }

  function drawPath(g, f) {
    const A = shotArc(f); if (!A || A.pts.length < 2) return;
    const P = A.pts.filter((q) => q.p && q.s);
    g.save(); g.lineCap = "round"; g.lineJoin = "round";
    // ground track
    // ground track: smoothed (per-frame 3D x/y is noisy), clipped to the court, drawn as a soft floor shadow
    if (!A.gt) { const W = 4; A.gt = P.map((_, i) => { let sx = 0, sy = 0, n = 0;
        for (let j = Math.max(0, i - W); j <= Math.min(P.length - 1, i + W); j++) { sx += P[j].x; sy += P[j].y; n++; }
        const x = Math.max(-5, Math.min(5, sx / n)), y = Math.max(-10, Math.min(10, sy / n)); return { k: P[i].k, s: cam.project([x, y, 0]) }; }).filter((q) => q.s); }
    const gp = A.gt.filter((q) => q.k <= f);
    if (gp.length > 1) { g.strokeStyle = "rgba(220,235,255,.22)"; g.lineWidth = 2; g.setLineDash([2, 6]);
      g.beginPath(); gp.forEach((q, i) => (i ? g.lineTo(...q.s) : g.moveTo(...q.s))); g.stroke(); g.setLineDash([]); }
    // to come (dashed, faint)
    const fut = P.filter((q) => q.k >= f);
    if (fut.length > 1) { g.setLineDash([9, 9]); g.strokeStyle = "rgba(217,255,61,.45)"; g.lineWidth = 2.2; g.beginPath(); fut.forEach((q, i) => (i ? g.lineTo(...q.p) : g.moveTo(...q.p))); g.stroke(); g.setLineDash([]); }
    // flown (solid glow)
    const past = P.filter((q) => q.k <= f);
    if (past.length > 1) { g.shadowColor = BALL; g.shadowBlur = 16; g.strokeStyle = "rgba(255,250,170,.95)"; g.lineWidth = 3;
      g.beginPath(); past.forEach((q, i) => (i ? g.lineTo(...q.p) : g.moveTo(...q.p))); g.stroke(); g.shadowBlur = 0; }
    g.restore();
    // net clearance once the ball has crossed
    // (a negative value would mean the fit put the ball through the net: not shown)
    if (A.net && A.net.p && A.net.q && f >= A.net.k && f - A.net.k < 1.2 * fps && A.net.z - netH >= 0.02) {
      const clr = A.net.z - netH;
      g.save(); g.setLineDash([3, 4]); g.strokeStyle = "rgba(255,255,255,.8)"; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(...A.net.q); g.lineTo(...A.net.p); g.stroke(); g.restore();
      tagCol(g, A.net.p[0] + 12, A.net.p[1] - 6, `${clr >= 0 ? "+" : ""}${clr.toFixed(2)} m over net`, "#ffffff");
    }
    // landing target (known from the analysis) until just after the bounce
    if (A.land && f <= A.land.frame + 0.6 * fps) {
      const now = performance.now() / 1000, pulse = 0.5 + 0.5 * Math.sin(now * 7);
      ring(g, A.land.x, A.land.y, 0.14, BALL, 3, 1);
      ring(g, A.land.x, A.land.y, 0.36 + 0.04 * pulse, BALL, 2, 0.75);
      ring(g, A.land.x, A.land.y, 0.62 + 0.06 * pulse, BALL, 1.5, 0.4);
      const q = cam.project([A.land.x + 0.7, A.land.y, 0]);
      if (q) tagCol(g, q[0] + 6, q[1], `LANDING · ${(C.length / 2 - Math.abs(A.land.y)).toFixed(1)} m from glass`, BALL);
    }
  }

  function tagCol(g, x, y, txt, col) {
    g.save(); g.font = '800 13px "Segoe UI", system-ui'; const w = g.measureText(txt).width + 14;
    g.fillStyle = "rgba(6,9,20,.85)"; rr(g, x, y - 11, w, 22, 11); g.fill(); g.strokeStyle = col; g.lineWidth = 1.2; g.stroke();
    g.fillStyle = col; g.textBaseline = "middle"; g.fillText(txt, x + 7, y + 0.5); g.restore();
  }

  function ring(g, x, y, r, col, lw, alpha, a0 = 0, a1 = 2 * Math.PI) {
    g.save(); g.globalAlpha = alpha; g.beginPath(); let first = true;
    const n = 48;
    for (let i = 0; i <= n; i++) { const a = a0 + ((a1 - a0) * i) / n, q = cam.project([x + r * Math.cos(a), y + r * Math.sin(a), 0]);
      if (!q) { first = true; continue; } first ? g.moveTo(q[0], q[1]) : g.lineTo(q[0], q[1]); first = false; }
    g.strokeStyle = col; g.lineWidth = lw; g.shadowColor = col; g.shadowBlur = 14; g.stroke();
    g.shadowBlur = 0; g.globalAlpha = alpha * 0.9; g.strokeStyle = "rgba(255,255,255,.85)"; g.lineWidth = Math.max(0.8, lw * 0.35); g.stroke();
    g.restore();
  }

  function silhouette(g, poly, col, col2, y1, y2) {
    g.save(); g.beginPath(); g.moveTo(poly[0], poly[1]);
    for (let i = 2; i < poly.length; i += 2) g.lineTo(poly[i], poly[i + 1]);
    g.closePath();
    const gr = g.createLinearGradient(0, y1, 0, y2);
    gr.addColorStop(0, col + "26"); gr.addColorStop(0.65, col + "33"); gr.addColorStop(1, col2 + "66");
    g.fillStyle = gr; g.fill();
    g.lineJoin = "round"; g.shadowColor = col; g.shadowBlur = 18; g.strokeStyle = col; g.lineWidth = 3; g.stroke();
    g.shadowBlur = 6; g.strokeStyle = "rgba(255,255,255,.9)"; g.lineWidth = 1.2; g.stroke();
    g.restore();
  }

  function glowSkeleton(g, k, col) {
    g.save(); g.lineCap = "round"; g.shadowColor = col; g.shadowBlur = 14;
    for (const [lw, st] of [[7, col + "88"], [2, "rgba(255,255,255,.9)"]]) {
      g.lineWidth = lw; g.strokeStyle = st;
      for (const [a, b] of SKEL) if (k[3 * a + 2] > 0.3 && k[3 * b + 2] > 0.3) { g.beginPath(); g.moveTo(k[3 * a], k[3 * a + 1]); g.lineTo(k[3 * b], k[3 * b + 1]); g.stroke(); }
    }
    g.restore();
  }

  function chipAt(g, cx, bottomY, txt, col, col2, fs) {
    g.save(); g.font = `800 ${fs}px "Segoe UI", system-ui`; const tw = g.measureText(txt).width, w = tw + 18, hh = fs + 10;
    const x = cx - w / 2, y = bottomY - hh - 6;
    const gr = g.createLinearGradient(x, y, x + w, y); gr.addColorStop(0, col2); gr.addColorStop(1, col);
    g.shadowColor = col; g.shadowBlur = 14; g.fillStyle = gr; rr(g, x, y, w, hh, hh / 2); g.fill();
    g.shadowBlur = 0; g.beginPath(); g.moveTo(cx - 5, y + hh - 0.5); g.lineTo(cx + 5, y + hh - 0.5); g.lineTo(cx, y + hh + 6); g.closePath(); g.fillStyle = col; g.fill();
    g.fillStyle = "#fff"; g.textBaseline = "middle"; g.fillText(txt, x + 9, y + hh / 2 + 1); g.restore();
  }

  function callout(g, txt, sub, col, col2) {
    g.font = '900 24px "Segoe UI", system-ui'; const tw = g.measureText(txt).width;
    g.font = '700 14px "Segoe UI", system-ui'; const sw = sub ? g.measureText(sub).width + 14 : 0;
    const w = tw + 26 + sw, hh = 36, x = -w / 2, y = -hh;
    g.shadowColor = col; g.shadowBlur = 22;
    const gr = g.createLinearGradient(x, 0, x + w, 0); gr.addColorStop(0, col); gr.addColorStop(1, col2);
    g.fillStyle = gr; rr(g, x, y, w, hh, 10); g.fill(); g.shadowBlur = 0;
    g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 1.2; g.stroke();
    g.fillStyle = "#fff"; g.textBaseline = "middle"; g.font = '900 24px "Segoe UI", system-ui'; g.fillText(txt, x + 13, y + hh / 2 + 1);
    if (sub) { g.font = '700 14px "Segoe UI", system-ui'; g.fillStyle = "rgba(255,255,255,.85)"; g.fillText(sub, x + 13 + tw + 12, y + hh / 2 + 1); }
  }

  function tag(g, x, y, txt) {
    g.save(); g.font = '700 14px "Segoe UI", system-ui'; const w = g.measureText(txt).width + 14;
    g.fillStyle = "rgba(8,12,22,.82)"; rr(g, x, y - 20, w, 22, 6); g.fill();
    g.strokeStyle = "rgba(217,255,61,.7)"; g.lineWidth = 1; g.stroke();
    g.fillStyle = BALL; g.textBaseline = "middle"; g.fillText(txt, x + 7, y - 9); g.restore();
  }

  // ---------- HUD
  function updateHud(f, d) {
    const t = (f - f0) / fps;
    clk.textContent = clock(t);
    status.textContent = video.paused ? "PAUSED" : "LIVE"; status.classList.toggle("on", !video.paused);
    tlabel.textContent = `${fmtTime(t)} / ${fmtTime(span / fps)}`;
    const pct = (100 * (f - f0)) / span; fill.style.width = pct + "%"; knob.style.left = pct + "%";

    // rally card + top chip
    const r = rallyAt(f);
    const done = rallies.filter((x) => x.end_frame <= f && x.winner);
    const pts = { A: done.filter((x) => x.winner === "A").length, B: done.filter((x) => x.winner === "B").length };
    rScore.innerHTML = `<span class="A">A ${pts.A}</span><i>POINTS</i><span class="B">${pts.B} B</span>`;
    if (r) {
      const rs = shotsSorted.filter((s) => s.rally === r.id && s.frame <= f);
      const over = f > r.end_frame && r.winner;
      rNum.textContent = pad2(r.id + 1);
      rState.textContent = over ? `POINT ${tshort(r.winner)}` : "IN PLAY";
      rallyCard.className = `bc-card bc-rally ${over ? "pt" + r.winner : "play"}`;
      const el = Math.max(0, (Math.min(f, r.end_frame) - (r.serve_frame ?? r.start_frame)) / fps);
      rMeta.textContent = over ? `${(REASON[r.reason] || r.reason || "").toUpperCase()} · ${r.n_shots} SHOTS` : `${clock(el)} · ${rs.length} SHOTS`;
      if (rDots.childElementCount !== rs.length) { rDots.innerHTML = ""; rs.forEach((s, i) => rDots.append(h("i", { class: i === rs.length - 1 && !over ? "last" : "", style: { background: TEAM[s.team] }, title: SHOT[s.shot] || s.shot }))); }
      chip.innerHTML = over ? `<b class="dot ${r.winner}"></b>POINT · ${tn(r.winner)}<span>${(REASON[r.reason] || "").toUpperCase()}</span>`
        : `<b class="dot live"></b>RALLY ${r.id + 1} · IN PLAY<span>${clock(el)}</span><span class="sc"><em class="A">${pts.A}</em>–<em class="B">${pts.B}</em></span>`;
      chip.style.display = "flex";
    } else {
      rNum.textContent = pad2(done.length ? done[done.length - 1].id + 1 : 0); rState.textContent = "BETWEEN POINTS"; rMeta.textContent = "";
      rallyCard.className = "bc-card bc-rally idle"; rDots.innerHTML = ""; chip.style.display = "none";
    }
    // big call when a point ends
    const ended = rallies.find((x) => x.winner && f >= x.end_frame && f < x.end_frame + 1.4 * fps);
    if (ended) { bigCall.className = `bc-call show ${ended.winner}`; bigCall.innerHTML = `<small>POINT</small>${tn(ended.winner)}<em>${(REASON[ended.reason] || "").toUpperCase()}</em>`; }
    else bigCall.className = "bc-call";

    // players
    const shotsSoFar = shotsSorted.filter((s) => s.frame <= f);
    const recentHitter = hits.filter((e) => e.frame <= f && e.frame > f - 0.8 * fps).map((e) => e.player);
    const doThumb = (Math.abs(f - lastThumb) >= 3 || (video.paused && tick % 30 === 0)) && video.readyState >= 2 && !video.seeking;
    for (const pid of m.players) {
      const c = pcards[pid], w = d.w?.[pid];
      const spd = w?.[2] ?? 0;
      c.shown += (spd - c.shown) * 0.25;
      const frac = Math.min(1, c.shown / 25), L = 2 * Math.PI * 40;
      c.val.setAttribute("stroke-dasharray", `${(frac * 0.75 * L).toFixed(1)} ${L}`);
      c.v.textContent = c.shown.toFixed(1);
      if (w) c.el.querySelector(".dst").textContent = Math.round(w[3] ?? 0);
      c.el.querySelector(".sh").textContent = shotsSoFar.filter((s) => s.player === pid).length;
      c.el.classList.toggle("hit", recentHitter.includes(pid));
      if (!video.paused || animLeft > 30) sparkline(c.spark, pid, f);
      const p = d.p?.[pid];
      if (p && doThumb) {
        const [x1, y1, x2, y2] = p, bh = (y2 - y1) * 1.25, bw = bh * 0.8, cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
        const box = [cx - bw / 2, cy - bh / 2, bw, bh];
        c.box = c.box ? c.box.map((v, i) => v + (box[i] - v) * 0.5) : box;
        const tg = c.thumb.getContext("2d");
        try { tg.drawImage(video, c.box[0], c.box[1], c.box[2], c.box[3], 0, 0, c.thumb.width, c.thumb.height); }
        catch { /* frame not decodable yet */ }
      }
    }
    if (doThumb) lastThumb = f;

    // live feed: newest first, new entries slide in
    let ftop = -1; for (let i = 0; i < feedItems.length && feedItems[i].f <= f; i++) ftop = i;
    if (ftop !== feedTop) {
      const fresh = ftop === feedTop + 1;
      feed.innerHTML = "";
      for (let i = ftop, n = 0; i >= 0 && n < 7; i--, n++) { const it = feedItems[i];
        feed.append(h("div", { class: `fi ${it.cls}${fresh && n === 0 ? " new" : ""}`, onclick: () => (video.currentTime = Math.max(f0, it.f - 0.5 * fps) / fps) },
          h("i"), h("b", {}, it.t), h("span", {}, it.s), h("em", {}, clock((it.f - f0) / fps)))); }
      if (ftop < 0) feed.append(h("div", { class: "fi empty" }, "events appear here as the match plays"));
      feedTop = ftop;
    }
    if (heatMode.v !== "3D") drawCourt(f, d, r);
    drawFlow(f);
    // shot DNA (cumulative to now), eased
    dna = { A: {}, B: {} };
    for (const s of shotsSoFar) { const ax = DNA_AX.find(([, ks]) => ks.includes(s.shot)); if (ax && dna[s.team]) dna[s.team][ax[0]] = (dna[s.team][ax[0]] || 0) + 1; }
    for (const tm of ["A", "B"]) for (const [ax] of DNA_AX) { const cur = dnaShown[tm][ax] || 0; dnaShown[tm][ax] = cur + ((dna[tm][ax] || 0) - cur) * 0.2; }
    drawDNA();
    bottom.querySelector(".na").textContent = `${tn("A")} · ${shotsSoFar.filter((s) => s.team === "A").length}`;
    bottom.querySelector(".nb").textContent = `${tn("B")} · ${shotsSoFar.filter((s) => s.team === "B").length}`;
    // head to head
    const dist = { A: 0, B: 0 }; for (const [pid, w] of Object.entries(d.w || {})) if (dist[pid[0]] != null) dist[pid[0]] += w[3] || 0;
    const top = { A: 0, B: 0 }; for (const s of shotsSoFar) if (s.speed_kmh < 159 && top[s.team] != null) top[s.team] = Math.max(top[s.team], s.speed_kmh);
    const nsh = { A: shotsSoFar.filter((s) => s.team === "A").length, B: shotsSoFar.filter((s) => s.team === "B").length };
    const vals = { dist: [dist.A, dist.B, (v) => `${Math.round(v)}m`], top: [top.A, top.B, (v) => v.toFixed(1)], shots: [nsh.A, nsh.B, (v) => v], points: [pts.A, pts.B, (v) => v] };
    for (const [k, [a, b, fmt]] of Object.entries(vals)) { const R = h2hRows[k], tot = a + b || 1;
      R.a.textContent = fmt(a); R.b.textContent = fmt(b); R.ba.style.width = `${(100 * a) / tot}%`; R.bb.style.width = `${(100 * b) / tot}%`; }
  }

  // ---------- court heatmap
  function drawCourt(f, d, r) {
    const C = m.court, W = courtC.clientWidth || 300;
    const Hh = Math.round(W * (C.length + 2.4) / (C.width + 2.4));
    const g = hiDPI(courtC, W, Hh);
    const s = Math.min((W - 24) / C.width, (Hh - 24) / C.length), ox = (W - C.width * s) / 2, oy = (Hh - C.length * s) / 2;
    const P = (x, y) => [ox + (x + C.width / 2) * s, oy + (C.length / 2 - y) * s];
    g.clearRect(0, 0, W, Hh);
    const [x0, y0] = P(-C.width / 2, C.length / 2);
    const bg = g.createLinearGradient(0, y0, 0, y0 + C.length * s); bg.addColorStop(0, "#14306b"); bg.addColorStop(1, "#0e2252");
    g.fillStyle = bg; rr(g, x0, y0, C.width * s, C.length * s, 4); g.fill();
    // heat blobs
    g.save(); g.globalCompositeOperation = "lighter";
    if (heatMode.v === "rally") {
      const a = r ? r.start_frame : f - 8 * fps;
      for (let k = Math.max(f0, a); k <= f; k += 3) { const w = getFrame(k)?.w; if (!w) continue;
        for (const [pid, q] of Object.entries(w)) { if (q[0] == null) continue; blob(g, ...P(q[0], q[1]), s * 1.1, TEAM[pid[0]], 0.05); } }
    } else {
      for (const tm of ["A", "B"]) { const H = m.analytics.teams?.[tm]?.heatmap; if (!H) continue;
        const nx = H.length, ny = H[0].length; let mx = 0; for (const row of H) for (const v of row) mx = Math.max(mx, v);
        for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) { const v = H[i][j] / (mx || 1); if (v < 0.05) continue;
          blob(g, ...P(-C.width / 2 + ((i + 0.5) * C.width) / nx, -C.length / 2 + ((j + 0.5) * C.length) / ny), s * 1.2, TEAM[tm], 0.35 * v); } }
    }
    g.restore();
    // lines with glow
    g.save(); g.strokeStyle = "rgba(235,242,255,.92)"; g.lineWidth = 1.6; g.shadowColor = "#8fb4ff"; g.shadowBlur = 8;
    const L = (a, b) => { g.beginPath(); g.moveTo(...P(...a)); g.lineTo(...P(...b)); g.stroke(); };
    const hw = C.width / 2, hl = C.length / 2, sv = C.service_line;
    rr(g, x0, y0, C.width * s, C.length * s, 4); g.stroke();
    L([-hw, -sv], [hw, -sv]); L([-hw, sv], [hw, sv]); L([0, -sv], [0, sv]);
    g.lineWidth = 3; g.strokeStyle = "#ffffff"; L([-hw - 0.4, 0], [hw + 0.4, 0]); g.restore();
    g.fillStyle = "rgba(200,215,255,.55)"; g.font = '700 9px "Segoe UI"'; g.fillText("NET", 3, P(0, 0)[1] - 4);
    // bounces of this rally
    for (const b of bounces) if (b.frame <= f && (r ? b.frame >= r.start_frame : b.frame > f - 3 * fps)) {
      const [x, y] = P(b.x, b.y), age = (f - b.frame) / fps;
      g.strokeStyle = BALL; g.globalAlpha = Math.max(0.35, 1 - age / 6); g.lineWidth = 1.5;
      g.beginPath(); g.arc(x, y, 4, 0, 7); g.stroke(); g.globalAlpha = 1;
    }
    // ball trail (3D, top-down) + ball with height
    const tr = []; for (let k = f - 30; k <= f; k++) { const q = getFrame(k)?.b3; if (q) tr.push(q); }
    if (tr.length > 1) { g.save(); g.lineCap = "round";
      for (let i = 1; i < tr.length; i++) { const t = i / tr.length; g.strokeStyle = `rgba(217,255,61,${0.1 + 0.8 * t})`; g.lineWidth = 0.8 + 2 * t;
        g.beginPath(); g.moveTo(...P(tr[i - 1][0], tr[i - 1][1])); g.lineTo(...P(tr[i][0], tr[i][1])); g.stroke(); } g.restore(); }
    if (d.b3) { const [x, y] = P(d.b3[0], d.b3[1]); g.save(); g.shadowColor = BALL; g.shadowBlur = 12; g.fillStyle = BALL;
      g.beginPath(); g.arc(x, y, 4.5, 0, 7); g.fill(); g.restore();
      g.fillStyle = "rgba(8,12,22,.85)"; rr(g, x + 7, y - 17, 40, 15, 7); g.fill(); g.fillStyle = BALL; g.font = '700 10px "Segoe UI"'; g.fillText(`${d.b3[2].toFixed(1)}m`, x + 12, y - 6); }
    // players
    for (const [pid, w] of Object.entries(d.w || {})) { if (w[0] == null) continue;
      const [x, y] = P(w[0], w[1]), col = TEAM[pid[0]];
      g.save(); g.shadowColor = col; g.shadowBlur = 16; g.fillStyle = col; g.beginPath(); g.arc(x, y, 9, 0, 7); g.fill();
      g.shadowBlur = 0; g.strokeStyle = "#fff"; g.lineWidth = 2; g.stroke();
      g.fillStyle = "#fff"; g.font = '800 9px "Segoe UI"'; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(pid, x, y + 0.5); g.restore(); }
  }

  function sparkline(c, pid, f) {
    const W = c.clientWidth || 120, Hh = 22, g = hiDPI(c, W, Hh); g.clearRect(0, 0, W, Hh);
    const n = 60, step = Math.max(1, Math.round((8 * fps) / n)), v = [];
    for (let i = 0; i < n; i++) { const q = getFrame(f - (n - 1 - i) * step)?.w?.[pid]; v.push(q ? q[2] || 0 : null); }
    const mx = Math.max(10, ...v.filter((x) => x != null)), col = TEAM[pid[0]];
    g.beginPath(); let st = false;
    v.forEach((x, i) => { if (x == null) { st = false; return; } const X = (i / (n - 1)) * W, Y = Hh - 2 - (x / mx) * (Hh - 4); st ? g.lineTo(X, Y) : g.moveTo(X, Y); st = true; });
    g.strokeStyle = col; g.lineWidth = 1.5; g.shadowColor = col; g.shadowBlur = 6; g.stroke();
    g.lineTo(W, Hh); g.lineTo(0, Hh); g.closePath(); g.shadowBlur = 0;
    const gr = g.createLinearGradient(0, 0, 0, Hh); gr.addColorStop(0, col + "55"); gr.addColorStop(1, col + "00"); g.fillStyle = gr; g.fill();
  }

  function blob(g, x, y, r, col, a) {
    const gr = g.createRadialGradient(x, y, 0, x, y, r);
    gr.addColorStop(0, col + Math.round(Math.min(1, a) * 255).toString(16).padStart(2, "0")); gr.addColorStop(1, col + "00");
    g.fillStyle = gr; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
  }

  // ---------- match flow: team speed, A up / B down, future dimmed
  function drawFlow(f) {
    const W = flowC.clientWidth || 500, Hh = flowC.clientHeight || 150, g = hiDPI(flowC, W, Hh);
    g.clearRect(0, 0, W, Hh);
    const F0 = m.analytics.flow || {}, keep = (F0.t || []).map((v, i) => (v >= f0 / fps - 0.5 && v <= f1 / fps + 0.5 ? i : -1)).filter((i) => i >= 0);
    const F = { t: keep.map((i) => F0.t[i]), A: keep.map((i) => (F0.A || [])[i]), B: keep.map((i) => (F0.B || [])[i]) }, t = F.t;
    if (!t.length) return;
    const tmin = f0 / fps, tmax = f1 / fps, padL = 54, padR = 10, mid = Hh / 2;
    const vmax = Math.max(6, ...[...F.A, ...F.B].filter((v) => v != null));
    const X = (s) => padL + ((W - padL - padR) * (s - tmin)) / Math.max(1e-6, tmax - tmin);
    const tNow = f / fps;
    g.strokeStyle = "rgba(255,255,255,.06)"; g.lineWidth = 1;
    for (let k = 0; k <= 6; k++) { const x = padL + ((W - padL - padR) * k) / 6; g.beginPath(); g.moveTo(x, 8); g.lineTo(x, Hh - 14); g.stroke(); }
    g.beginPath(); g.moveTo(padL, mid); g.lineTo(W - padR, mid); g.strokeStyle = "rgba(255,255,255,.18)"; g.stroke();
    for (const [tm, sign] of [["A", -1], ["B", 1]]) {
      const ys = F[tm] || [];
      for (const past of [false, true]) {
        g.save(); g.beginPath(); g.rect(past ? padL : X(tNow), 0, past ? X(tNow) - padL : W, Hh); g.clip();
        g.beginPath(); g.moveTo(X(t[0]), mid);
        ys.forEach((v, i) => g.lineTo(X(t[i]), mid + sign * ((v ?? 0) / vmax) * (mid - 14)));
        g.lineTo(X(t[t.length - 1]), mid); g.closePath();
        const gr = g.createLinearGradient(0, mid, 0, mid + sign * (mid - 10)); gr.addColorStop(0, TEAM[tm] + "10"); gr.addColorStop(1, TEAM[tm] + (past ? "aa" : "30"));
        g.fillStyle = gr; g.fill();
        g.beginPath(); ys.forEach((v, i) => { const x = X(t[i]), y = mid + sign * ((v ?? 0) / vmax) * (mid - 14); i ? g.lineTo(x, y) : g.moveTo(x, y); });
        g.strokeStyle = past ? TEAM[tm] : TEAM[tm] + "55"; g.lineWidth = past ? 1.6 : 1; if (past) { g.shadowColor = TEAM[tm]; g.shadowBlur = 8; } g.stroke();
        g.restore();
      }
    }
    for (const s of shotsSorted) { const x = X(s.frame / fps), y = s.team === "A" ? 10 : Hh - 10;
      g.fillStyle = TEAM[s.team] || "#aaa"; g.globalAlpha = s.frame <= f ? 1 : 0.3; g.beginPath(); g.arc(x, y, 3, 0, 7); g.fill(); }
    g.globalAlpha = 1;
    g.fillStyle = "rgba(220,230,255,.75)"; g.font = '800 10px "Segoe UI"';
    g.fillText("TEAM A", 4, mid - 16); g.fillText("TEAM B", 4, mid + 24);
    g.fillStyle = "rgba(220,230,255,.4)"; g.font = '600 9px "Segoe UI"'; g.fillText("SPEED", 4, mid - 5); g.fillText("SPEED", 4, mid + 35);
    // playhead + value chips
    const x = X(tNow); g.save(); g.strokeStyle = "#fff"; g.lineWidth = 2; g.shadowColor = "#fff"; g.shadowBlur = 10;
    g.beginPath(); g.moveTo(x, 4); g.lineTo(x, Hh - 4); g.stroke(); g.restore();
    const i = t.findIndex((v) => v >= tNow);
    if (i >= 0) for (const [tm, dy] of [["A", -14], ["B", 4]]) { const v = (F[tm] || [])[i]; if (v == null) continue;
      g.fillStyle = TEAM[tm]; rr(g, x + 5, mid + dy, 30, 14, 4); g.fill(); g.fillStyle = "#fff"; g.font = '800 10px "Segoe UI"'; g.fillText(v.toFixed(1), x + 9, mid + dy + 10.5); }
    flowC.onclick = (e) => { const rc = flowC.getBoundingClientRect(); const s = tmin + ((e.clientX - rc.left - padL) / (W - padL - padR)) * (tmax - tmin); video.currentTime = Math.max(f0 / fps, s); };
  }

  // ---------- shot DNA radar
  function drawDNA() {
    const W = dnaC.clientWidth || 260, Hh = dnaC.clientHeight || 170, g = hiDPI(dnaC, W, Hh);
    g.clearRect(0, 0, W, Hh);
    const cx = W / 2, cy = Hh / 2 + 2, R = Math.min(W / 2 - 46, Hh / 2 - 16), n = DNA_AX.length;
    const ang = (i) => -Math.PI / 2 + (i / n) * 2 * Math.PI;
    const mx = Math.max(1, ...["A", "B"].flatMap((tm) => DNA_AX.map(([a]) => dnaShown[tm][a] || 0)));
    g.strokeStyle = "rgba(255,255,255,.08)";
    for (let k = 1; k <= 4; k++) { g.beginPath(); for (let i = 0; i <= n; i++) { const a = ang(i % n), r = (R * k) / 4; i ? g.lineTo(cx + r * Math.cos(a), cy + r * Math.sin(a)) : g.moveTo(cx + r * Math.cos(a), cy + r * Math.sin(a)); } g.stroke(); }
    g.fillStyle = "rgba(220,230,255,.7)"; g.font = '700 9px "Segoe UI"'; g.textBaseline = "middle";
    DNA_AX.forEach(([lab], i) => { const a = ang(i); g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + R * Math.cos(a), cy + R * Math.sin(a)); g.stroke();
      g.textAlign = Math.abs(Math.cos(a)) < 0.25 ? "center" : Math.cos(a) > 0 ? "left" : "right";
      g.fillText(lab.toUpperCase(), cx + (R + 8) * Math.cos(a), cy + (R + 8) * Math.sin(a)); });
    for (const tm of ["A", "B"]) {
      g.beginPath();
      DNA_AX.forEach(([a], i) => { const r = (R * (dnaShown[tm][a] || 0)) / mx, x = cx + r * Math.cos(ang(i)), y = cy + r * Math.sin(ang(i)); i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.closePath(); g.save(); g.fillStyle = TEAM[tm] + "40"; g.fill(); g.strokeStyle = TEAM[tm]; g.lineWidth = 2; g.shadowColor = TEAM[tm]; g.shadowBlur = 10; g.stroke(); g.restore();
    }
    g.fillStyle = "#fff"; g.beginPath(); g.arc(cx, cy, 2.5, 0, 7); g.fill();
  }

  return { el: root, stage, frame, show, opt };
}
