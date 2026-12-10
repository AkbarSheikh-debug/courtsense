// Match view: video + client-side overlays, timeline, live player cards, court map, dashboards, 3D replay,
// rallies (with one-click corrections), shot search & clip reels.
import { $, h, api, toast, fmtTime, watchJob, jobLine } from "./app.js";
import { makeCamera } from "./geom.js";
import { buildLive, TEAM, SHOT } from "./live.js";
import { Replay3D } from "./replay3d.js";
import { loadNames, editNames, pn, ps, tn } from "./names.js";

export async function renderMatch(root, mid, opts = {}) {
  const [m] = await Promise.all([api(`/api/matches/${mid}/match.json`), loadNames(mid)]);
  $("#crumbs").textContent = `/ ${m.meta.name}`;
  const fps = m.fps, cam = makeCamera(m.camera), chunkN = m.chunk;
  const chunks = new Map(), pending = new Set();
  const getChunk = (k) => {
    if (chunks.has(k)) return chunks.get(k);
    if (!pending.has(k)) { pending.add(k); api(`/api/matches/${mid}/chunks/${k}.json`).then((d) => { chunks.set(k, d); pending.delete(k); }).catch(() => pending.delete(k)); }
    return null;
  };
  const getFrame = (f) => { const c = getChunk(Math.floor(f / chunkN)); return c ? c[String(f)] : null; };
  document.body.classList.add("wide");
  root.innerHTML = "";
  const video = h("video", { src: `/api/matches/${mid}/video`, preload: "auto", playsinline: true });
  const live = buildLive(m, mid, video, getFrame, cam);
  const tabsEl = h("div", { class: "tabs" });
  const tabBody = h("div", { class: "card" });
  const calib = m.calibration || {};
  const calibNote = h("div", { class: "muted", style: { fontSize: "12px", marginTop: "10px" } },
    `Calibration: ${calib.source || "?"} · reprojection ${calib.rmse_px?.toFixed?.(2) ?? "–"} px · `,
    calib.low_confidence ? h("span", { class: "flag" }, "low confidence — ") : "",
    h("a", { href: `#/m/${mid}/calibrate` }, "edit calibration"),
    " · keys: space play/pause · ←/→ frame (shift: 5 s) · N/P next/previous rally");
  const pts = { A: 0, B: 0 }; for (const r of m.rallies) if (r.winner) pts[r.winner]++;
  const mbar = h("div", { class: "mbar" },
    h("div", { class: "vs" }, h("span", { class: "tA" }, tn("A")), h("b", {}, `${pts.A}`), h("i", {}, "–"), h("b", {}, `${pts.B}`), h("span", { class: "tB" }, tn("B"))),
    h("span", { class: "muted" }, `${m.meta.name.replace(/_/g, " ")} · ${m.rallies.length} rallies · ${m.shots.length} shots`),
    h("span", { class: "spacer" }),
    h("button", { class: "ghostb", onclick: () => editNames(mid, m.players, () => renderMatch(root, mid, { ...opts, t: video.currentTime })) }, "✎ player names"),
    h("a", { class: "btn showtime", href: `#/m/${mid}/show` }, h("span", { class: "dot" }), "SHOWTIME", h("small", {}, "presentation mode")));
  root.append(mbar, live.el, h("div", { class: "analysis" }, tabsEl, tabBody, calibNote));
  const seek = (t) => { video.currentTime = Math.max(0, t); live.el.scrollIntoView({ behavior: "smooth", block: "start" }); };

  // analysis tabs under the broadcast view
  const tabs = {
    "3D replay": () => tab3D(tabBody, m, getFrame, video),
    "Rallies": () => tabRallies(tabBody, m, mid, seek),
    "Shots & clips": () => tabShots(tabBody, m, mid, video, seek),
    "Events": () => tabEvents(tabBody, m, video, seek),
    "Stats": () => tabStats(tabBody, m),
    "Export": () => tabExport(tabBody, m, mid),
  };
  let disposeTab = null;
  const openTab = (name) => {
    if (disposeTab) { disposeTab(); disposeTab = null; }
    [...tabsEl.children].forEach((b) => b.classList.toggle("on", b.textContent === name));
    tabBody.innerHTML = ""; disposeTab = tabs[name]() || null;
  };
  for (const name of Object.keys(tabs)) tabsEl.append(h("button", { onclick: () => openTab(name) }, name));
  openTab(opts.tab && tabs[opts.tab] ? opts.tab : "3D replay");

  // render loop: overlay every display frame, HUD when the frame changes
  const loop = () => {
    if (!live.frame()) return;
    getChunk(Math.floor((video.currentTime * fps) / chunkN) + 1);  // prefetch
    requestAnimationFrame(loop);
  };
  // jump to the analysed range (metadata may already be loaded when this runs)
  const toStart = () => {
    if (Number.isFinite(opts.t)) video.currentTime = opts.t;  // #/m/<id>?t=seconds deep link
    else if (m.meta.start_frame && video.currentTime < m.meta.start_frame / fps) video.currentTime = m.meta.start_frame / fps;
  };
  if (video.readyState >= 1) toStart(); else video.addEventListener("loadedmetadata", toStart, { once: true });
  requestAnimationFrame(loop);
}

function tab3D(body, m, getFrame, video) {
  const el = h("div", { id: "three" }, h("div", { class: "legend" }, "drag = orbit · wheel = zoom · right-drag = pan"));
  const views = h("div", { class: "toolbar" }, ...["broadcast", "corner", "top", "side", "far"].map((v) => h("button", { onclick: () => r.setView(v) }, v + " view")),
    h("span", { class: "muted" }, " ball halo = ±1σ height uncertainty"));
  body.append(views, el);
  const r = new Replay3D(el, m, { view: "corner" });
  let alive = true;
  const tick = () => { if (!alive) return; r.update(Math.round(video.currentTime * m.fps), getFrame); requestAnimationFrame(tick); };
  tick();
  return () => { alive = false; r.dispose(); };
}

// ---- shared visual helpers for the analysis tabs ----
const SVGNS = "http://www.w3.org/2000/svg";
export const ABBR = { serve: "SV", forehand: "FH", backhand: "BH", forehand_volley: "FV", backhand_volley: "BV", bandeja: "BJ", vibora: "VB",
  smash: "SM", smash_por3: "X3", smash_por4: "X4", lob: "LB", drop_shot: "DS", chiquita: "CQ" };
const EV = { hit: ["#d9ff3d", "hit"], floor_bounce: ["#4fd1ff", "floor bounce"], back_glass: ["#a77bff", "back glass"],
  side_glass: ["#ff8a4c", "side glass"], unknown: ["#6b7785", "unclassified"] };
export const fin = (v) => v != null && Number.isFinite(+v);
// court top-down, lying sideways: court y (length, -10 near … +10 far) → svg x, court x → svg y
export const cP = (x, y) => [+(+y).toFixed(3), +(-x).toFixed(3)];
export function courtSvg(inner = "", cls = "") {
  return `<svg class="mcourt ${cls}" viewBox="-10.9 -5.9 21.8 11.8" xmlns="${SVGNS}">
    <defs><linearGradient id="cg" x1="0" x2="1"><stop offset="0" stop-color="#14304f"/><stop offset=".5" stop-color="#1b3e66"/><stop offset="1" stop-color="#14304f"/></linearGradient></defs>
    <rect x="-10" y="-5" width="20" height="10" rx=".15" class="cf"/>
    <line x1="-6.95" y1="-5" x2="-6.95" y2="5"/><line x1="6.95" y1="-5" x2="6.95" y2="5"/><line x1="-6.95" y1="0" x2="6.95" y2="0"/>
    <line x1="0" y1="-5.5" x2="0" y2="5.5" class="net"/>${inner}</svg>`;
}
// curved shot path from contact to landing (bulges sideways so overlapping shots stay readable)
function shotPath(s, i, extra = "") {
  if (!fin(s.x) || !fin(s.y) || !fin(s.land_x) || !fin(s.land_y)) return "";
  const [x0, y0] = cP(s.x, s.y), [x1, y1] = cP(s.land_x, s.land_y);
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2, dx = x1 - x0, dy = y1 - y0, k = 0.18 * (i % 2 ? 1 : -1);
  const col = TEAM[s.team] || "#ccc";
  return `<g class="sp" data-i="${i}" ${extra}><path d="M${x0} ${y0} Q${(mx - k * dy).toFixed(2)} ${(my + k * dx).toFixed(2)} ${x1} ${y1}" stroke="${col}"/>
    <circle cx="${x0}" cy="${y0}" r=".28" fill="${col}" class="c0"/><circle cx="${x1}" cy="${y1}" r=".38" fill="none" stroke="${col}" class="c1"/></g>`;
}
// whole rally as a ball chain: contact → landing (solid, hitter's colour) → next contact (faint), numbered contacts
export function rallyChain(shots) {
  let out = "";
  shots.forEach((s, i) => {
    if (!fin(s.x) || !fin(s.y)) return;
    const col = TEAM[s.team] || "#ccc", [x0, y0] = cP(s.x, s.y), nx = shots[i + 1];
    const hasL = fin(s.land_x) && fin(s.land_y), [lx, ly] = hasL ? cP(s.land_x, s.land_y) : [null, null];
    const [ex, ey] = hasL ? [lx, ly] : nx && fin(nx.x) ? cP(nx.x, nx.y) : [null, null];
    let g = "";
    if (ex != null) {
      const mx = (x0 + ex) / 2, my = (y0 + ey) / 2, dx = ex - x0, dy = ey - y0, k = 0.16 * (i % 2 ? 1 : -1);
      g += `<path d="M${x0} ${y0} Q${(mx - k * dy).toFixed(2)} ${(my + k * dx).toFixed(2)} ${ex} ${ey}" stroke="${col}" style="animation-delay:${i * 90}ms"/>`;
      if (hasL) g += `<circle cx="${lx}" cy="${ly}" r=".36" fill="none" stroke="${col}" class="c1"/>`;
      if (hasL && nx && fin(nx.x)) { const [qx, qy] = cP(nx.x, nx.y); g += `<line x1="${lx}" y1="${ly}" x2="${qx}" y2="${qy}" class="bounce" stroke="${col}"/>`; }
    }
    g += `<circle cx="${x0}" cy="${y0}" r=".42" fill="${col}" class="c0"/><text x="${x0}" y="${(y0 + 0.17).toFixed(2)}" class="n">${i + 1}</text>`;
    out += `<g class="sp" data-i="${i}">${g}</g>`;
  });
  return out;
}
export const fromHTML = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; };
function ring(p, col, label) {  // small confidence ring
  const r = 15, c = 2 * Math.PI * r, v = Math.max(0, Math.min(1, p || 0));
  return fromHTML(`<svg class="ring" viewBox="0 0 40 40"><circle cx="20" cy="20" r="${r}" class="bg"/>
    <circle cx="20" cy="20" r="${r}" stroke="${col}" stroke-dasharray="${(v * c).toFixed(1)} ${c.toFixed(1)}" transform="rotate(-90 20 20)"/>
    <text x="20" y="22.5">${label ?? Math.round(100 * v)}</text></svg>`);
}

function tabRallies(body, m, mid, seek) {
  const byR = {};
  for (const s of m.shots) (byR[s.rally] ||= []).push(s);
  const won = { A: 0, B: 0 };
  // momentum strip: one block per rally, coloured by the winning team, with the running lead
  const strip = h("div", { class: "momentum" });
  for (const r of m.rallies) {
    if (r.winner) won[r.winner]++;
    strip.append(h("div", { class: `mb ${r.winner || "u"}${r.uncertain ? " unc" : ""}`, title: `rally ${r.id + 1}: ${r.winner ? "team " + r.winner : "undecided"}`,
      onclick: () => document.getElementById(`rc${r.id}`)?.scrollIntoView({ behavior: "smooth", block: "center" }) },
      h("b", {}, r.id + 1), h("small", {}, `${won.A}–${won.B}`)));
  }
  const grid = h("div", { class: "rgrid" });
  for (const r of m.rallies) {
    const shots = byR[r.id] || [];
    const fix = (w) => async (e) => { e.stopPropagation();
      const res = await api(`/api/matches/${mid}/corrections`, { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ rallies: { [r.id]: { winner: w, reason: "manual" } } }) });
      toast("correction saved — recomputing score"); watchJob(res.job, (j) => { if (j.status === "done") location.reload(); }); };
    const top = shots.reduce((a, s) => Math.max(a, (s.speed_kmh >= 15 && s.speed_kmh < 159) ? s.speed_kmh : 0), 0);
    const court = fromHTML(courtSvg(rallyChain(shots)));
    const seq = h("div", { class: "seq" }, ...shots.map((s, i) => h("span", { class: `sq ${s.team}`, style: { animationDelay: `${i * 40}ms` },
      title: `${pn(s.player)} · ${SHOT[s.shot] || s.shot}${fin(s.speed_kmh) ? ` · ${Math.round(s.speed_kmh)} km/h` : ""}`,
      onclick: (e) => { e.stopPropagation(); seek(s.frame / m.fps - 0.6); },
      onmouseenter: () => court.querySelector(`.sp[data-i="${i}"]`)?.classList.add("hi"),
      onmouseleave: () => court.querySelector(`.sp[data-i="${i}"]`)?.classList.remove("hi") }, ABBR[s.shot] || "?")));
    const wcol = r.winner ? TEAM[r.winner] : "#6b7785";
    grid.append(h("div", { class: `rcard ${r.winner || "u"}`, id: `rc${r.id}`, style: { "--wc": wcol }, onclick: () => seek(r.start_frame / m.fps) },
      h("div", { class: "rh" },
        h("div", { class: "rn" }, h("small", {}, "RALLY"), h("b", {}, String(r.id + 1).padStart(2, "0"))),
        h("div", { class: "rmeta" },
          h("div", { class: "rw" }, r.winner ? `POINT TEAM ${r.winner}` : "UNDECIDED", r.corrected ? h("span", { class: "fixed" }, "✓ corrected") : ""),
          h("div", { class: "muted" }, (r.reason || "–").replace(/_/g, " "), " · ", fmtTime(r.start_frame / m.fps), " · ", `${(r.duration_s || 0).toFixed(1)} s`)),
        ring(r.conf, r.uncertain ? "#ffb547" : wcol)),
      court, seq,
      h("div", { class: "rfoot" },
        h("span", { class: "kv" }, h("b", {}, r.n_shots), " shots"),
        h("span", { class: "kv" }, h("b", {}, top ? Math.round(top) : "–"), " km/h top"),
        h("span", { class: "score" }, r.score_before || "", h("i", {}, " → "), h("b", {}, r.score_after || "")),
        h("span", { class: "fix" }, h("small", {}, "winner"), h("button", { class: "A", onclick: fix("A") }, "A"), h("button", { class: "B", onclick: fix("B") }, "B")))));
  }
  body.append(h("div", { class: "tabhead" }, h("h2", {}, "Rallies"),
      h("span", { class: "muted" }, "click a card to replay it · hover the shot chips to trace them · amber ring = low-confidence outcome, fix it with A/B")),
    strip, grid);
}

function tabShots(body, m, mid, video, seek) {
  const byFrame = new Map(m.shots.map((s) => [s.frame, s]));
  const fams = { "all": null, "forehand": ["forehand", "forehand_volley"], "backhand": ["backhand", "backhand_volley", "chiquita"],
    "overhead": ["bandeja", "vibora", "smash", "smash_por3", "smash_por4"], "lob / drop": ["lob", "drop_shot"], "serve": ["serve"] };
  const st = { player: "", fam: "all", min: 0 };
  let clips = [];
  const chipRow = (opts, key, cls = () => "") => h("div", { class: "chips sel" }, ...opts.map(([v, l]) => h("button", { class: `chip ${cls(v)}${st[key] === v ? " on" : ""}`,
    onclick: (e) => { st[key] = v; [...e.target.parentNode.children].forEach((b) => b.classList.toggle("on", b === e.target)); run(); } }, l)));
  const speedVal = h("b", {}, "0");
  const slider = h("input", { type: "range", min: 0, max: 150, step: 5, value: 0, oninput: (e) => { st.min = +e.target.value; speedVal.textContent = st.min; }, onchange: () => run() });
  const court = h("div", { class: "shotcourt" });
  const mix = h("div", { class: "mix" });
  const list = h("div", { class: "shotlist" });
  const count = h("span", { class: "count" });
  const hl = (i, on) => { court.querySelector(`.sp[data-i="${i}"]`)?.classList.toggle("hi", on); list.querySelector(`[data-i="${i}"]`)?.classList.toggle("hi", on); };
  const run = async () => {
    const q = new URLSearchParams(); if (st.player) q.set("player", st.player); if (st.min) q.set("min_speed", st.min);
    clips = (await api(`/api/matches/${mid}/clips?${q}`)).filter((c) => !fams[st.fam] || fams[st.fam].includes(c.shot));
    const rows = clips.map((c) => ({ ...(byFrame.get(c.frame) || {}), ...c, team: c.player?.[0] }));
    count.textContent = `${rows.length} shot${rows.length === 1 ? "" : "s"}`;
    court.innerHTML = courtSvg(rows.map((s, i) => shotPath(s, i)).join(""), "big");
    court.querySelectorAll(".sp").forEach((g) => { const i = +g.dataset.i;
      g.addEventListener("mouseenter", () => hl(i, true)); g.addEventListener("mouseleave", () => hl(i, false));
      g.addEventListener("click", () => seek(rows[i].t0)); });
    // shot mix bar
    const cnt = {}; rows.forEach((s) => (cnt[s.shot] = (cnt[s.shot] || 0) + 1));
    const tot = rows.length || 1;
    mix.innerHTML = "";
    mix.append(h("div", { class: "lbl" }, "shot mix"), h("div", { class: "mixbar" }, ...Object.entries(cnt).sort((a, b) => b[1] - a[1]).map(([k, v], j) =>
      h("i", { style: { flex: v, background: `hsl(${(205 + j * 47) % 360} 80% 60%)` }, title: `${SHOT[k] || k} ${v}` }, v / tot > 0.09 ? `${ABBR[k] || k} ${Math.round((100 * v) / tot)}%` : ""))));
    const vmax = Math.max(60, ...rows.map((s) => (s.speed_kmh < 159 ? s.speed_kmh || 0 : 0)));
    list.innerHTML = "";
    rows.forEach((s, i) => { const sp = fin(s.speed_kmh) && s.speed_kmh >= 15 && s.speed_kmh < 159 ? s.speed_kmh : null;
      list.append(h("div", { class: `shot ${s.team}`, "data-i": i, onclick: () => seek(s.t0), onmouseenter: () => hl(i, true), onmouseleave: () => hl(i, false) },
        h("span", { class: "ab" }, ABBR[s.shot] || "?"),
        h("div", { class: "mid" }, h("div", {}, h("b", {}, SHOT[s.shot] || s.shot), h("span", { class: "muted" }, ` · ${pn(s.player)} · rally ${s.rally + 1}`)),
          h("div", { class: "spbar" }, h("i", { style: { width: `${sp ? (100 * sp) / vmax : 0}%` } }))),
        h("div", { class: "rt" }, h("b", {}, sp ? Math.round(sp) : "–"), h("small", {}, sp ? " km/h" : ""), h("div", { class: "muted" }, fmtTime(s.frame / m.fps))))); });
    if (!rows.length) list.append(h("div", { class: "empty" }, "no shots match these filters"));
  };
  const playReel = async () => {
    for (const c of clips) { seek(c.t0); await video.play();
      await new Promise((res) => { const chk = () => (video.currentTime >= c.t1 || video.paused ? res() : setTimeout(chk, 100)); chk(); }); }
    video.pause();
  };
  const exportReel = async () => {
    if (!clips.length) return toast("no clips");
    const r = await api(`/api/matches/${mid}/clips/export`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ clips, overlay: true }) });
    toast("rendering reel…", 60000);
    watchJob(r.job, (j) => { if (j.status === "done") { toast("reel ready"); window.open(`/api/matches/${mid}/reels/${r.file}`, "_blank"); }
      if (j.status === "error") toast(j.error); });
  };
  body.append(h("div", { class: "tabhead" }, h("h2", {}, "Shot explorer"), count, h("span", { class: "spacer" }),
      h("button", { class: "primary", onclick: playReel }, "▶ play as reel"), h("button", { onclick: exportReel }, "⤓ export MP4 reel")),
    h("div", { class: "filters" },
      h("div", {}, h("div", { class: "lbl" }, "player"), chipRow([["", "everyone"], ...m.players.map((p) => [p, ps(p)])], "player", (v) => v[0] || "")),
      h("div", {}, h("div", { class: "lbl" }, "stroke"), chipRow(Object.keys(fams).map((k) => [k, k]), "fam")),
      h("div", { class: "spf" }, h("div", { class: "lbl" }, "min speed ", speedVal, " km/h"), slider)),
    h("div", { class: "shotgrid" }, h("div", {}, court, mix, h("div", { class: "muted legend2" }, "● contact  ○ landing — hover to trace, click to replay")), list));
  run();
}

function tabEvents(body, m, video, seek) {
  const f0 = m.meta.start_frame || 0, f1 = m.meta.end_frame || Math.max(...m.events.map((e) => e.frame), 1);
  const types = Object.keys(EV).filter((t) => m.events.some((e) => e.type === t));
  const on = new Set(types);
  const W = 1000, LH = 26, H = types.length * LH + 22;
  const px = (f) => ((f - f0) / Math.max(1, f1 - f0)) * W;
  let svg = `<svg class="evtl" viewBox="-110 0 ${W + 120} ${H}">`;
  for (const r of m.rallies) svg += `<rect x="${px(r.start_frame)}" y="0" width="${Math.max(2, px(r.end_frame) - px(r.start_frame))}" height="${H - 20}" class="rb ${r.winner || ""}"/>`;
  types.forEach((t, j) => {
    const y = j * LH + LH / 2;
    svg += `<text x="-8" y="${y + 4}" class="ln">${EV[t][1]}</text><line x1="0" x2="${W}" y1="${y}" y2="${y}" class="lane"/>`;
    for (const e of m.events) if (e.type === t) svg += `<circle cx="${px(e.frame).toFixed(1)}" cy="${y}" r="${3 + 3 * (e.conf || 0.5)}" fill="${EV[t][0]}" data-f="${e.frame}"><title>${EV[t][1]} · ${fmtTime(e.frame / m.fps)}${e.player ? " · " + e.player : ""}</title></circle>`;
  });
  for (let s = Math.ceil(f0 / m.fps / 10) * 10; s <= f1 / m.fps; s += 10) svg += `<text x="${px(s * m.fps)}" y="${H - 4}" class="tk">${fmtTime(s).replace(/\.0$/, "")}</text>`;
  svg += `<line class="ph" x1="0" x2="0" y1="0" y2="${H - 18}"/></svg>`;
  const tl = fromHTML(svg);
  tl.addEventListener("click", (e) => { const f = e.target.dataset?.f; if (f) return seek(+f / m.fps - 0.5);
    const b = tl.getBoundingClientRect(), x = ((e.clientX - b.left) / b.width) * (W + 120) - 110; if (x >= 0) seek((f0 + (x / W) * (f1 - f0)) / m.fps); });
  const ph = tl.querySelector(".ph");
  let alive = true;
  const tick = () => { if (!alive) return; const x = px(video.currentTime * m.fps); ph.setAttribute("x1", x); ph.setAttribute("x2", x); requestAnimationFrame(tick); };
  tick();
  const counts = Object.fromEntries(types.map((t) => [t, m.events.filter((e) => e.type === t).length]));
  const tiles = h("div", { class: "evtiles" }, ...types.map((t) => h("button", { class: "evtile on", style: { "--c": EV[t][0] },
    onclick: (e) => { const b = e.currentTarget; on.has(t) ? on.delete(t) : on.add(t); b.classList.toggle("on", on.has(t)); fill(); } },
    h("b", {}, counts[t]), h("span", {}, EV[t][1]))));
  const list = h("div", { class: "evlist" });
  const f2 = (v) => (v == null ? "–" : (+v).toFixed(2));
  const fill = () => {
    list.innerHTML = "";
    for (const e of m.events) { if (!on.has(e.type)) continue; const [c, l] = EV[e.type] || EV.unknown;
      list.append(h("div", { class: "ev", onclick: () => seek(e.frame / m.fps - 0.5) },
        h("span", { class: "t" }, fmtTime(e.frame / m.fps)), h("span", { class: "dot", style: { background: c, boxShadow: `0 0 8px ${c}` } }),
        h("span", { class: "ty" }, l, e.resolved_by_fit ? h("small", { title: "label decided by the 3D physics fit" }, " ⚙ physics") : ""),
        h("span", { class: `who ${e.player?.[0] || ""}` }, e.player || ""),
        h("span", { class: "cf" }, h("i", { style: { width: `${100 * (e.conf || 0)}%`, background: c } })),
        h("span", { class: "xyz muted" }, fin(e.x) ? `${f2(e.x)}, ${f2(e.y)}, ${f2(e.z)} m` : "image only"),
        h("span", { class: "sp" }, e.speed_out * 3.6 >= 15 && e.speed_out * 3.6 < 159 ? `${(e.speed_out * 3.6).toFixed(0)} km/h` : ""))); }
  };
  fill();
  body.append(h("div", { class: "tabhead" }, h("h2", {}, "Event timeline"), h("span", { class: "muted" }, "click the timeline or a row to jump · tiles toggle event types · shaded bands = rallies")),
    h("div", { class: "evtl-wrap" }, tl), tiles, list);
  return () => { alive = false; };
}

function tabStats(body, m) {
  const P = m.analytics.players || {}, T = m.analytics.teams || {}, R = m.analytics.rallies || {}, B = m.analytics.ball || {};
  const pids = Object.keys(P).filter((p) => P[p].present !== false);
  const metrics = [["distance_m", "distance", "m"], ["avg_speed_kmh", "avg speed", "km/h"], ["max_speed_kmh", "top speed", "km/h"],
    ["sprints", "sprints", ""], ["shots_total", "shots", ""], ["avg_shot_speed_kmh", "avg shot", "km/h"], ["avg_contact_height_m", "contact height", "m"]];
  const mx = Object.fromEntries(metrics.map(([k]) => [k, Math.max(1e-6, ...pids.map((p) => +P[p][k] || 0))]));
  const tiles = h("div", { class: "st-tiles" },
    ...[[R.count, "rallies"], [R.avg_shots, "avg shots / rally"], [R.max_shots, "longest rally"], [B.n_bounces, "bounces"], [B.n_wall_hits, "glass hits"],
      [B.fastest_shot_kmh != null ? Math.round(B.fastest_shot_kmh) : null, "fastest shot km/h"]].map(([v, l]) => h("div", { class: "st-tile" }, h("b", {}, v ?? "–"), h("span", {}, l))));
  const pc = h("div", { class: "st-players" });
  for (const pid of pids) {
    const s = P[pid], zones = s.zones || {};
    pc.append(h("div", { class: `st-pc ${pid[0]}` },
      h("div", { class: "hd" }, h("span", { class: "badge" }, pid), h("b", {}, pn(pid) !== pid ? pn(pid) : ""), h("span", { class: "muted" }, tn(pid[0]))),
      ...metrics.map(([k, l, u]) => h("div", { class: "mrow" }, h("span", { class: "l" }, l),
        h("div", { class: "bar" }, h("i", { style: { width: `${(100 * (+s[k] || 0)) / mx[k]}%` } })), h("b", {}, s[k] ?? "–", u ? h("small", {}, " " + u) : ""))),
      h("div", { class: "zones" }, h("span", { class: "l" }, "court zones"),
        h("div", { class: "zbar" }, ...["net", "transition", "back"].map((z) => h("i", { class: z, style: { flex: zones[z] || 0 }, title: `${z} ${Math.round(100 * (zones[z] || 0))}%` },
          (zones[z] || 0) > 0.12 ? `${z} ${Math.round(100 * zones[z])}%` : ""))))));
  }
  const tc = h("div", { class: "st-teams" });
  for (const [team, s] of Object.entries(T)) {
    const fm = s.formation || {};
    const chips = (o) => Object.entries(o || {}).map(([k, v]) => h("span", { class: "chip" }, `${k.replace(/_/g, " ")} `, h("b", {}, v)));
    tc.append(h("div", { class: `st-team ${team}` },
      h("div", { class: "hd" }, h("span", { class: "badge" }, tn(team)), h("b", { class: "pts" }, s.points_won ?? 0), h("span", { class: "muted" }, "points")),
      h("div", { class: "lbl" }, "won by"), h("div", { class: "chips" }, ...chips(s.won_by)),
      h("div", { class: "lbl" }, "lost by"), h("div", { class: "chips" }, ...chips(s.lost_by)),
      h("div", { class: "lbl" }, "formation"),
      h("div", { class: "zbar" }, ...[["both_up", "both at net"], ["split", "split"], ["both_back", "both back"]].map(([k, l]) =>
        h("i", { class: k, style: { flex: fm[k] || 0 } }, (fm[k] || 0) > 0.12 ? `${l} ${Math.round(100 * fm[k])}%` : ""))),
      h("div", { class: "foot" }, `partner spacing ${s.partner_spacing_m ?? "–"} m`)));
  }
  body.append(tiles, h("h2", {}, "Players"), pc, h("h2", { style: { marginTop: "16px" } }, "Teams"), tc,
    h("div", { class: "muted", style: { marginTop: "12px", fontSize: "12px" } },
      `uncertain point outcomes ${R.uncertain_outcomes ?? "–"} · median ball-height σ ${B.median_height_std_m ?? "–"} m · all measured from one fixed camera`));
}

function tabExport(body, m, mid) {
  const F = [["analytics.json", "JSON", "all match, team & player metrics"], ["rallies.json", "JSON", "rallies, winners, reasons, score"],
    ["camera.json", "JSON", "calibrated camera (K, R, t, distortion)"], ["shots.parquet", "PARQUET", "every stroke: type, side, speed, contact, landing"],
    ["events.parquet", "PARQUET", "hits, bounces, glass contacts"], ["players_smooth.parquet", "PARQUET", "court positions & speeds per frame"],
    ["ball3d.parquet", "PARQUET", "3D ball trajectory with σ"], ["pose3d.parquet", "PARQUET", "3D skeletons per frame"],
    ["shots.csv", "CSV", "stroke table for spreadsheets"], ["events.csv", "CSV", "event table for spreadsheets"],
    ["players_smooth.csv", "CSV", "player tracks for spreadsheets"], ["ball3d.csv", "CSV", "ball 3D for spreadsheets"]];
  const files = h("div", { class: "xgrid" }, ...F.map(([f, k, d]) => h("a", { class: `xfile ${k}`, href: `/api/matches/${mid}/export/${f}` },
    h("span", { class: "fx" }, k), h("div", {}, h("b", {}, f), h("div", { class: "muted" }, d)), h("span", { class: "dl" }, "⤓"))),
    h("a", { class: "xfile MP4", href: `/api/matches/${mid}/overlay.mp4`, target: "_blank" }, h("span", { class: "fx" }, "MP4"),
      h("div", {}, h("b", {}, "overlay.mp4"), h("div", { class: "muted" }, "broadcast overlay render (if rendered)")), h("span", { class: "dl" }, "▶")));
  const ORD = ["ingest", "calibrate", "players", "ball", "events", "ball3d", "pose3d", "masks", "rallies", "analytics", "bundle", "render"];
  const stages = Object.entries(m.stages || {}).filter(([, v]) => v && v.seconds != null).sort((a, b) => ORD.indexOf(a[0]) - ORD.indexOf(b[0]));
  const tot = stages.reduce((a, [, v]) => a + v.seconds, 0) || 1, mx = Math.max(1, ...stages.map(([, v]) => v.seconds));
  const pipe = h("div", { class: "pipe" }, ...stages.map(([k, v], i) => h("div", { class: "prow" },
    h("span", { class: "pn" }, k), h("div", { class: "pbar" }, h("i", { style: { width: `${(100 * v.seconds) / mx}%`, background: `hsl(${(220 + i * 23) % 360} 75% 62%)` } })),
    h("span", { class: "pt" }, `${v.seconds.toFixed(1)} s`),
    h("span", { class: "muted pd" }, [v.backends ? `backend ${v.backends.join("+")}` : "", v.coverage != null ? `coverage ${Math.round(100 * v.coverage)}%` : "", v.cached ? "cached" : ""].filter(Boolean).join(" · ")))));
  body.append(h("div", { class: "tabhead" }, h("h2", {}, "Export"), h("span", { class: "muted" }, "raw outputs of every pipeline stage — open them in pandas, Excel or your own tools")),
    files, h("div", { class: "tabhead", style: { marginTop: "18px" } }, h("h2", {}, "Pipeline"), h("span", { class: "muted" }, `${tot.toFixed(0)} s of compute for ${((m.meta.end_frame - m.meta.start_frame) / m.fps || 0).toFixed(0)} s of video`)), pipe);
}
