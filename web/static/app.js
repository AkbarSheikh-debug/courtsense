// CourtSense web app: hash router + matches page. Match view in match.js, calibration in calibrate.js.
import { renderMatch } from "./match.js";
import { renderCalibration } from "./calibrate.js";
import { renderShow } from "./show.js";

export const $ = (s, el = document) => el.querySelector(s);
export const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style" && typeof v === "object") { for (const [sk, sv] of Object.entries(v)) sk.startsWith("--") ? e.style.setProperty(sk, sv) : (e.style[sk] = sv); }
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) e.append(c.nodeType ? c : document.createTextNode(String(c)));
  return e;
};
export function toast(msg, ms = 3000) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), ms);
}
export async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(m); }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}
export function fmtTime(s) {
  if (s == null || isNaN(s)) return "–";
  const m = Math.floor(s / 60), r = s - 60 * m; return `${m}:${r.toFixed(1).padStart(4, "0")}`;
}
export function watchJob(jid, onUpdate) {
  const es = new EventSource(`/api/jobs/${jid}/stream`);
  es.onmessage = (ev) => { const j = JSON.parse(ev.data); onUpdate(j); if (j.status === "done" || j.status === "error") es.close(); };
  es.onerror = () => es.close();
  return es;
}

const STAGE_ORDER = ["ingest", "calibrate", "players", "ball", "events", "ball3d", "pose3d", "masks", "rallies", "analytics", "bundle", "render"];
export function jobLine(j) {
  const i = Math.max(0, STAGE_ORDER.indexOf(j.stage));
  const total = (i + (j.frac || 0)) / STAGE_ORDER.length;
  return { pct: Math.round(100 * total), text: j.status === "error" ? `error: ${j.error}` : `${j.stage || "queued"} · ${j.msg || ""}` };
}

async function renderMatches(root) {
  $("#crumbs").textContent = "";
  root.innerHTML = "";
  const drop = h("div", { class: "drop" },
    h("div", { class: "dico" }, "⤒"),
    h("div", { class: "dtx" }, h("b", {}, "Drop a match video to analyse"),
      h("div", {}, "One fixed camera behind the back glass works best · ≥1080p · 30–60 fps")),
    h("label", { class: "btn primary" }, "choose a file",
      h("input", { type: "file", accept: "video/*", style: { display: "none" }, onchange: (e) => upload(e.target.files[0]) })),
    h("details", { class: "adv" }, h("summary", {}, "options · analyse a local path"),
      h("div", { class: "toolbar", style: { justifyContent: "center", marginTop: "10px" } },
        h("span", { class: "muted" }, "range (s):"), h("input", { id: "u_start", type: "number", value: 0, style: { width: "80px" } }),
        h("input", { id: "u_end", type: "number", placeholder: "end", style: { width: "80px" } }),
        h("label", {}, h("input", { id: "u_render", type: "checkbox" }), " also render overlay MP4"),
        h("input", { id: "u_rig", placeholder: "camera rig id (optional)", style: { width: "190px" } })),
      h("div", { class: "toolbar", style: { justifyContent: "center" } },
        h("input", { id: "u_path", placeholder: "…or a path on this machine, e.g. C:\\videos\\match.mp4", style: { width: "420px" } }),
        h("button", { onclick: () => fromPath() }, "Analyse path"))));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
  const list = h("div", { class: "grid matches" });
  const count = h("span", { class: "muted" });
  const feats = [["◉", "3D ball flight", "height, speed & landing of every shot"], ["◍", "player silhouettes", "segmented, tracked, spotlighted"],
    ["✦", "stroke recognition", "forehand · backhand · bandeja · víbora · smash"], ["▣", "rallies & score", "auto outcomes you can correct"],
    ["▦", "heatmaps & stats", "distance, sprints, zones, formation"], ["▶", "clip reels", "search shots, export MP4"]];
  const hero = h("div", { class: "hero2" },
    h("div", { class: "htxt" }, h("div", { class: "eyebrow" }, "COURTSENSE · PADEL ANALYTICS"),
      h("h1", {}, "Every rally, ", h("span", {}, "measured"), h("br"), "from one camera."),
      h("p", {}, "Players, the ball in 3D, every bounce, glass contact and stroke, rallies and the score — tracked from a single fixed video and replayed as an interactive broadcast."),
      h("div", { class: "feats" }, ...feats.map(([i, t, d]) => h("div", { class: "feat" }, h("span", { class: "fi" }, i), h("div", {}, h("b", {}, t), h("small", {}, d)))))),
    heroArt());
  root.append(hero, drop, h("div", { class: "sechead" }, h("h2", {}, "Your matches"), count), list);

  const opts = () => ({ start: +$("#u_start").value || 0, end: $("#u_end").value ? +$("#u_end").value : null,
    render: $("#u_render").checked, rig: $("#u_rig").value || null });
  async function upload(file) {
    if (!file) return;
    const fd = new FormData(); const o = opts();
    fd.append("file", file); fd.append("start", o.start); if (o.end) fd.append("end", o.end);
    fd.append("render", o.render); if (o.rig) fd.append("rig", o.rig);
    toast(`uploading ${file.name}…`, 60000);
    const r = await api("/api/matches", { method: "POST", body: fd });
    toast("uploaded — analysis started"); load();
    return r;
  }
  async function fromPath() {
    const p = $("#u_path").value.trim(); if (!p) return;
    try { await api("/api/matches/from_path", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ path: p, ...opts() }) });
      toast("analysis started"); load(); } catch (e) { toast(e.message); }
  }
  async function load() {
    const ms = await api("/api/matches");
    list.innerHTML = "";
    count.textContent = `${ms.length} analysed`;
    if (!ms.length) list.append(h("div", { class: "muted" }, "No matches yet."));
    for (const m of ms) {
      const bar = h("div", { class: "progress", style: { marginTop: "10px", display: m.job ? "block" : "none" } }, h("div", { style: { width: "0%" } }));
      const status = h("div", { class: "muted", style: { marginTop: "6px", fontSize: "12px" } }, m.ready ? "ready" : (m.job ? "processing…" : "not processed"));
      const S = m.summary || {}, poster = m.ready ? `/api/matches/${m.id}/frame/${Math.round((m.start_frame || 0) + 4 * (m.fps || 30))}.jpg` : null;
      const stat = (v, l) => h("div", { class: "mst" }, h("b", {}, v ?? "–"), h("span", {}, l));
      const card = h("div", { class: "mcard" },
        h("a", { class: "poster", href: m.ready ? `#/m/${m.id}` : `#/m/${m.id}/calibrate`, style: poster ? { backgroundImage: `url(${poster})` } : {} },
          h("div", { class: "shade" }), m.ready ? h("div", { class: "playbig" }, "▶") : null,
          h("div", { class: "ptitle" }, h("div", { class: "nm" }, m.name.replace(/_/g, " ")),
            h("div", { class: "sub" }, `${m.created || ""} · analysed ${fmtTime(m.analysed_s ?? m.duration_s)}`))),
        h("div", { class: "stats" }, stat(S.rallies, "rallies"), stat(S.shots, "shots"), stat(S.fastest_kmh != null ? Math.round(S.fastest_kmh) : null, "top km/h")),
        bar, status,
        h("div", { class: "acts" }, m.ready ? h("a", { class: "btn primary", href: `#/m/${m.id}` }, "Open broadcast view") : null,
          h("a", { class: "btn", href: `#/m/${m.id}/calibrate` }, "Calibrate"), h("span", { class: "spacer" }),
          h("button", { class: "ghost", onclick: async () => {
            if (!confirm(`Delete ${m.name} and its analysis?`)) return; await api(`/api/matches/${m.id}`, { method: "DELETE" }); load(); } }, "delete")));
      list.append(card);
      if (m.job) watchJob(m.job, (j) => {
        const { pct, text } = jobLine(j); bar.firstChild.style.width = pct + "%"; status.textContent = text;
        if (j.status === "done") load();
      });
    }
  }
  load();
}

// animated top-down court for the hero: a rally plays out as a glowing ball arc between four players
function heroArt() {
  const path = "M 70 250 Q 150 120 250 95 Q 330 160 420 230 Q 330 120 200 70 Q 130 170 90 240 Q 220 210 400 110";
  const el = document.createElement("div"); el.className = "hart";
  el.innerHTML = `<svg viewBox="0 0 480 320"><defs>
    <linearGradient id="hcg" x1="0" x2="1"><stop offset="0" stop-color="#1a3b70"/><stop offset=".5" stop-color="#2353a0"/><stop offset="1" stop-color="#1a3b70"/></linearGradient>
    <filter id="hgl"><feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>
    <g transform="translate(240 160) skewX(-8) translate(-240 -160)">
    <rect x="40" y="40" width="400" height="240" rx="6" fill="url(#hcg)" stroke="rgba(255,255,255,.7)" stroke-width="2"/>
    <rect x="238" y="30" width="4" height="260" rx="2" fill="#eaf1ff" filter="url(#hgl)"/>
    <line x1="101" y1="40" x2="101" y2="280" stroke="rgba(255,255,255,.45)" stroke-width="1.5"/><line x1="379" y1="40" x2="379" y2="280" stroke="rgba(255,255,255,.45)" stroke-width="1.5"/>
    <line x1="101" y1="160" x2="379" y2="160" stroke="rgba(255,255,255,.45)" stroke-width="1.5"/>
    <path d="${path}" fill="none" stroke="rgba(217,255,61,.18)" stroke-width="2" stroke-dasharray="5 7"/>
    ${[[110, 110, "#4f8bff", "A1"], [120, 220, "#4f8bff", "A2"], [350, 100, "#ff5470", "B1"], [360, 225, "#ff5470", "B2"]].map(([x, y, c, n], i) =>
      `<g class="hp" style="animation-delay:${-i * 0.7}s"><ellipse cx="${x}" cy="${y + 10}" rx="16" ry="6" fill="${c}" opacity=".25"/><circle cx="${x}" cy="${y}" r="11" fill="${c}" filter="url(#hgl)"/>
       <text x="${x}" y="${y + 4}" text-anchor="middle" font-size="10" font-weight="800" fill="#fff">${n}</text></g>`).join("")}
    <circle r="6" fill="#d9ff3d" filter="url(#hgl)"><animateMotion dur="7s" repeatCount="indefinite" path="${path}"/></circle>
    <circle r="16" fill="none" stroke="#d9ff3d" stroke-width="2" opacity="0"><animateMotion dur="7s" repeatCount="indefinite" path="${path}"/>
      <animate attributeName="opacity" values="0;.8;0" dur="1.4s" repeatCount="indefinite"/><animate attributeName="r" values="4;18" dur="1.4s" repeatCount="indefinite"/></circle>
    </g></svg>
    <div class="hchip c1">142 km/h<small>fastest smash</small></div><div class="hchip c2">2.4 m<small>contact height</small></div><div class="hchip c3">BANDEJA<small>B2 · 61 km/h</small></div>`;
  return el;
}

async function route() {
  const root = $("#app");
  const [hsh, query = ""] = location.hash.replace(/^#\/?/, "").split("?");
  const parts = hsh.split("/").filter(Boolean);
  const params = new URLSearchParams(query);
  document.body.classList.remove("wide");
  if (window.__cleanup) { const c = window.__cleanup; window.__cleanup = null; try { c(); } catch (e) { console.error(e); } }
  try {
    if (parts[0] === "m" && parts[2] === "show") await renderShow(root, parts[1]);
    else if (parts[0] === "m" && parts[2] === "calibrate") await renderCalibration(root, parts[1]);
    else if (parts[0] === "m") await renderMatch(root, parts[1], { t: parseFloat(params.get("t")), tab: params.get("tab") });
    else await renderMatches(root);
  } catch (e) { root.innerHTML = ""; root.append(h("div", { class: "card" }, "Error: " + e.message)); console.error(e); }
}
window.addEventListener("hashchange", route);
route();
