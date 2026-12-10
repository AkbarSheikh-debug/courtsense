// Display names for players and teams (per match, stored server-side in names.json). Pure presentation:
// the analysis keeps its ids (A1, A2, B1, B2 / A, B); every label shown to people goes through pn / ps / tn.
import { h, api, toast } from "./app.js";

export const NAMES = { players: {}, teams: {} };

export const pn = (pid) => NAMES.players[pid] || pid;                       // full name
export const ps = (pid) => {                                                 // short label for chips on the video
  const n = NAMES.players[pid]; if (!n) return pid;
  const last = n.trim().split(/\s+/).pop(); return last.toUpperCase().slice(0, 11);
};
export const tn = (t) => NAMES.teams[t] || `TEAM ${t}`;
export const tshort = (t) => NAMES.teams[t] || t;

export async function loadNames(mid) {
  try { const r = await api(`/api/matches/${mid}/names`); NAMES.players = r.players || {}; NAMES.teams = r.teams || {}; }
  catch { NAMES.players = {}; NAMES.teams = {}; }
  return NAMES;
}

export function editNames(mid, pids, onSaved) {
  const inp = {};
  const row = (k, ph) => (inp[k] = h("input", { value: (k.length === 1 ? NAMES.teams[k] : NAMES.players[k]) || "", placeholder: ph, maxlength: 28 }));
  const close = () => wrap.remove();
  const save = async () => {
    const body = { players: {}, teams: {} };
    for (const [k, el] of Object.entries(inp)) (k.length === 1 ? body.teams : body.players)[k] = el.value;
    try { const r = await api(`/api/matches/${mid}/names`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      NAMES.players = r.players; NAMES.teams = r.teams; toast("names saved"); close(); onSaved?.(); } catch (e) { toast(e.message); }
  };
  const team = (t) => h("div", { class: `nm-team ${t}` }, h("div", { class: "lbl" }, `team ${t}`), row(t, `e.g. ${t === "A" ? "Lebrón / Galán" : "Di Nenno / Chingotto"}`),
    ...pids.filter((p) => p[0] === t).map((p) => h("label", {}, h("span", { class: "pid" }, p), row(p, "player name"))));
  const wrap = h("div", { class: "nm-wrap", onclick: (e) => e.target === wrap && close() },
    h("div", { class: "nm-box" }, h("h3", {}, "Player & team names"),
      h("p", { class: "muted" }, "Shown on the video, the dashboard and in Showtime. Leave empty to keep the ids."),
      h("div", { class: "nm-grid" }, team("A"), team("B")),
      h("div", { class: "toolbar", style: { justifyContent: "flex-end" } }, h("button", { onclick: close }, "Cancel"), h("button", { class: "primary", onclick: save }, "Save"))));
  document.body.append(wrap);
  inp.A?.focus();
}
